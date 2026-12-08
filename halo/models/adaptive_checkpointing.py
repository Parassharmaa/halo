"""Adaptive selective activation checkpointing: skips redundant recomputation on layers whose activations fit safely
inside free GPU memory while automatically keeping full checkpointing on large batches and long contexts."""

from __future__ import annotations

import logging

import torch
import torch.nn as nn
from transformers.modeling_layers import GradientCheckpointingLayer

from halo.env import env_flag
from halo.models.introspection.config_access import text_config
from halo.models.introspection.module_tree import backbone_with_layers, decoder_layers
from halo.models.introspection.unwrapping import base_transformers_model

logger = logging.getLogger(__name__)

_ADAPTIVE_GC_ENABLED = env_flag("HALO_ADAPTIVE_CHECKPOINTING", True)
_MIN_RESERVE_BYTES = 18 * (1024**3)
_RESERVE_FRACTION = 0.14


def _decoder_checkpoint_layers(model: nn.Module) -> list[GradientCheckpointingLayer]:
    """Return decoder layers supporting per-layer ``gradient_checkpointing`` toggle."""
    base = base_transformers_model(model)
    backbone = backbone_with_layers(base)
    layers = decoder_layers(backbone) if backbone is not None else None
    if layers is None:
        return []
    return [layer for layer in layers if isinstance(layer, GradientCheckpointingLayer)]


def _estimate_layer_activation_bytes(model: nn.Module, num_tokens: int) -> int:
    """Conservative upper bound on retained activations for one un-checkpointed dense decoder layer."""
    base = base_transformers_model(model)
    cfg = text_config(base.config)
    hidden = int(getattr(cfg, "hidden_size", 4096))
    intermediate = int(getattr(cfg, "intermediate_size", 4 * hidden))
    # Covers input/residual/4x norms + attention q/k/v/gate/out + MLP gate/up/swiglu in bf16 with 1.6x safety margin.
    return num_tokens * (16 * hidden + 5 * intermediate) * 2


def adapt_checkpointing_for_batch(model: nn.Module, input_ids: torch.Tensor) -> int | None:
    """Configure per-layer ``gradient_checkpointing`` once per observed token count on single-GPU CUDA runs.

    Returns the number of un-checkpointed layers configured, or ``None`` if unchanged or inapplicable.
    """
    if not _ADAPTIVE_GC_ENABLED or not input_ids.is_cuda:
        return None
    num_tokens = int(input_ids.numel())
    if num_tokens <= 0:
        return None
    if getattr(model, "_halo_adaptive_gc_tokens", None) == num_tokens:
        return None

    layers = _decoder_checkpoint_layers(model)
    if not layers or not any(layer.gradient_checkpointing for layer in layers):
        model._halo_adaptive_gc_tokens = num_tokens
        return None

    device = input_ids.device
    total_bytes = torch.cuda.get_device_properties(device).total_memory
    used_bytes = torch.cuda.memory_allocated(device)
    # Reserve space for AdamW fp32 momentum + variance states (8 B/param) if optimizer has not stepped yet.
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    adamw_reserve = trainable_params * 8
    safety_reserve = max(_MIN_RESERVE_BYTES, int(total_bytes * _RESERVE_FRACTION))
    free_for_acts = max(0, total_bytes - used_bytes - adamw_reserve - safety_reserve)

    bytes_per_layer = _estimate_layer_activation_bytes(model, num_tokens)
    uncheckpointed = min(len(layers), int(free_for_acts // bytes_per_layer)) if bytes_per_layer > 0 else 0

    for idx, layer in enumerate(layers):
        layer.gradient_checkpointing = idx >= uncheckpointed

    model._halo_adaptive_gc_tokens = num_tokens
    logger.info(
        f"Adaptive checkpointing for {num_tokens} tokens: {uncheckpointed}/{len(layers)} layers un-checkpointed "
        f"(free={free_for_acts / (1024**3):.1f} GiB, est={bytes_per_layer / (1024**3):.2f} GiB/layer)"
    )
    return uncheckpointed
