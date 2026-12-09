"""Adaptive sub-layer and whole-layer activation checkpointing for single-GPU CUDA SFT, plus reversible CPU offload of
unused frozen vision modules and async pinned-CPU offload of MLP ``[gate | up]`` activations when GPU VRAM is full.
Sizes plans per batch from live GPU and host/cgroup memory so every regime runs fast without risking OOM."""

from __future__ import annotations

import logging

import torch
import torch.nn as nn
from transformers.modeling_layers import GradientCheckpointingLayer

from halo.env import env_flag
from halo.models.gu_offload import GuOffloadManager
from halo.models.introspection.config_access import text_config
from halo.models.introspection.module_tree import backbone_with_layers, decoder_layers
from halo.models.introspection.unwrapping import base_transformers_model

logger = logging.getLogger(__name__)

_MIN_SAFETY_BYTES = 6 * (1024**3)
_OFFLOAD_MIN_SAFETY_BYTES = 7.5 * (1024**3)
_SAFETY_FRACTION = 0.045
_BYTES_SAFETY_MARGIN = 1.04
_OFFLOAD_STAGING_MULTIPLIER = 2.0
_VISION_SUBMODULE_NAMES = (
    "vision_tower",
    "visual",
    "vision_adapter",
    "vision_projection",
    "multi_modal_projector",
    "perception_emb_norm",
)


def uses_adaptive_checkpointing() -> bool:
    return env_flag("HALO_ADAPTIVE_CHECKPOINTING", True)


def _find_decoder_layers(model: nn.Module) -> list[GradientCheckpointingLayer]:
    base = base_transformers_model(model)
    backbone = backbone_with_layers(base)
    layers = decoder_layers(backbone) if backbone is not None else None
    if layers is None:
        return []
    return [layer for layer in layers if isinstance(layer, GradientCheckpointingLayer)]


def _find_frozen_vision_modules(model: nn.Module) -> list[nn.Module]:
    """Composite vision modules whose parameters are all frozen on CUDA."""
    base = base_transformers_model(model)
    container = getattr(base, "model", base)
    found: list[nn.Module] = []
    for name in _VISION_SUBMODULE_NAMES:
        sub = getattr(container, name, None)
        if not isinstance(sub, nn.Module):
            continue
        params = list(sub.parameters())
        if params and all(p.is_cuda and not p.requires_grad for p in params):
            found.append(sub)
    return found


class AdaptiveCheckpointingController:
    """Dynamically adjusts per-layer or sub-layer checkpointing and async ``gu`` offload per batch shape."""

    def __init__(
        self,
        model: nn.Module,
        layers: list[GradientCheckpointingLayer],
        *,
        sublayer_mode: bool,
        vision_modules: list[nn.Module],
        device: torch.device,
    ) -> None:
        self._model = model
        self._layers = layers
        self._sublayer_mode = sublayer_mode
        self._vision_modules = vision_modules
        self._vision_offloaded = False
        self._device = device
        self._last_plan_key: tuple[int, int] | None = None
        self._offloaded_layers: list[int] = []
        self._gu_offload = GuOffloadManager(device) if sublayer_mode else None
        if self._gu_offload is not None:
            for layer in layers:
                layer._halo_gu_offload_mgr = self._gu_offload

        base = base_transformers_model(model)
        cfg = text_config(base.config)
        self._hidden = int(getattr(cfg, "hidden_size", 4096))
        self._intermediate = int(getattr(cfg, "intermediate_size", 4 * self._hidden))
        self._head_dim = int(
            getattr(cfg, "head_dim", self._hidden // max(1, int(getattr(cfg, "num_attention_heads", 32))))
        )
        self._num_heads = int(getattr(cfg, "num_attention_heads", 32))
        self._num_kv_heads = int(getattr(cfg, "num_key_value_heads", self._num_heads))
        # Prioritize un-checkpointing full-attention layers before sliding-window layers once all MLPs fit.
        self._attn_priority = [
            idx
            for idx, layer in enumerate(layers)
            if not getattr(getattr(layer, "self_attn", None), "is_local_attention", False)
        ] + [
            idx
            for idx, layer in enumerate(layers)
            if getattr(getattr(layer, "self_attn", None), "is_local_attention", False)
        ]
        trainable = [p for p in model.parameters() if p.requires_grad]
        # Reserve space for optimizer states (AdamWBF16: 6B/param, fp32 AdamW: 8B/param) + gradients (element_size).
        self._opt_and_grad_bytes = sum(p.numel() * (8 if p.element_size() == 2 else 12) for p in trainable)
        self._base_model_bytes = torch.cuda.memory_allocated(device)

    @classmethod
    def create(cls, model: nn.Module, args, accelerator) -> AdaptiveCheckpointingController | None:
        if (
            not uses_adaptive_checkpointing()
            or not getattr(args, "gradient_checkpointing", False)
            or getattr(args, "gradient_accumulation_steps", 1) != 1
            or accelerator.num_processes > 1
            or getattr(args, "n_gpu", 1) > 1
        ):
            return None
        layers = _find_decoder_layers(model)
        if not layers:
            return None
        sublayer_mode = all(getattr(layer, "_halo_sublayer_ckpt", False) for layer in layers)
        first_param = next(model.parameters(), None)
        if first_param is None or not first_param.is_cuda:
            return None
        vision_modules = _find_frozen_vision_modules(model)
        return cls(
            model,
            layers,
            sublayer_mode=sublayer_mode,
            vision_modules=vision_modules,
            device=first_param.device,
        )

    def _sync_vision_placement(self, has_images: bool) -> None:
        if not self._vision_modules:
            return
        if not has_images and not self._vision_offloaded:
            freed = 0
            for sub in self._vision_modules:
                freed += sum(p.numel() * p.element_size() for p in sub.parameters())
                sub.to("cpu")
            self._vision_offloaded = True
            self._base_model_bytes = max(0, self._base_model_bytes - freed)
            torch.cuda.empty_cache()
            logger.info(f"Offloaded unused frozen vision modules to CPU ({freed / (1024**3):.2f} GiB freed)")
        elif has_images and self._vision_offloaded:
            restored = 0
            for sub in self._vision_modules:
                sub.to(self._device)
                restored += sum(p.numel() * p.element_size() for p in sub.parameters())
            self._vision_offloaded = False
            self._base_model_bytes += restored
            logger.info(f"Restored vision modules to {self._device} for image batch ({restored / (1024**3):.2f} GiB)")

    def _bytes_per_token(self) -> tuple[float, float, float, float]:
        """``(ckpt_layer_B, gu_B, mlp_gpu_B, attn_B)`` per token in bf16/fp16."""
        h, inter = self._hidden, self._intermediate
        q_dim = self._num_heads * self._head_dim
        kv_dim = self._num_kv_heads * self._head_dim
        ckpt_layer = 2.0 * h
        gu_b = 4.0 * inter
        mlp_gpu = (4.0 * h + gu_b + 1024.0) * _BYTES_SAFETY_MARGIN
        attn = (5.0 * h + 8.0 * q_dim + 4.0 * kv_dim + 1024.0) * _BYTES_SAFETY_MARGIN
        return ckpt_layer, gu_b, mlp_gpu, attn

    def _solve_sublayer_knapsack(
        self, budget: float, num_tokens: int, n_layers: int, gu_b: float, mlp_gpu_b: float, attn_b: float
    ) -> tuple[int, int, int]:
        """Return ``(un_mlp, un_attn, n_offload)`` maximizing saved recompute FLOPs within GPU & host RAM budgets."""
        gu_bytes = int(gu_b * num_tokens)
        mlp_gpu_cost = mlp_gpu_b * num_tokens
        mlp_off_cost = max(1.0, (4.0 * self._hidden + 1024.0) * _BYTES_SAFETY_MARGIN * num_tokens)
        attn_cost = attn_b * num_tokens

        # Fast path: if all MLPs and Attns fit on GPU directly, offload nothing.
        if budget >= n_layers * (mlp_gpu_cost + attn_cost):
            return n_layers, n_layers, 0

        # Keep at least 4 layers on GPU so backward begins on GPU-resident layers and prefetches the first offloaded
        # layer ahead of time; the fixed two-slot staging buffer eliminates allocator fragmentation.
        max_off = (
            min(max(0, n_layers - 4), self._gu_offload.max_offloadable_layers(gu_bytes, n_layers))
            if self._gu_offload is not None
            else 0
        )
        # First check GPU-only baseline (k = 0), reserving one active recomputed sub-layer whenever any is checkpointed.
        gpu_only_m = min(n_layers, int(budget // mlp_gpu_cost)) if mlp_gpu_cost > 0 else 0
        if gpu_only_m < n_layers:
            gpu_only_m = (
                min(n_layers, int(max(0.0, budget - mlp_gpu_cost - attn_cost) // mlp_gpu_cost))
                if mlp_gpu_cost > 0
                else 0
            )
            gpu_only_a = 0
        else:
            rem0 = max(0.0, budget - gpu_only_m * mlp_gpu_cost - attn_cost)
            gpu_only_a = min(n_layers, int(rem0 // attn_cost)) if attn_cost > 0 else 0
        best_score = 0.73 * gpu_only_m + 0.27 * gpu_only_a
        best_plan = (gpu_only_m, gpu_only_a, 0)

        # Only offload when GPU-only cannot fit all MLPs: offloading frees gu to eliminate high-FLOP MLP recompute.
        if gpu_only_m < n_layers and max_off > 0:
            extra_safety = max(0.0, _OFFLOAD_MIN_SAFETY_BYTES - _MIN_SAFETY_BYTES)
            for k in range(1, max_off + 1):
                base_budget = budget - extra_safety - _OFFLOAD_STAGING_MULTIPLIER * gu_bytes
                if base_budget < 0.0:
                    continue
                all_mlp_cost = k * mlp_off_cost + (n_layers - k) * mlp_gpu_cost
                if all_mlp_cost + n_layers * attn_cost <= base_budget:
                    off_m, un_m, un_a = k, n_layers, n_layers
                elif all_mlp_cost + attn_cost <= base_budget:
                    off_m, un_m = k, n_layers
                    rem = base_budget - all_mlp_cost - attn_cost
                    un_a = min(n_layers, int(rem // attn_cost)) if attn_cost > 0 else 0
                else:
                    eff_partial = max(0.0, base_budget - attn_cost - mlp_gpu_cost)
                    off_m = min(k, int(eff_partial // mlp_off_cost))
                    rem = eff_partial - off_m * mlp_off_cost
                    gpu_m = min(n_layers - off_m, int(rem // mlp_gpu_cost)) if off_m == k else 0
                    un_m = off_m + gpu_m
                    un_a = 0
                score = 0.73 * un_m + 0.27 * un_a - 1e-4 * off_m
                if score > best_score:
                    best_score = score
                    best_plan = (un_m, un_a, off_m)
        return best_plan

    def prepare_step(self, inputs: dict, *, training: bool) -> None:
        has_images = any(key.startswith("pixel_values") for key in inputs)
        self._sync_vision_placement(has_images)
        if not training:
            if self._gu_offload is not None:
                self._gu_offload.reset_step([])
            return
        input_ids = inputs.get("input_ids")
        if input_ids is None or not input_ids.is_cuda:
            return
        num_tokens = int(input_ids.numel())
        seq_len = int(input_ids.shape[-1]) if input_ids.ndim >= 2 else num_tokens
        if num_tokens <= 0:
            return
        plan_key = (num_tokens, seq_len)
        if plan_key == self._last_plan_key:
            if self._gu_offload is not None:
                self._gu_offload.reset_step(self._offloaded_layers)
            return

        total_bytes = torch.cuda.get_device_properties(self._device).total_memory
        static_bytes = max(
            self._base_model_bytes + self._opt_and_grad_bytes, torch.cuda.memory_allocated(self._device)
        )
        safety_bytes = max(_MIN_SAFETY_BYTES, int(total_bytes * _SAFETY_FRACTION))
        ckpt_b, gu_b, mlp_gpu_b, attn_b = self._bytes_per_token()
        n_layers = len(self._layers)
        all_ckpt_bytes = n_layers * ckpt_b * num_tokens + 6.0 * self._hidden * num_tokens
        budget = max(0.0, total_bytes - static_bytes - safety_bytes - all_ckpt_bytes)

        if self._sublayer_mode:
            un_mlp, un_attn, n_offload = self._solve_sublayer_knapsack(
                budget, num_tokens, n_layers, gu_b, mlp_gpu_b, attn_b
            )
            attn_keep = set(self._attn_priority[:un_attn])
            # Space offloaded MLPs evenly across 0..un_mlp-1 (stride >= 2), leaving the top layer(s) on GPU so
            # backward prefetches the first offloaded layer ahead of time with zero stall.
            if n_offload > 0 and un_mlp > 0:
                offload_positions = {int(i * un_mlp / n_offload) for i in range(n_offload)}
            else:
                offload_positions = set()
            offloaded_indices: list[int] = []
            for idx, layer in enumerate(self._layers):
                # Keep outer GradientCheckpointingLayer flag off in case Trainer enabled GC after __init__.
                layer.gradient_checkpointing = False
                layer._halo_ckpt_mlp = idx >= un_mlp
                layer._halo_ckpt_attn = idx not in attn_keep
                offload_this = idx in offload_positions
                layer._halo_offload_gu = offload_this
                if offload_this:
                    offloaded_indices.append(layer.self_attn.layer_idx)
            self._offloaded_layers = offloaded_indices
            if self._gu_offload is not None:
                self._gu_offload.reset_step(self._offloaded_layers)
            logger.info(
                f"Adaptive sub-layer checkpointing ({num_tokens} tokens, seq={seq_len}): "
                f"{un_mlp}/{n_layers} MLPs ({n_offload} gu-offloaded) and {un_attn}/{n_layers} Attns un-checkpointed "
                f"(budget={budget / (1024**3):.1f} GiB)"
            )
        else:
            whole_cost = (mlp_gpu_b + attn_b) * num_tokens
            un_layers = min(n_layers, int(budget // whole_cost)) if whole_cost > 0 else 0
            for idx, layer in enumerate(self._layers):
                layer.gradient_checkpointing = idx >= un_layers
            logger.info(
                f"Adaptive checkpointing ({num_tokens} tokens): {un_layers}/{n_layers} layers un-checkpointed "
                f"(budget={budget / (1024**3):.1f} GiB)"
            )
        self._last_plan_key = plan_key
