"""Muse Glimmer's text decoder on fused CUDA kernels: the centered ``1 + w`` norm on Liger's Gemma-mode RMSNorm, the
weightless and weighted norms on torch's fused RMSNorm, the SwiGLU on the fused GLU combine and the attention's output
gate on the sigmoid-gate kernel, each in upstream's order and precision, with their compiles warmed at load."""

from __future__ import annotations

import logging

import torch
import torch.nn.functional as F
from liger_kernel.ops.rms_norm import LigerRMSNormFunction
from torch import nn
from transformers.models.muse_glimmer import modeling_muse_glimmer

from halo.env import env_flag
from halo.kernels.fused_glu import resolve_fused_glu_mul
from halo.kernels.launch_bound import is_launch_bound
from halo.kernels.sigmoid_gate import sigmoid_gate, warm_sigmoid_gate
from halo.models.gradient_checkpointing import patch_layer_forward
from halo.models.kernel_warmups import register_kernel_warmup
from halo.models.upstream.upstream_guard import verify_upstream_parameters

logger = logging.getLogger(__name__)

_CENTERED_NORM = modeling_muse_glimmer.MuseGlimmerTextCenteredRMSNorm
_RMS_NORM = modeling_muse_glimmer.MuseGlimmerRMSNorm
_MLP = modeling_muse_glimmer.MuseGlimmerTextMLP
_ATTENTION = modeling_muse_glimmer.MuseGlimmerTextAttention
_UPSTREAM_CENTERED_NORM_FORWARD = _CENTERED_NORM.forward
_UPSTREAM_RMS_NORM_FORWARD = _RMS_NORM.forward
_UPSTREAM_MLP_FORWARD = _MLP.forward
# Row counts a norm or GLU kernel is warmed at: Triton keys an integer argument on its divisibility by 16.
_WARM_ROWS = (16, 17)


def uses_muse_glimmer_kernels() -> bool:
    return env_flag("HALO_MUSE_GLIMMER_KERNELS", True)


def _rows(x: torch.Tensor) -> int:
    return x.numel() // x.shape[-1]


def _centered_norm_forward(self, x: torch.Tensor) -> torch.Tensor:
    """Upstream's ``(1 + w) * rms_norm(x)`` in fp32, cast back once: Liger's Gemma casting mode."""
    if not x.is_cuda or is_launch_bound(_rows(x)):
        return _UPSTREAM_CENTERED_NORM_FORWARD(self, x)
    return LigerRMSNormFunction.apply(x, self.weight, self.eps, 1.0, "gemma", False)


def _rms_norm_forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
    """Upstream normalizes in fp32 and multiplies its weight there before the one cast back."""
    if not hidden_states.is_cuda:
        return _UPSTREAM_RMS_NORM_FORWARD(self, hidden_states)
    shape = (hidden_states.shape[-1],)
    if not self.with_scale:
        return F.rms_norm(hidden_states, shape, None, self.eps)
    return F.rms_norm(hidden_states.float(), shape, self.weight.float(), self.eps).type_as(hidden_states)


def _mlp_forward(self, x: torch.Tensor) -> torch.Tensor:
    glu_mul = resolve_fused_glu_mul(self.act_fn) if x.is_cuda and not is_launch_bound(_rows(x)) else None
    if glu_mul is None:
        return _UPSTREAM_MLP_FORWARD(self, x)
    return self.down_proj(glu_mul(self.gate_proj(x), self.up_proj(x)))


def _attention_forward(
    self,
    hidden_states: torch.Tensor,
    position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
    attention_mask: torch.Tensor | None = None,
    cache=None,
    **kwargs,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Upstream's forward with the output gate on one kernel where the micro-batch is not launch-bound."""
    input_shape = hidden_states.shape[:-1]
    hidden_shape = (*input_shape, -1, self.head_dim)
    query_states = self.q_proj(hidden_states).view(hidden_shape).transpose(1, 2)
    key_states = self.k_proj(hidden_states).view(hidden_shape).transpose(1, 2)
    value_states = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)
    query_states = self.qk_norm(query_states) * self.qk_scale_factor
    key_states = self.qk_norm(key_states)
    if position_embeddings is not None:
        cos, sin = position_embeddings
        query_states, key_states = modeling_muse_glimmer.apply_rotary_pos_emb(query_states, key_states, cos, sin)
    if cache is not None:
        key_states, value_states = cache.update(key_states, value_states, self.layer_idx, kwargs=kwargs)
    attention_interface = modeling_muse_glimmer.ALL_ATTENTION_FUNCTIONS.get_interface(
        self.config._attn_implementation, modeling_muse_glimmer.eager_attention_forward
    )
    attn_output, attn_weights = attention_interface(
        self,
        query_states,
        key_states,
        value_states,
        attention_mask,
        dropout=self.attention_dropout if self.training else 0.0,
        scaling=self.scaling,
        sliding_window=self.sliding_window,
        **kwargs,
    )
    attn_output = attn_output.reshape(*input_shape, -1).contiguous()
    gate = self.gate_proj(hidden_states)
    if is_launch_bound(_rows(attn_output)):
        attn_output = attn_output * torch.sigmoid(gate)
    else:
        attn_output = sigmoid_gate(attn_output, gate)
    return self.o_proj(attn_output), attn_weights


def _warm_centered_norm(device: torch.device, dtype: torch.dtype, width: int, eps: float) -> None:
    weight = torch.zeros(width, dtype=dtype, device=device, requires_grad=True)
    for rows in _WARM_ROWS:
        x = torch.zeros(rows, width, dtype=dtype, device=device, requires_grad=True)
        out = LigerRMSNormFunction.apply(x, weight, eps, 1.0, "gemma", False)
        torch.autograd.grad(out, (x, weight), torch.ones_like(out))


def _warm_glu(glu_mul, device: torch.device, dtype: torch.dtype, width: int) -> None:
    for rows in _WARM_ROWS:
        gate = torch.zeros(rows, width, dtype=dtype, device=device, requires_grad=True)
        up = torch.zeros_like(gate, requires_grad=True)
        out = glu_mul(gate, up)
        torch.autograd.grad(out, (gate, up), torch.ones_like(out))


def warm_muse_glimmer_kernels(model: nn.Module) -> None:
    """Compile every kernel the patched forwards launch, forward and backward, at each width and dtype ``model`` holds
    on CUDA, so no step compiles one. Rank-local, no collective."""
    norms, glus, gates = set(), {}, set()
    for module in model.modules():
        if type(module) is _CENTERED_NORM and module.weight.is_cuda:
            norms.add((module.weight.device, module.weight.dtype, module.weight.numel(), module.eps))
        elif type(module) is _MLP and module.up_proj.weight.is_cuda:
            glu_mul = resolve_fused_glu_mul(module.act_fn)
            weight = module.up_proj.weight
            if glu_mul is not None:
                glus.setdefault((weight.device, weight.dtype, weight.shape[0]), glu_mul)
        elif type(module) is _ATTENTION and module.gate_proj.weight.is_cuda:
            gates.add((module.gate_proj.weight.device, module.gate_proj.weight.dtype))
    for layout in sorted(norms, key=str):
        _warm_centered_norm(*layout)
    for layout, glu_mul in sorted(glus.items(), key=str):
        _warm_glu(glu_mul, *layout)
    for layout in sorted(gates, key=str):
        warm_sigmoid_gate(*layout)


def apply_muse_glimmer_patches() -> None:
    """Idempotent; a no-op with ``HALO_MUSE_GLIMMER_KERNELS=0``."""
    if not uses_muse_glimmer_kernels() or _CENTERED_NORM.forward is _centered_norm_forward:
        return
    verify_upstream_parameters(_CENTERED_NORM.forward, ("self", "x"), "_centered_norm_forward")
    verify_upstream_parameters(_RMS_NORM.forward, ("self", "hidden_states"), "_rms_norm_forward")
    verify_upstream_parameters(_MLP.forward, ("self", "x"), "_mlp_forward")
    verify_upstream_parameters(
        _ATTENTION.forward,
        ("self", "hidden_states", "position_embeddings", "attention_mask", "cache", "kwargs"),
        "_attention_forward",
    )
    patch_layer_forward(_CENTERED_NORM, _centered_norm_forward)
    patch_layer_forward(_RMS_NORM, _rms_norm_forward)
    patch_layer_forward(_MLP, _mlp_forward)
    patch_layer_forward(_ATTENTION, _attention_forward)
    register_kernel_warmup(warm_muse_glimmer_kernels)
    logger.info("Muse Glimmer's text decoder runs on fused CUDA kernels (HALO_MUSE_GLIMMER_KERNELS=0 for upstream's)")
