"""Fused CUDA kernels for Muse Glimmer's text decoder: centered (1+w) RMSNorm, weightless Q/K RMSNorm,
Liger RoPE, Halo fused SwiGLU, folded qk_scale_factor, and Triton fused attention output gating."""

from __future__ import annotations

import logging
from collections.abc import Callable

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from liger_kernel.ops.rms_norm import LigerRMSNormFunction
from liger_kernel.transformers.rope import liger_rotary_pos_emb
from transformers.models.muse_glimmer import modeling_muse_glimmer

from halo.env import env_flag
from halo.kernels.fused_glu import resolve_fused_glu_mul
from halo.models.gradient_checkpointing import patch_layer_forward
from halo.models.upstream.upstream_guard import verify_upstream_parameters

logger = logging.getLogger(__name__)

_MUSE_GLIMMER_FAST_KERNELS = env_flag("HALO_MUSE_GLIMMER_FAST_KERNELS", True)

_UPSTREAM_CENTERED_NORM_FORWARD = modeling_muse_glimmer.MuseGlimmerTextCenteredRMSNorm.forward
_UPSTREAM_RMS_NORM_FORWARD = modeling_muse_glimmer.MuseGlimmerRMSNorm.forward
_UPSTREAM_MLP_FORWARD = modeling_muse_glimmer.MuseGlimmerTextMLP.forward
_UPSTREAM_ATTN_FORWARD = modeling_muse_glimmer.MuseGlimmerTextAttention.forward
_UPSTREAM_APPLY_ROPE = modeling_muse_glimmer.apply_rotary_pos_emb

_GLU_MUL_ATTR = "_halo_muse_glu_mul"


@triton.jit(do_not_specialize=["n_elements"])
def _mul_sigmoid_fwd_kernel(a_ptr, g_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0).to(tl.int64)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    a = tl.load(a_ptr + offs, mask=mask).to(tl.float32)
    g = tl.load(g_ptr + offs, mask=mask).to(tl.float32)
    out = a * tl.sigmoid(g)
    tl.store(out_ptr + offs, out, mask=mask)


@triton.jit(do_not_specialize=["n_elements"])
def _mul_sigmoid_bwd_kernel(a_ptr, g_ptr, dout_ptr, da_ptr, dg_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0).to(tl.int64)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    a = tl.load(a_ptr + offs, mask=mask).to(tl.float32)
    g = tl.load(g_ptr + offs, mask=mask).to(tl.float32)
    dout = tl.load(dout_ptr + offs, mask=mask).to(tl.float32)
    s = tl.sigmoid(g)
    da = dout * s
    dg = da * a * (1.0 - s)
    tl.store(da_ptr + offs, da, mask=mask)
    tl.store(dg_ptr + offs, dg, mask=mask)


class _MulSigmoidFn(torch.autograd.Function):
    """Fused ``a * sigmoid(g)`` in fp32 compute without materializing ``sigmoid(g)`` in HBM."""

    @staticmethod
    def forward(ctx, a: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
        a_c = a.contiguous()
        g_c = g.contiguous()
        out = torch.empty_like(a_c)
        n = a_c.numel()
        block = 1024
        grid = (triton.cdiv(n, block),)
        _mul_sigmoid_fwd_kernel[grid](a_c, g_c, out, n, BLOCK=block)
        ctx.save_for_backward(a_c, g_c)
        return out

    @staticmethod
    def backward(ctx, dout: torch.Tensor):
        a_c, g_c = ctx.saved_tensors
        dout_c = dout.contiguous()
        da = torch.empty_like(a_c)
        dg = torch.empty_like(g_c)
        n = a_c.numel()
        block = 1024
        grid = (triton.cdiv(n, block),)
        _mul_sigmoid_bwd_kernel[grid](a_c, g_c, dout_c, da, dg, n, BLOCK=block)
        return da, dg


def fused_mul_sigmoid(a: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
    """``a * sigmoid(g)`` via Triton on CUDA, eager PyTorch on CPU."""
    if a.is_cuda and g.is_cuda and a.shape == g.shape and a.dtype == g.dtype and a.numel() > 0:
        return _MulSigmoidFn.apply(a, g)
    return a * torch.sigmoid(g)


def _centered_rms_norm_forward(self, x: torch.Tensor) -> torch.Tensor:
    """Fused Gemma-mode ``(1 + w) * rms_norm(x)`` via Liger Triton kernel on CUDA."""
    if x.is_cuda and x.dtype in (torch.bfloat16, torch.float16, torch.float32):
        weight = self.weight if self.weight.dtype == x.dtype else self.weight.to(x.dtype)
        return LigerRMSNormFunction.apply(x, weight, self.eps, 1.0, "gemma", False)
    return _UPSTREAM_CENTERED_NORM_FORWARD(self, x)


def _rms_norm_forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
    """Native fused ``F.rms_norm`` on CUDA for both weightless Q/K norms and final decoder norm."""
    if hidden_states.is_cuda:
        shape = (hidden_states.shape[-1],)
        weight = self.weight if self.with_scale else None
        if weight is not None and weight.dtype != hidden_states.dtype:
            return F.rms_norm(hidden_states.float(), shape, weight.float(), self.eps).type_as(hidden_states)
        return F.rms_norm(hidden_states, shape, weight, self.eps)
    return _UPSTREAM_RMS_NORM_FORWARD(self, hidden_states)


def _apply_rotary_pos_emb_fast(q, k, cos, sin, unsqueeze_dim=1):
    """Fused Liger RoPE on CUDA when ``unsqueeze_dim == 1``, exact upstream fallback otherwise."""
    if q.is_cuda and k.is_cuda and unsqueeze_dim == 1:
        return liger_rotary_pos_emb(q, k, cos, sin, unsqueeze_dim=1)
    return _UPSTREAM_APPLY_ROPE(q, k, cos, sin, unsqueeze_dim=unsqueeze_dim)


def _fused_mlp_forward(self, x: torch.Tensor) -> torch.Tensor:
    """Fused Triton GLU combine for ``MuseGlimmerTextMLP`` on CUDA."""
    if x.is_cuda:
        glu_mul: Callable | None = getattr(self, _GLU_MUL_ATTR, False)
        if glu_mul is False:
            glu_mul = resolve_fused_glu_mul(getattr(self, "act_fn", None))
            setattr(self, _GLU_MUL_ATTR, glu_mul)
        if glu_mul is not None:
            return self.down_proj(glu_mul(self.gate_proj(x), self.up_proj(x)))
    return _UPSTREAM_MLP_FORWARD(self, x)


def _fast_attention_forward(
    self,
    hidden_states: torch.Tensor,
    position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
    attention_mask: torch.Tensor | None = None,
    cache=None,
    **kwargs,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Attention forward folding ``qk_scale_factor`` into attention scaling and fusing output gating on CUDA."""
    if not hidden_states.is_cuda:
        if cache is not None:
            kwargs["cache"] = cache
        return _UPSTREAM_ATTN_FORWARD(
            self,
            hidden_states,
            position_embeddings=position_embeddings,
            attention_mask=attention_mask,
            **kwargs,
        )
    input_shape = hidden_states.shape[:-1]
    hidden_shape = (*input_shape, -1, self.head_dim)

    query_states = self.q_proj(hidden_states).view(hidden_shape).transpose(1, 2)
    key_states = self.k_proj(hidden_states).view(hidden_shape).transpose(1, 2)
    value_states = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)

    query_states = self.qk_norm(query_states)
    key_states = self.qk_norm(key_states)

    if position_embeddings is not None:
        cos, sin = position_embeddings
        query_states, key_states = _apply_rotary_pos_emb_fast(query_states, key_states, cos, sin)

    if cache is not None:
        key_states, value_states = cache.update(key_states, value_states, self.layer_idx, kwargs=kwargs)

    attention_interface: Callable = modeling_muse_glimmer.ALL_ATTENTION_FUNCTIONS.get_interface(
        self.config._attn_implementation, modeling_muse_glimmer.eager_attention_forward
    )

    attn_output, attn_weights = attention_interface(
        self,
        query_states,
        key_states,
        value_states,
        attention_mask,
        dropout=self.attention_dropout if self.training else 0.0,
        scaling=self.scaling * self.qk_scale_factor,
        sliding_window=self.sliding_window,
        **kwargs,
    )

    attn_output = attn_output.reshape(*input_shape, -1)
    attn_output = fused_mul_sigmoid(attn_output, self.gate_proj(hidden_states))
    attn_output = self.o_proj(attn_output)
    return attn_output, attn_weights


def apply_muse_glimmer_patches() -> None:
    """Install fused CUDA forwards on Muse Glimmer's text decoder classes; idempotent."""
    if not _MUSE_GLIMMER_FAST_KERNELS:
        return
    centered = modeling_muse_glimmer.MuseGlimmerTextCenteredRMSNorm
    if centered.forward is _centered_rms_norm_forward:
        return

    verify_upstream_parameters(centered.forward, ("self", "x"), "_centered_rms_norm_forward")
    verify_upstream_parameters(
        modeling_muse_glimmer.MuseGlimmerRMSNorm.forward, ("self", "hidden_states"), "_rms_norm_forward"
    )
    verify_upstream_parameters(
        modeling_muse_glimmer.MuseGlimmerTextMLP.forward, ("self", "x"), "_fused_mlp_forward"
    )
    verify_upstream_parameters(
        modeling_muse_glimmer.MuseGlimmerTextAttention.forward,
        ("self", "hidden_states", "position_embeddings", "attention_mask", "cache", "kwargs"),
        "_fast_attention_forward",
    )

    patch_layer_forward(centered, _centered_rms_norm_forward)
    patch_layer_forward(modeling_muse_glimmer.MuseGlimmerRMSNorm, _rms_norm_forward)
    patch_layer_forward(modeling_muse_glimmer.MuseGlimmerTextMLP, _fused_mlp_forward)
    patch_layer_forward(modeling_muse_glimmer.MuseGlimmerTextAttention, _fast_attention_forward)
    modeling_muse_glimmer.apply_rotary_pos_emb = _apply_rotary_pos_emb_fast
    logger.info("Applied fused CUDA kernels to Muse Glimmer text decoder")
