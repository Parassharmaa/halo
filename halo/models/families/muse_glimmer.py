"""Muse Glimmer's text decoder on fused CUDA kernels and single-GPU LoRA fast path: centered ``1 + w`` norm on Liger's
Gemma-mode RMSNorm, weightless/weighted norms on torch's fused RMSNorm, packed zero-copy ``gate+up`` MLP and
``q+k+v+gate`` attention projections (with exact RNG-replayed LoRA dropout), in-place SiLU/sigmoid recompute, and
sub-layer checkpointing."""

from __future__ import annotations

import functools
import logging

import torch
import torch.nn.functional as F
from liger_kernel.ops.rms_norm import LigerRMSNormFunction, rms_norm_backward, rms_norm_forward
from peft.tuners.lora.layer import Linear as LoraLinear
from torch import nn
from torch.utils.checkpoint import checkpoint as torch_checkpoint
from transformers.models.muse_glimmer import modeling_muse_glimmer

from halo.env import env_flag
from halo.kernels.fp32_matmul import mm_fp32
from halo.kernels.fused_glu import (
    GluCombine,
    _glu_forward,
    resolve_fused_glu_mul,
    silu_bwd_and_recompute_inplace,
    warm_silu_bwd_and_recompute,
)
from halo.kernels.fused_rope import fused_apply_rotary_pos_emb, warm_fused_rope
from halo.kernels.sigmoid_gate import (
    sigmoid_gate,
    sigmoid_gate_bwd_and_recompute_inplace,
    sigmoid_gate_forward_raw,
    warm_sigmoid_gate,
)
from halo.models.gradient_checkpointing import patch_layer_forward
from halo.models.kernel_warmups import register_kernel_warmup
from halo.models.upstream.upstream_guard import verify_upstream_parameters

logger = logging.getLogger(__name__)

_CENTERED_NORM = modeling_muse_glimmer.MuseGlimmerTextCenteredRMSNorm
_RMS_NORM = modeling_muse_glimmer.MuseGlimmerRMSNorm
_MLP = modeling_muse_glimmer.MuseGlimmerTextMLP
_ATTENTION = modeling_muse_glimmer.MuseGlimmerTextAttention
_DECODER_LAYER = modeling_muse_glimmer.MuseGlimmerTextDecoderLayer
_UPSTREAM_CENTERED_NORM_FORWARD = _CENTERED_NORM.forward
_UPSTREAM_RMS_NORM_FORWARD = _RMS_NORM.forward
_UPSTREAM_MLP_FORWARD = _MLP.forward
# Row counts a norm or GLU kernel is warmed at: Triton keys an integer argument on its divisibility by 16.
_WARM_ROWS = (16, 17)
_TENSOR_CORE_DTYPES = (torch.bfloat16, torch.float16)
_SILU_COMBINE = GluCombine.silu()


def uses_muse_glimmer_kernels() -> bool:
    return env_flag("HALO_MUSE_GLIMMER_KERNELS", True)


def uses_muse_glimmer_fused_lora() -> bool:
    return env_flag("HALO_MUSE_GLIMMER_FUSED_LORA", True)


def _dropout_replay(
    x: torch.Tensor, p: float, rng_state: torch.Tensor, *, inplace: bool = False
) -> torch.Tensor:
    """Apply the exact CUDA dropout mask produced from ``rng_state`` without retaining a mask tensor in GPU memory."""
    cur_state = torch.cuda.get_rng_state(x.device)
    torch.cuda.set_rng_state(rng_state, x.device)
    try:
        return F.dropout(x, p=p, training=True, inplace=inplace)
    finally:
        torch.cuda.set_rng_state(cur_state, x.device)


def _centered_norm_forward(self, x: torch.Tensor) -> torch.Tensor:
    """Upstream's ``(1 + w) * rms_norm(x)`` in fp32, cast back once: Liger's Gemma casting mode."""
    if not x.is_cuda:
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
    glu_mul = resolve_fused_glu_mul(self.act_fn) if x.is_cuda else None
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
    """Upstream's forward with the output gate on one fused Triton kernel."""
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
    attn_output = attn_output.reshape(*input_shape, -1)
    gate = self.gate_proj(hidden_states)
    attn_output = sigmoid_gate(attn_output, gate)
    return self.o_proj(attn_output), attn_weights


class _FusedPreNormMLPBlockFn(torch.autograd.Function):
    """Fused ``pre_feedforward_layernorm`` + packed ``gate_proj/up_proj`` + SwiGLU + ``down_proj`` with frozen base
    weights and plain LoRA adapters (with exact RNG-replayed dropout and optional async CPU ``gu`` offload). Never
    retains ``x_norm``, ``mid`` or dropout masks across backward."""

    @staticmethod
    def forward(
        ctx,
        res1: torch.Tensor,
        pre_w: torch.Tensor,
        w_gu: torch.Tensor,
        w_d: torch.Tensor,
        a_g: torch.Tensor,
        b_g: torch.Tensor,
        a_u: torch.Tensor,
        b_u: torch.Tensor,
        a_d: torch.Tensor,
        b_d: torch.Tensor,
        eps: float,
        scaling: float,
        dropout_p: float,
        training: bool,
        offload_mgr,
        layer_idx: int,
        offload_gu: bool,
    ) -> torch.Tensor:
        res2d = res1.contiguous().view(-1, res1.shape[-1])
        dtype = res2d.dtype
        use_drop = training and dropout_p > 0.0
        x_norm, _, _, _, _, _ = rms_norm_forward(res2d, pre_w, eps, 1.0, "gemma", False)
        do_offload = offload_gu and offload_mgr is not None
        if do_offload:
            gu, d2h_slot = offload_mgr.acquire_d2h_buf((x_norm.shape[0], w_gu.shape[0]), dtype)
            torch.mm(x_norm, w_gu.t(), out=gu)
        else:
            d2h_slot = -1
            gu = F.linear(x_norm, w_gu)
        inter = w_gu.shape[0] // 2
        rank = a_g.shape[0]
        if use_drop:
            rng_gu = torch.cuda.get_rng_state(x_norm.device)
            h_g = mm_fp32(F.dropout(x_norm, p=dropout_p, training=True), a_g.to(dtype).t())
            h_u = mm_fp32(F.dropout(x_norm, p=dropout_p, training=True), a_u.to(dtype).t())
            h_gu = torch.cat((h_g, h_u), dim=-1)
        else:
            rng_gu = None
            a_gu = torch.cat((a_g, a_u), dim=0)
            h_gu = mm_fp32(x_norm, a_gu.to(dtype).t())
        gu[:, :inter].addmm_(h_gu[:, :rank].to(dtype), b_g.to(dtype).t(), alpha=scaling)
        gu[:, inter:].addmm_(h_gu[:, rank:].to(dtype), b_u.to(dtype).t(), alpha=scaling)

        mid = _glu_forward(gu[:, :inter], gu[:, inter:], _SILU_COMBINE)
        # Start async D2H offload of staging slot right before down_proj with zero new GPU allocations.
        if do_offload:
            offload_mgr.offload_slot(layer_idx, d2h_slot)
            saved_gu = None
        else:
            saved_gu = gu
        if use_drop:
            rng_d = torch.cuda.get_rng_state(mid.device)
            h_d = mm_fp32(F.dropout(mid, p=dropout_p, training=True), a_d.to(dtype).t())
        else:
            rng_d = None
            h_d = mm_fp32(mid, a_d.to(dtype).t())
        out = F.linear(mid, w_d)
        out.addmm_(h_d.to(dtype), b_d.to(dtype).t(), alpha=scaling)
        if saved_gu is not None:
            ctx.save_for_backward(res2d, pre_w, saved_gu, h_gu, h_d, w_gu, w_d, a_g, b_g, a_u, b_u, a_d, b_d)
        else:
            ctx.save_for_backward(res2d, pre_w, h_gu, h_d, w_gu, w_d, a_g, b_g, a_u, b_u, a_d, b_d)
        ctx.eps, ctx.scaling, ctx.x_shape = eps, scaling, res1.shape
        ctx.dropout_p, ctx.use_drop = dropout_p, use_drop
        ctx.rng_gu, ctx.rng_d = rng_gu, rng_d
        ctx.offload_mgr, ctx.layer_idx, ctx.offload_gu = offload_mgr, layer_idx, (saved_gu is None)
        return out.view(*res1.shape[:-1], out.shape[-1])

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        if ctx.offload_gu:
            res2d, pre_w, h_gu, h_d, w_gu, w_d, a_g, b_g, a_u, b_u, a_d, b_d = ctx.saved_tensors
        else:
            res2d, pre_w, gu, h_gu, h_d, w_gu, w_d, a_g, b_g, a_u, b_u, a_d, b_d = ctx.saved_tensors
        if ctx.offload_mgr is not None:
            ctx.offload_mgr.prefetch_before(ctx.layer_idx)
        sc = ctx.scaling
        go = grad_out.reshape(-1, grad_out.shape[-1])
        dtype = go.dtype
        rank = a_g.shape[0]
        use_drop = ctx.use_drop
        dp = ctx.dropout_p

        gh_d = mm_fp32(go, b_d.to(dtype)).mul_(sc)
        gh_d_half = gh_d.to(dtype)
        g_mid = torch.mm(go, w_d)
        if use_drop:
            g_mid.add_(_dropout_replay(torch.mm(gh_d_half, a_d.to(dtype)), dp, ctx.rng_d, inplace=True))
        else:
            g_mid.addmm_(gh_d_half, a_d.to(dtype))
        gb_d = mm_fp32(go.t(), h_d.to(dtype)).mul_(sc).to(b_d.dtype)

        slot = -1
        if ctx.offload_gu:
            gu, slot = ctx.offload_mgr.acquire(ctx.layer_idx)
        inter = gu.shape[-1] // 2
        # In-place single-pass SiLU backward + mid recompute: gu becomes dgu, g_mid becomes mid (0 bytes allocated).
        silu_bwd_and_recompute_inplace(gu, g_mid)
        if use_drop:
            _dropout_replay(g_mid, dp, ctx.rng_d, inplace=True)
        ga_d = mm_fp32(gh_d_half.t(), g_mid).to(a_d.dtype)
        del g_mid

        dg, du = gu[:, :inter], gu[:, inter:]
        gh_g = mm_fp32(dg, b_g.to(dtype)).mul_(sc).to(dtype)
        gh_u = mm_fp32(du, b_u.to(dtype)).mul_(sc).to(dtype)
        gx_norm = torch.mm(gu, w_gu)
        gb_g = mm_fp32(dg.t(), h_gu[:, :rank].to(dtype)).mul_(sc).to(b_g.dtype)
        gb_u = mm_fp32(du.t(), h_gu[:, rank:].to(dtype)).mul_(sc).to(b_u.dtype)
        if slot >= 0:
            ctx.offload_mgr.release(slot)
        if use_drop:
            cur_rng = torch.cuda.get_rng_state(gx_norm.device)
            torch.cuda.set_rng_state(ctx.rng_gu, gx_norm.device)
            try:
                gx_norm.add_(F.dropout(torch.mm(gh_g, a_g.to(dtype)), p=dp, training=True, inplace=True))
                gx_norm.add_(F.dropout(torch.mm(gh_u, a_u.to(dtype)), p=dp, training=True, inplace=True))
            finally:
                torch.cuda.set_rng_state(cur_rng, gx_norm.device)
        else:
            gh_gu = torch.cat((gh_g, gh_u), dim=-1)
            a_gu = torch.cat((a_g, a_u), dim=0).to(dtype)
            gx_norm.addmm_(gh_gu, a_gu)

        # Direct Liger RMSNorm forward + backward (pre_w is frozen): avoids building an inner autograd graph.
        x_norm, x_in, rstd, block_size, num_warps, casting_mode = rms_norm_forward(
            res2d, pre_w, ctx.eps, 1.0, "gemma", False
        )
        if use_drop:
            cur_rng = torch.cuda.get_rng_state(x_norm.device)
            torch.cuda.set_rng_state(ctx.rng_gu, x_norm.device)
            try:
                ga_g = mm_fp32(gh_g.t(), F.dropout(x_norm, p=dp, training=True)).to(a_g.dtype)
                ga_u = mm_fp32(gh_u.t(), F.dropout(x_norm, p=dp, training=True)).to(a_u.dtype)
            finally:
                torch.cuda.set_rng_state(cur_rng, x_norm.device)
        else:
            ga_gu = mm_fp32(gh_gu.t(), x_norm)
            ga_g = ga_gu[:rank].to(a_g.dtype)
            ga_u = ga_gu[rank:].to(a_u.dtype)
        del x_norm
        d_res, _ = rms_norm_backward(gx_norm, x_in, pre_w, rstd, 1.0, casting_mode, block_size, num_warps, False, False)
        return (
            d_res.view(ctx.x_shape),
            None,
            None,
            None,
            ga_g,
            gb_g,
            ga_u,
            gb_u,
            ga_d,
            gb_d,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        )


class _FusedQKVG(torch.autograd.Function):
    """Packed ``q_proj + k_proj + v_proj + gate_proj`` (one base GEMM + one ``dX`` GEMM, with exact RNG dropout)."""

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        w_qkvg: torch.Tensor,
        a_q: torch.Tensor,
        b_q: torch.Tensor,
        a_k: torch.Tensor,
        b_k: torch.Tensor,
        a_v: torch.Tensor,
        b_v: torch.Tensor,
        scaling: float,
        dims: tuple[int, int, int, int],
        dropout_p: float,
        training: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        x2d = x.reshape(-1, x.shape[-1])
        dtype = x2d.dtype
        dq, dk, dv, _ = dims
        rank = a_q.shape[0]
        use_drop = training and dropout_p > 0.0
        out = F.linear(x2d, w_qkvg)
        if use_drop:
            rng_qkv = torch.cuda.get_rng_state(x2d.device)
            hq = mm_fp32(F.dropout(x2d, p=dropout_p, training=True), a_q.to(dtype).t())
            hk = mm_fp32(F.dropout(x2d, p=dropout_p, training=True), a_k.to(dtype).t())
            hv = mm_fp32(F.dropout(x2d, p=dropout_p, training=True), a_v.to(dtype).t())
            h = torch.cat((hq, hk, hv), dim=-1)
        else:
            rng_qkv = None
            a_qkv = torch.cat((a_q, a_k, a_v), dim=0)
            h = mm_fp32(x2d, a_qkv.to(dtype).t())
        out[:, :dq].addmm_(h[:, :rank].to(dtype), b_q.to(dtype).t(), alpha=scaling)
        out[:, dq : dq + dk].addmm_(h[:, rank : 2 * rank].to(dtype), b_k.to(dtype).t(), alpha=scaling)
        out[:, dq + dk : dq + dk + dv].addmm_(h[:, 2 * rank :].to(dtype), b_v.to(dtype).t(), alpha=scaling)
        ctx.save_for_backward(x2d, h, w_qkvg, a_q, b_q, a_k, b_k, a_v, b_v)
        ctx.scaling, ctx.dims, ctx.x_shape = scaling, dims, x.shape
        ctx.dropout_p, ctx.use_drop, ctx.rng_qkv = dropout_p, use_drop, rng_qkv
        out3 = out.view(*x.shape[:-1], -1)
        return (
            out3[..., :dq],
            out3[..., dq : dq + dk],
            out3[..., dq + dk : dq + dk + dv],
            out3[..., dq + dk + dv :],
        )

    @staticmethod
    def backward(ctx, gq: torch.Tensor, gk: torch.Tensor, gv: torch.Tensor, gg: torch.Tensor):
        x2d, h, w_qkvg, a_q, b_q, a_k, b_k, a_v, b_v = ctx.saved_tensors
        sc = ctx.scaling
        dq, dk, dv, dg = ctx.dims
        dtype = gq.dtype
        rank = a_q.shape[0]
        use_drop = ctx.use_drop
        dp = ctx.dropout_p
        gq2, gk2, gv2, gg2 = gq.reshape(-1, dq), gk.reshape(-1, dk), gv.reshape(-1, dv), gg.reshape(-1, dg)
        gall = torch.cat((gq2, gk2, gv2, gg2), dim=-1)
        gx = torch.mm(gall, w_qkvg)
        ghq = mm_fp32(gq2, b_q.to(dtype)).mul_(sc).to(dtype)
        ghk = mm_fp32(gk2, b_k.to(dtype)).mul_(sc).to(dtype)
        ghv = mm_fp32(gv2, b_v.to(dtype)).mul_(sc).to(dtype)
        if use_drop:
            cur_rng = torch.cuda.get_rng_state(gx.device)
            torch.cuda.set_rng_state(ctx.rng_qkv, gx.device)
            try:
                gx.add_(F.dropout(torch.mm(ghq, a_q.to(dtype)), p=dp, training=True, inplace=True))
                gx.add_(F.dropout(torch.mm(ghk, a_k.to(dtype)), p=dp, training=True, inplace=True))
                gx.add_(F.dropout(torch.mm(ghv, a_v.to(dtype)), p=dp, training=True, inplace=True))
                torch.cuda.set_rng_state(ctx.rng_qkv, gx.device)
                ga_q = mm_fp32(ghq.t(), F.dropout(x2d, p=dp, training=True)).to(a_q.dtype)
                ga_k = mm_fp32(ghk.t(), F.dropout(x2d, p=dp, training=True)).to(a_k.dtype)
                ga_v = mm_fp32(ghv.t(), F.dropout(x2d, p=dp, training=True)).to(a_v.dtype)
            finally:
                torch.cuda.set_rng_state(cur_rng, gx.device)
        else:
            gh = torch.cat((ghq, ghk, ghv), dim=-1)
            a_qkv = torch.cat((a_q, a_k, a_v), dim=0).to(dtype)
            gx.addmm_(gh, a_qkv)
            ga = mm_fp32(gh.t(), x2d)
            ga_q = ga[:rank].to(a_q.dtype)
            ga_k = ga[rank : 2 * rank].to(a_k.dtype)
            ga_v = ga[2 * rank :].to(a_v.dtype)
        gb_q = mm_fp32(gq2.t(), h[:, :rank].to(dtype)).mul_(sc).to(b_q.dtype)
        gb_k = mm_fp32(gk2.t(), h[:, rank : 2 * rank].to(dtype)).mul_(sc).to(b_k.dtype)
        gb_v = mm_fp32(gv2.t(), h[:, 2 * rank :].to(dtype)).mul_(sc).to(b_v.dtype)
        return gx.view(ctx.x_shape), None, ga_q, gb_q, ga_k, gb_k, ga_v, gb_v, None, None, None, None


class _FusedGateOProj(torch.autograd.Function):
    """Fused ``sigmoid_gate(attn_out, gate)`` + ``o_proj`` with frozen base weight and plain LoRA: avoids retaining
    ``gated_attn`` across backward by recomputing it in place during the single-pass gate backward."""

    @staticmethod
    def forward(
        ctx,
        attn_out: torch.Tensor,
        gate: torch.Tensor,
        w_o: torch.Tensor,
        a_o: torch.Tensor,
        b_o: torch.Tensor,
        scaling: float,
        dropout_p: float,
        training: bool,
    ) -> torch.Tensor:
        a2d = attn_out.contiguous().view(-1, attn_out.shape[-1])
        g2d = gate.contiguous().view(-1, gate.shape[-1])
        dtype = a2d.dtype
        use_drop = training and dropout_p > 0.0
        gated = sigmoid_gate_forward_raw(a2d, g2d)
        if use_drop:
            rng_o = torch.cuda.get_rng_state(gated.device)
            h_o = mm_fp32(F.dropout(gated, p=dropout_p, training=True), a_o.to(dtype).t())
        else:
            rng_o = None
            h_o = mm_fp32(gated, a_o.to(dtype).t())
        out = F.linear(gated, w_o)
        out.addmm_(h_o.to(dtype), b_o.to(dtype).t(), alpha=scaling)
        ctx.save_for_backward(a2d, g2d, h_o, w_o, a_o, b_o)
        ctx.scaling, ctx.in_shape = scaling, attn_out.shape
        ctx.dropout_p, ctx.use_drop, ctx.rng_o = dropout_p, use_drop, rng_o
        return out.view(*attn_out.shape[:-1], out.shape[-1])

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        a2d, g2d, h_o, w_o, a_o, b_o = ctx.saved_tensors
        sc = ctx.scaling
        go = grad_out.reshape(-1, grad_out.shape[-1])
        dtype = go.dtype
        use_drop = ctx.use_drop
        dp = ctx.dropout_p
        gh_o = mm_fp32(go, b_o.to(dtype)).mul_(sc).to(dtype)
        g_gated = torch.mm(go, w_o)
        if use_drop:
            g_gated.add_(_dropout_replay(torch.mm(gh_o, a_o.to(dtype)), dp, ctx.rng_o, inplace=True))
        else:
            g_gated.addmm_(gh_o, a_o.to(dtype))
        gb_o = mm_fp32(go.t(), h_o.to(dtype)).mul_(sc).to(b_o.dtype)
        # Single-pass gate backward: overwrites g_gated in place with recomputed gated_attn!
        da, dg = sigmoid_gate_bwd_and_recompute_inplace(a2d, g2d, g_gated)
        if use_drop:
            _dropout_replay(g_gated, dp, ctx.rng_o, inplace=True)
        ga_o = mm_fp32(gh_o.t(), g_gated).to(a_o.dtype)
        return da.view(ctx.in_shape), dg.view(ctx.in_shape), None, ga_o, gb_o, None, None, None


def _is_plain_frozen_linear(module: nn.Module) -> bool:
    return (
        type(module) is nn.Linear
        and type(module.weight.data) is torch.Tensor
        and module.weight.is_cuda
        and module.weight.dtype in _TENSOR_CORE_DTYPES
        and module.weight.numel() > 0
        and not module.weight.requires_grad
        and module.bias is None
        and "forward" not in vars(module)
        and not (module._forward_hooks or module._forward_pre_hooks)
    )


def _extract_plain_lora(module: nn.Module) -> tuple[nn.Linear, torch.Tensor, torch.Tensor, float, float] | None:
    if type(module) is not LoraLinear:
        return None
    if module.disable_adapters or module.merged or len(module.active_adapters) != 1:
        return None
    adapter = module.active_adapters[0]
    if adapter not in module.lora_A or adapter in module.lora_variant or module.use_dora.get(adapter, False):
        return None
    if module._forward_hooks or module._forward_pre_hooks:
        return None
    base = module.get_base_layer()
    if not _is_plain_frozen_linear(base):
        return None
    dropout = module.lora_dropout[adapter]
    if isinstance(dropout, nn.Dropout):
        dropout_p = float(dropout.p)
    elif isinstance(dropout, nn.Identity):
        dropout_p = 0.0
    else:
        return None
    lora_a, lora_b = module.lora_A[adapter], module.lora_B[adapter]
    if (
        type(lora_a) is not nn.Linear
        or type(lora_b) is not nn.Linear
        or lora_a.bias is not None
        or lora_b.bias is not None
        or type(lora_a.weight.data) is not torch.Tensor
        or type(lora_b.weight.data) is not torch.Tensor
        or not lora_a.weight.requires_grad
        or not lora_b.weight.requires_grad
    ):
        return None
    return base, lora_a.weight, lora_b.weight, float(module.scaling[adapter]), dropout_p


def _fused_layer_forward(
    self,
    hidden_states: torch.Tensor,
    position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
    attention_mask: torch.Tensor | None = None,
    position_ids: torch.LongTensor | None = None,
    cache=None,
    **kwargs,
) -> torch.Tensor:
    """Sub-layer checkpointing + fused pre-norm MLP and packed QKVG/gate-o_proj attention."""
    can_fuse = (
        hidden_states.is_cuda
        and hidden_states.dtype in _TENSOR_CORE_DTYPES
        and cache is None
        and not kwargs.get("output_attentions", False)
    )
    if not can_fuse:
        return _DECODER_LAYER.forward(
            self,
            hidden_states,
            position_embeddings=position_embeddings,
            attention_mask=attention_mask,
            position_ids=position_ids,
            cache=cache,
            **kwargs,
        )

    sa = self.self_attn
    pre_w = self.pre_feedforward_layernorm.weight
    pre_eps = self.pre_feedforward_layernorm.eps
    w_gu, w_d, a_g, b_g, a_u, b_u, a_d, b_d, sc_m, dp_m = self._halo_mlp_pack
    w_qkvg, dims, a_q, b_q, a_k, b_k, a_v, b_v, w_o, a_o, b_o, sc_a, dp_a, qk_scale_w = self._halo_attn_pack
    training = self.training

    def _attn_block(h: torch.Tensor, pos_emb, attn_mask, pos_ids) -> torch.Tensor:
        x = self.input_layernorm(h)
        input_shape = x.shape[:-1]
        hidden_shape = (*input_shape, -1, sa.head_dim)
        q, k, v, gate = _FusedQKVG.apply(x, w_qkvg, a_q, b_q, a_k, b_k, a_v, b_v, sc_a, dims, dp_a, training)
        q = q.view(hidden_shape).transpose(1, 2)
        k = k.view(hidden_shape).transpose(1, 2)
        v = v.view(hidden_shape).transpose(1, 2)
        q = F.rms_norm(q, (sa.head_dim,), qk_scale_w, sa.qk_norm.eps)
        k = F.rms_norm(k, (sa.head_dim,), None, sa.qk_norm.eps)
        if pos_emb is not None:
            cos, sin = pos_emb
            q, k = fused_apply_rotary_pos_emb(q, k, cos, sin)
        attn_interface = modeling_muse_glimmer.ALL_ATTENTION_FUNCTIONS.get_interface(
            sa.config._attn_implementation, modeling_muse_glimmer.eager_attention_forward
        )
        attn_out, _ = attn_interface(
            sa,
            q,
            k,
            v,
            attn_mask,
            dropout=sa.attention_dropout if sa.training else 0.0,
            scaling=sa.scaling,
            sliding_window=sa.sliding_window,
            position_ids=pos_ids,
            **kwargs,
        )
        attn_out = attn_out.reshape(*input_shape, -1)
        o_out = _FusedGateOProj.apply(attn_out, gate, w_o, a_o, b_o, sc_a, dp_a, training)
        return h + self.post_attention_layernorm(o_out)

    def _mlp_block(h: torch.Tensor) -> torch.Tensor:
        grad_on = training and torch.is_grad_enabled()
        offload_mgr = getattr(self, "_halo_gu_offload_mgr", None) if grad_on else None
        offload_gu = bool(grad_on and getattr(self, "_halo_offload_gu", False) and not self._halo_ckpt_mlp)
        out = _FusedPreNormMLPBlockFn.apply(
            h,
            pre_w,
            w_gu,
            w_d,
            a_g,
            b_g,
            a_u,
            b_u,
            a_d,
            b_d,
            pre_eps,
            sc_m,
            dp_m,
            training,
            offload_mgr,
            sa.layer_idx,
            offload_gu,
        )
        return h + self.post_feedforward_layernorm(out)

    def _whole_block(h: torch.Tensor, pos_emb, attn_mask, pos_ids) -> torch.Tensor:
        return _mlp_block(_attn_block(h, pos_emb, attn_mask, pos_ids))

    grad_active = training and torch.is_grad_enabled()
    ckpt_attn = grad_active and self._halo_ckpt_attn
    ckpt_mlp = grad_active and self._halo_ckpt_mlp
    if ckpt_attn and ckpt_mlp:
        # One whole-layer checkpoint retains 1x hidden instead of 2x hidden.
        return torch_checkpoint(
            _whole_block, hidden_states, position_embeddings, attention_mask, position_ids, use_reentrant=False
        )
    if ckpt_attn:
        hidden_states = torch_checkpoint(
            _attn_block, hidden_states, position_embeddings, attention_mask, position_ids, use_reentrant=False
        )
    else:
        hidden_states = _attn_block(hidden_states, position_embeddings, attention_mask, position_ids)
    if ckpt_mlp:
        return torch_checkpoint(_mlp_block, hidden_states, use_reentrant=False)
    return _mlp_block(hidden_states)


def install_muse_glimmer_lora_fast_path(model: nn.Module, *, gradient_checkpointing: bool = False) -> int:
    """Zero-copy pack frozen base weights and install fused PreNorm+MLP, QKVG, and Gate+OProj forwards on eligible
    single-GPU Muse Glimmer LoRA decoder layers. Returns installed layer count."""
    if not uses_muse_glimmer_kernels() or not uses_muse_glimmer_fused_lora():
        return 0
    installed = 0
    warmed_glu: set[tuple[torch.device, torch.dtype, int]] = set()
    warmed_gate: set[tuple[torch.device, torch.dtype]] = set()
    warmed_rope: set[tuple[torch.device, torch.dtype, int, int, int]] = set()
    qk_scale_cache: dict[tuple[torch.device, torch.dtype, int, float], torch.Tensor] = {}

    for module in model.modules():
        if type(module) is not _DECODER_LAYER or "forward" in module.__dict__:
            continue
        if (
            type(module.pre_feedforward_layernorm) is not _CENTERED_NORM
            or module.pre_feedforward_layernorm.weight.requires_grad
            or not module.pre_feedforward_layernorm.weight.is_cuda
        ):
            continue
        if resolve_fused_glu_mul(module.mlp.act_fn) != _SILU_COMBINE:
            continue

        mlp_g = _extract_plain_lora(module.mlp.gate_proj)
        mlp_u = _extract_plain_lora(module.mlp.up_proj)
        mlp_d = _extract_plain_lora(module.mlp.down_proj)
        sa = module.self_attn
        attn_q = _extract_plain_lora(sa.q_proj)
        attn_k = _extract_plain_lora(sa.k_proj)
        attn_v = _extract_plain_lora(sa.v_proj)
        attn_o = _extract_plain_lora(sa.o_proj)
        if not (
            mlp_g
            and mlp_u
            and mlp_d
            and attn_q
            and attn_k
            and attn_v
            and attn_o
            and _is_plain_frozen_linear(sa.gate_proj)
        ):
            continue
        base_g, a_g, b_g, sc_g, dp_g = mlp_g
        base_u, a_u, b_u, sc_u, dp_u = mlp_u
        base_d, a_d, b_d, sc_d, dp_d = mlp_d
        base_q, a_q, b_q, sc_q, dp_q = attn_q
        base_k, a_k, b_k, sc_k, dp_k = attn_k
        base_v, a_v, b_v, sc_v, dp_v = attn_v
        base_o, a_o, b_o, sc_o, dp_o = attn_o
        if not (
            sc_g == sc_u == sc_d
            and dp_g == dp_u == dp_d
            and sc_q == sc_k == sc_v == sc_o
            and dp_q == dp_k == dp_v == dp_o
        ):
            continue
        if not (a_g.shape[0] == a_u.shape[0] and a_q.shape[0] == a_k.shape[0] == a_v.shape[0]):
            continue

        # Zero-copy pack frozen MLP gate+up weights into one contiguous buffer (old storages freed immediately).
        inter = base_g.weight.shape[0]
        w_gu = torch.cat((base_g.weight.data, base_u.weight.data), dim=0)
        base_g.weight.data = w_gu[:inter]
        base_u.weight.data = w_gu[inter:]

        # Zero-copy pack frozen Attention q+k+v+gate weights into one contiguous buffer.
        dq, dk, dv, dg = (
            base_q.weight.shape[0],
            base_k.weight.shape[0],
            base_v.weight.shape[0],
            sa.gate_proj.weight.shape[0],
        )
        w_qkvg = torch.cat(
            (base_q.weight.data, base_k.weight.data, base_v.weight.data, sa.gate_proj.weight.data), dim=0
        )
        base_q.weight.data = w_qkvg[:dq]
        base_k.weight.data = w_qkvg[dq : dq + dk]
        base_v.weight.data = w_qkvg[dq + dk : dq + dk + dv]
        sa.gate_proj.weight.data = w_qkvg[dq + dk + dv :]

        scale_key = (base_q.weight.device, base_q.weight.dtype, sa.head_dim, float(sa.qk_scale_factor))
        qk_scale_w = qk_scale_cache.get(scale_key)
        if qk_scale_w is None:
            qk_scale_w = torch.full(
                (sa.head_dim,), float(sa.qk_scale_factor), device=base_q.weight.device, dtype=base_q.weight.dtype
            )
            qk_scale_cache[scale_key] = qk_scale_w

        module._halo_mlp_pack = (w_gu, base_d.weight, a_g, b_g, a_u, b_u, a_d, b_d, sc_g, dp_g)
        module._halo_attn_pack = (
            w_qkvg,
            (dq, dk, dv, dg),
            a_q,
            b_q,
            a_k,
            b_k,
            a_v,
            b_v,
            base_o.weight,
            a_o,
            b_o,
            sc_q,
            dp_q,
            qk_scale_w,
        )
        was_gc = bool(gradient_checkpointing or getattr(module, "gradient_checkpointing", False))
        module._halo_sublayer_ckpt = True
        module._halo_ckpt_attn = was_gc
        module._halo_ckpt_mlp = was_gc
        module._halo_offload_gu = False
        module._halo_gu_offload_mgr = None
        # Sub-layer checkpointing manages checkpointing directly inside _fused_layer_forward.
        module.gradient_checkpointing = False
        module.forward = functools.partial(_fused_layer_forward, module)

        warmed_glu.add((base_g.weight.device, base_g.weight.dtype, inter))
        warmed_gate.add((base_o.weight.device, base_o.weight.dtype))
        warmed_rope.add((base_q.weight.device, base_q.weight.dtype, dq // sa.head_dim, dk // sa.head_dim, sa.head_dim))
        installed += 1

    for device, dtype, width in sorted(warmed_glu, key=str):
        warm_silu_bwd_and_recompute(device, dtype, width)
    for device, dtype in sorted(warmed_gate, key=str):
        warm_sigmoid_gate(device, dtype)
    for device, dtype, n_qh, n_kh, head_dim in sorted(warmed_rope, key=str):
        warm_fused_rope(device, dtype, n_qh, n_kh, head_dim)
    if installed:
        logger.info(f"Installed fused Muse Glimmer LoRA fast path on {installed} decoder layers")
    return installed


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
