"""Fused half-split Rotary Position Embedding (RoPE) over ``(q, k)`` in one Triton launch per direction, unspecialized
in batch and sequence length so one compile serves every shape and no intermediate rotated tensor is retained."""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit(do_not_specialize=["batch", "seq_len", "cos_batch"])
def _rope_qk_kernel(
    q_ptr,
    k_ptr,
    cos_ptr,
    sin_ptr,
    q_out_ptr,
    k_out_ptr,
    batch,
    seq_len,
    cos_batch,
    n_qh: tl.constexpr,
    HALF_DIM: tl.constexpr,
    stride_qb,
    stride_qh,
    stride_qs,
    stride_kb,
    stride_kh,
    stride_ks,
    stride_cb,
    stride_cs,
    stride_sb,
    stride_ss,
    stride_qob,
    stride_qoh,
    stride_qos,
    stride_kob,
    stride_koh,
    stride_kos,
    IS_BACKWARD: tl.constexpr,
):
    bs = tl.program_id(0).to(tl.int64)
    h = tl.program_id(1).to(tl.int64)
    b = bs // seq_len
    s = bs - b * seq_len
    cb = tl.where(cos_batch == 1, 0, b)

    offs = tl.arange(0, HALF_DIM)
    cos1 = tl.load(cos_ptr + cb * stride_cb + s * stride_cs + offs).to(tl.float32)
    cos2 = tl.load(cos_ptr + cb * stride_cb + s * stride_cs + HALF_DIM + offs).to(tl.float32)
    sin1 = tl.load(sin_ptr + cb * stride_sb + s * stride_ss + offs).to(tl.float32)
    sin2 = tl.load(sin_ptr + cb * stride_sb + s * stride_ss + HALF_DIM + offs).to(tl.float32)

    if h < n_qh:
        in_base = q_ptr + b * stride_qb + h * stride_qh + s * stride_qs
        out_base = q_out_ptr + b * stride_qob + h * stride_qoh + s * stride_qos
    else:
        kh = h - n_qh
        in_base = k_ptr + b * stride_kb + kh * stride_kh + s * stride_ks
        out_base = k_out_ptr + b * stride_kob + kh * stride_koh + s * stride_kos

    x1 = tl.load(in_base + offs).to(tl.float32)
    x2 = tl.load(in_base + HALF_DIM + offs).to(tl.float32)
    if IS_BACKWARD:
        y1 = x1 * cos1 + x2 * sin2
        y2 = x2 * cos2 - x1 * sin1
    else:
        y1 = x1 * cos1 - x2 * sin1
        y2 = x2 * cos2 + x1 * sin2
    tl.store(out_base + offs, y1)
    tl.store(out_base + HALF_DIM + offs, y2)


def _launch_rope(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    *,
    is_backward: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    if q.stride(-1) != 1:
        q = q.contiguous()
    if k.stride(-1) != 1:
        k = k.contiguous()
    if cos.stride(-1) != 1:
        cos = cos.contiguous()
    if sin.stride(-1) != 1:
        sin = sin.contiguous()
    batch, n_qh, seq_len, head_dim = q.shape
    n_kh = k.shape[1]
    q_out = torch.empty_like(q, memory_format=torch.contiguous_format)
    k_out = torch.empty_like(k, memory_format=torch.contiguous_format)
    grid = (batch * seq_len, n_qh + n_kh)
    _rope_qk_kernel[grid](
        q,
        k,
        cos,
        sin,
        q_out,
        k_out,
        batch,
        seq_len,
        cos.shape[0],
        n_qh,
        head_dim // 2,
        q.stride(0),
        q.stride(1),
        q.stride(2),
        k.stride(0),
        k.stride(1),
        k.stride(2),
        cos.stride(0),
        cos.stride(1),
        sin.stride(0),
        sin.stride(1),
        q_out.stride(0),
        q_out.stride(1),
        q_out.stride(2),
        k_out.stride(0),
        k_out.stride(1),
        k_out.stride(2),
        IS_BACKWARD=is_backward,
        num_warps=1,
    )
    return q_out, k_out


class _FusedRoPEQK(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor):
        ctx.save_for_backward(cos, sin)
        return _launch_rope(q, k, cos, sin, is_backward=False)

    @staticmethod
    def backward(ctx, dq: torch.Tensor, dk: torch.Tensor):
        cos, sin = ctx.saved_tensors
        dq_in, dk_in = _launch_rope(dq, dk, cos, sin, is_backward=True)
        return dq_in, dk_in, None, None


def fused_apply_rotary_pos_emb(
    q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Half-split RoPE for ``q [B, Hq, S, D]`` and ``k [B, Hk, S, D]`` with ``cos, sin [B|1, S, D]`` where ``D`` is a
    power of two >= 16 on CUDA."""
    head_dim = q.shape[-1]
    half = head_dim // 2
    if (
        q.is_cuda
        and q.dim() == 4
        and k.dim() == 4
        and cos.dim() == 3
        and sin.dim() == 3
        and half >= 8
        and (half & (half - 1)) == 0
        and q.shape[0] == k.shape[0]
        and q.shape[2] == k.shape[2] == cos.shape[1] == sin.shape[1]
        and q.shape[3] == k.shape[3] == cos.shape[2] == sin.shape[2]
        and cos.shape[0] in (1, q.shape[0])
        and sin.shape[0] == cos.shape[0]
    ):
        return _FusedRoPEQK.apply(q, k, cos, sin)
    c, s = cos.unsqueeze(1), sin.unsqueeze(1)
    q1, q2 = q[..., :half], q[..., half:]
    k1, k2 = k[..., :half], k[..., half:]
    return (q * c) + (torch.cat((-q2, q1), dim=-1) * s), (k * c) + (torch.cat((-k2, k1), dim=-1) * s)


def warm_fused_rope(device: torch.device, dtype: torch.dtype, n_qh: int, n_kh: int, head_dim: int) -> None:
    """Compile both directions for ``(device, dtype, n_qh, head_dim)``. Rank-local."""
    q = torch.zeros(1, n_qh, 16, head_dim, dtype=dtype, device=device, requires_grad=True)
    k = torch.zeros(1, n_kh, 16, head_dim, dtype=dtype, device=device, requires_grad=True)
    cos = torch.ones(1, 16, head_dim, dtype=dtype, device=device)
    sin = torch.zeros(1, 16, head_dim, dtype=dtype, device=device)
    qo, ko = fused_apply_rotary_pos_emb(q, k, cos, sin)
    torch.autograd.grad((qo.sum() + ko.sum()), (q, k))
