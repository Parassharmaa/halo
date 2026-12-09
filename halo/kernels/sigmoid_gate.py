"""A sigmoid output gate, ``x * sigmoid(gate)``, as one Triton kernel per direction: fp32 inside, the inputs' dtype
out, and ``sigmoid(gate)`` never written to memory. The element count is a runtime argument, so one compile per dtype
serves every shape."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

_BLOCK = 1024


@triton.jit(do_not_specialize=["n_elements"])
def _gate_fwd_kernel(x_ptr, gate_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
    offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask).to(tl.float32)
    gate = tl.load(gate_ptr + offs, mask=mask).to(tl.float32)
    tl.store(out_ptr + offs, x * tl.sigmoid(gate), mask=mask)


@triton.jit(do_not_specialize=["n_elements"])
def _gate_bwd_kernel(x_ptr, gate_ptr, dout_ptr, dx_ptr, dgate_ptr, n_elements, BLOCK: tl.constexpr):
    offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask).to(tl.float32)
    gate = tl.load(gate_ptr + offs, mask=mask).to(tl.float32)
    dout = tl.load(dout_ptr + offs, mask=mask).to(tl.float32)
    s = tl.sigmoid(gate)
    dx = dout * s
    tl.store(dx_ptr + offs, dx, mask=mask)
    tl.store(dgate_ptr + offs, dx * x * (1.0 - s), mask=mask)


@triton.jit(do_not_specialize=["n_elements"])
def _gate_bwd_and_out_inplace_kernel(x_ptr, gate_ptr, dout_ptr, dx_ptr, dgate_ptr, n_elements, BLOCK: tl.constexpr):
    """Single-pass sigmoid-gate backward + forward recompute: writes ``dx`` and ``dgate`` and overwrites ``dout``
    in place with ``x * sigmoid(gate)``."""
    offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask).to(tl.float32)
    gate = tl.load(gate_ptr + offs, mask=mask).to(tl.float32)
    dout = tl.load(dout_ptr + offs, mask=mask).to(tl.float32)
    s = tl.sigmoid(gate)
    dx = dout * s
    tl.store(dout_ptr + offs, x * s, mask=mask)
    tl.store(dx_ptr + offs, dx, mask=mask)
    tl.store(dgate_ptr + offs, dx * x * (1.0 - s), mask=mask)


def sigmoid_gate_forward_raw(x: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
    """Contiguous ``x * sigmoid(gate)`` without autograd tracking."""
    out = torch.empty_like(x)
    n = x.numel()
    _gate_fwd_kernel[(triton.cdiv(n, _BLOCK),)](x, gate, out, n, BLOCK=_BLOCK)
    return out


def sigmoid_gate_bwd_and_recompute_inplace(
    x: torch.Tensor, gate: torch.Tensor, dout: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Computes ``(dx, dgate)`` and overwrites contiguous ``dout`` in place with ``x * sigmoid(gate)``."""
    dx, dgate = torch.empty_like(x), torch.empty_like(gate)
    n = x.numel()
    _gate_bwd_and_out_inplace_kernel[(triton.cdiv(n, _BLOCK),)](x, gate, dout, dx, dgate, n, BLOCK=_BLOCK)
    return dx, dgate


class _SigmoidGate(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
        x, gate = x.contiguous(), gate.contiguous()
        out = torch.empty_like(x)
        n = x.numel()
        _gate_fwd_kernel[(triton.cdiv(n, _BLOCK),)](x, gate, out, n, BLOCK=_BLOCK)
        ctx.save_for_backward(x, gate)
        return out

    @staticmethod
    def backward(ctx, dout: torch.Tensor):
        x, gate = ctx.saved_tensors
        dx, dgate = torch.empty_like(x), torch.empty_like(gate)
        n = x.numel()
        _gate_bwd_kernel[(triton.cdiv(n, _BLOCK),)](x, gate, dout.contiguous(), dx, dgate, n, BLOCK=_BLOCK)
        return dx, dgate


def sigmoid_gate(x: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
    """``x * sigmoid(gate)``; the kernel on CUDA operands of one shape and dtype, eager otherwise."""
    if x.is_cuda and x.shape == gate.shape and x.dtype == gate.dtype and x.numel() > 0:
        return _SigmoidGate.apply(x, gate)
    return x * torch.sigmoid(gate)


def warm_sigmoid_gate(device: torch.device, dtype: torch.dtype) -> None:
    """Compile all sigmoid-gate kernels for ``dtype`` on ``device``. Rank-local."""
    x = torch.zeros(1, 16, dtype=dtype, device=device, requires_grad=True)
    gate = torch.zeros_like(x, requires_grad=True)
    out = sigmoid_gate(x, gate)
    torch.autograd.grad(out, (x, gate), torch.ones_like(out))
    dout = torch.zeros(1, 16, dtype=dtype, device=device)
    sigmoid_gate_bwd_and_recompute_inplace(x.detach(), gate.detach(), dout)
