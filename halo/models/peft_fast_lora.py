"""A plain LoRA linear's forward and backward on the tensor cores: PEFT casts each activation to the fp32 adapters'
dtype and runs both adapter GEMMs in fp32, which the pinned ``highest`` matmul precision keeps on the CUDA cores. Here
each fp32 adapter operand splits into two half-precision terms, so the adapter side keeps fp32 accuracy at tensor-core
speed; the adapters stay fp32 masters with fp32 gradients."""

from __future__ import annotations

import functools
import logging

import torch
import torch.nn as nn
import torch.nn.functional as F
from peft.tuners.lora.layer import Linear as LoraLinear

from halo.env import env_flag
from halo.kernels.fp32_matmul import mm_fp32
from halo.kernels.launch_bound import is_launch_bound

logger = logging.getLogger(__name__)

_TENSOR_CORE_DTYPES = (torch.bfloat16, torch.float16)


def _split(t: torch.Tensor, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
    """``t`` as two ``dtype`` terms whose sum carries about twice ``dtype``'s mantissa, so two tensor-core GEMMs with
    an fp32 result reproduce an fp32 GEMM of ``t`` to about 2^-16."""
    high = t.to(dtype)
    return high, (t - high.float()).to(dtype)


def _mm_split(a: torch.Tensor, b_parts: tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
    """``a @ (b_high + b_low)`` as fp32 on the tensor cores, ``a`` in ``b``'s half dtype."""
    product = mm_fp32(a, b_parts[0])
    return mm_fp32(a, b_parts[1], out=product)


class _FastLoraLinearFn(torch.autograd.Function):
    """``x @ W.T + bias + scaling * (x @ A.T) @ B.T`` with every GEMM on the tensor cores. The adapter side (``h = x @
    A.T`` and the A and B gradients) splits each fp32 operand into two half terms, so it tracks PEFT's fp32 adapter
    GEMMs; the output and the input gradient round to ``x``'s dtype once, as PEFT's do."""

    @staticmethod
    def forward(ctx, x, base_weight, base_bias, lora_a, lora_b, scaling: float):
        x_2d = x.reshape(-1, x.shape[-1])
        dtype = x_2d.dtype
        h = _mm_split(x_2d, tuple(part.t() for part in _split(lora_a, dtype)))
        out = F.linear(x_2d, base_weight, base_bias)
        out.addmm_(h.to(dtype), lora_b.to(dtype).t(), alpha=scaling)
        ctx.save_for_backward(x_2d, base_weight, lora_a, lora_b, h)
        ctx.scaling, ctx.has_bias, ctx.x_shape = scaling, base_bias is not None, x.shape
        return out.view(*x.shape[:-1], out.shape[-1])

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        x_2d, base_weight, lora_a, lora_b, h = ctx.saved_tensors
        needs_x, needs_w, needs_bias, needs_a, needs_b, _ = ctx.needs_input_grad
        grad_out = grad_out.reshape(-1, grad_out.shape[-1])
        dtype = grad_out.dtype
        grad_x = grad_w = grad_bias = grad_a = grad_b = None
        if needs_x or needs_a:
            grad_h = _mm_split(grad_out, _split(lora_b, dtype)).mul_(ctx.scaling)
        if needs_x:
            grad_x = torch.mm(grad_out, base_weight).addmm_(grad_h.to(dtype), lora_a.to(dtype)).view(ctx.x_shape)
        if needs_w:
            grad_w = torch.mm(grad_out.t(), x_2d).to(base_weight.dtype)
        if needs_bias and ctx.has_bias:
            grad_bias = grad_out.sum(dim=0)
        if needs_a:
            grad_h_high, grad_h_low = _split(grad_h, dtype)
            grad_a = mm_fp32(grad_h_low.t(), x_2d, out=mm_fp32(grad_h_high.t(), x_2d)).to(lora_a.dtype)
        if needs_b:
            grad_b = _mm_split(grad_out.t(), _split(h, dtype)).mul_(ctx.scaling).to(lora_b.dtype)
        return grad_x, grad_w, grad_bias, grad_a, grad_b, None


def _runs_plain_forward(module: nn.Module) -> bool:
    """A plain ``nn.Linear`` holding a whole local weight, with no hook and no instance forward the fused path would
    skip (ZeRO-3 leaves an empty placeholder in ``.weight``)."""
    return (
        type(module) is nn.Linear
        and type(module.weight.data) is torch.Tensor
        and module.weight.numel() > 0
        and "forward" not in vars(module)
        and not (module._forward_hooks or module._forward_pre_hooks)
    )


def _find_fast_lora_operands(module: LoraLinear, x: torch.Tensor) -> tuple[nn.Linear, nn.Linear, float] | None:
    """``(lora_A, lora_B, scaling)`` where ``module`` computes exactly ``base(x) + scaling * B(A(x))``: one active
    plain adapter, no dropout in training, no DoRA or variant, nothing merged, enough rows to outrun PEFT's launches;
    else ``None``."""
    if not x.is_cuda or x.dtype not in _TENSOR_CORE_DTYPES or is_launch_bound(x.numel() // x.shape[-1]):
        return None
    if module.disable_adapters or module.merged or len(module.active_adapters) != 1:
        return None
    adapter = module.active_adapters[0]
    if adapter not in module.lora_A or adapter in module.lora_variant or module.use_dora.get(adapter, False):
        return None
    if module._forward_hooks or module._forward_pre_hooks:
        return None
    base = module.get_base_layer()
    if not _runs_plain_forward(base) or base.weight.dtype != x.dtype:
        return None
    dropout = module.lora_dropout[adapter]
    if isinstance(dropout, nn.Dropout) and dropout.p > 0.0 and module.training:
        return None
    lora_a, lora_b = module.lora_A[adapter], module.lora_B[adapter]
    if (
        not (_runs_plain_forward(lora_a) and _runs_plain_forward(lora_b))
        or lora_a.bias is not None
        or lora_b.bias is not None
    ):
        return None
    return lora_a, lora_b, float(module.scaling[adapter])


def _fast_lora_linear_forward(self: LoraLinear, x: torch.Tensor, *args, **kwargs) -> torch.Tensor:
    operands = None if args or kwargs else _find_fast_lora_operands(self, x)
    if operands is None:
        return LoraLinear.forward(self, x, *args, **kwargs)
    lora_a, lora_b, scaling = operands
    base = self.get_base_layer()
    return _FastLoraLinearFn.apply(x, base.weight, base.bias, lora_a.weight, lora_b.weight, scaling)


def uses_fast_lora_linear() -> bool:
    return env_flag("HALO_FAST_LORA_LINEAR", True)


def install_fast_lora_forwards(model: nn.Module) -> int:
    """Bind the tensor-core LoRA linear forward on plain PEFT ``LoraLinear`` modules; returns patched count."""
    if not uses_fast_lora_linear():
        return 0
    patched = 0
    for module in model.modules():
        if type(module) is LoraLinear and "forward" not in module.__dict__:
            module.forward = functools.partial(_fast_lora_linear_forward, module)
            patched += 1
    if patched:
        logger.info(f"Installed fast tensor-core LoRA linear forward on {patched} modules")
    return patched
