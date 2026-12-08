"""Streamlined BF16/FP16 tensor-core LoRA linear forward/backward preserving FP32 master weights and gradients."""

from __future__ import annotations

import functools
import logging

import torch
import torch.nn as nn
import torch.nn.functional as F
from peft.tuners.lora.layer import Linear as LoraLinear

from halo.env import env_flag
from halo.kernels.fp32_matmul import mm_fp32

logger = logging.getLogger(__name__)

_FAST_LORA_ENABLED = env_flag("HALO_FAST_LORA_LINEAR", True)
_TENSOR_CORE_DTYPES = (torch.bfloat16, torch.float16)


class _FastLoraLinearFn(torch.autograd.Function):
    """Computes ``x @ W.T + bias + scaling * ((x @ A.T) @ B.T)`` in ``x``'s half dtype on CUDA tensor cores
    with in-place ``addmm_`` accumulation, while keeping ``A`` and ``B`` master weights and gradients in FP32."""

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        base_weight: torch.Tensor,
        base_bias: torch.Tensor | None,
        lora_a: torch.Tensor,
        lora_b: torch.Tensor,
        scaling: float,
    ) -> torch.Tensor:
        orig_shape = x.shape
        x_2d = x.reshape(-1, orig_shape[-1])
        a_half = lora_a.to(x_2d.dtype)
        b_half = lora_b.to(x_2d.dtype)

        out_2d = F.linear(x_2d, base_weight, base_bias)
        h_2d = torch.mm(x_2d, a_half.t())
        out_2d.addmm_(h_2d, b_half.t(), beta=1.0, alpha=scaling)

        ctx.save_for_backward(x_2d, base_weight, lora_a, lora_b, h_2d)
        ctx.scaling = scaling
        ctx.has_bias = base_bias is not None
        ctx.orig_shape = orig_shape
        return out_2d.view(*orig_shape[:-1], out_2d.shape[-1])

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        x_2d, base_weight, lora_a, lora_b, h_2d = ctx.saved_tensors
        scaling = ctx.scaling
        needs_x, needs_w, needs_bias, needs_a, needs_b, _ = ctx.needs_input_grad

        grad_out_2d = grad_out.reshape(-1, grad_out.shape[-1])
        dtype = grad_out_2d.dtype
        a_half = lora_a.to(dtype)
        b_half = lora_b.to(dtype)

        grad_h = torch.mm(grad_out_2d, b_half) if (needs_x or needs_a) else None

        grad_x = None
        if needs_x:
            grad_x = torch.mm(grad_out_2d, base_weight)
            grad_x.addmm_(grad_h, a_half, beta=1.0, alpha=scaling)
            grad_x = grad_x.view(ctx.orig_shape)

        grad_w = torch.mm(grad_out_2d.t(), x_2d).to(base_weight.dtype) if needs_w else None
        grad_bias = grad_out_2d.sum(dim=0).to(dtype) if (ctx.has_bias and needs_bias) else None
        grad_b = mm_fp32(grad_out_2d.t(), h_2d).mul_(scaling).to(lora_b.dtype) if needs_b else None
        grad_a = mm_fp32(grad_h.t(), x_2d).mul_(scaling).to(lora_a.dtype) if needs_a else None

        return grad_x, grad_w, grad_bias, grad_a, grad_b, None


def _can_use_fast_lora(module: LoraLinear, x: torch.Tensor) -> tuple[nn.Linear, nn.Linear, float] | None:
    """Return ``(lora_a, lora_b, scaling)`` when ``module`` qualifies for the zero-dropout tensor-core fast path."""
    if not x.is_cuda or x.dtype not in _TENSOR_CORE_DTYPES:
        return None
    if module.disable_adapters or module.merged or len(module.active_adapters) != 1:
        return None
    adapter = module.active_adapters[0]
    if adapter not in module.lora_A or adapter in module.lora_variant or module.use_dora.get(adapter, False):
        return None
    base = module.get_base_layer()
    if type(base) is not nn.Linear or base.weight.dtype != x.dtype or type(base.weight.data) is not torch.Tensor:
        return None
    dropout = module.lora_dropout[adapter]
    if isinstance(dropout, nn.Dropout) and dropout.p > 0.0 and module.training:
        return None
    lora_a = module.lora_A[adapter]
    lora_b = module.lora_B[adapter]
    if (
        type(lora_a) is not nn.Linear
        or type(lora_b) is not nn.Linear
        or lora_a.bias is not None
        or lora_b.bias is not None
        or type(lora_a.weight.data) is not torch.Tensor
        or type(lora_b.weight.data) is not torch.Tensor
    ):
        return None
    return lora_a, lora_b, float(module.scaling[adapter])


def _fast_lora_linear_forward(self: LoraLinear, x: torch.Tensor, *args, **kwargs) -> torch.Tensor:
    if not args and not kwargs:
        fast = _can_use_fast_lora(self, x)
        if fast is not None:
            lora_a, lora_b, scaling = fast
            base = self.get_base_layer()
            return _FastLoraLinearFn.apply(x, base.weight, base.bias, lora_a.weight, lora_b.weight, scaling)
    return LoraLinear.forward(self, x, *args, **kwargs)


def install_fast_lora_forwards(model: nn.Module) -> int:
    """Bind the tensor-core LoRA linear forward on plain PEFT ``LoraLinear`` modules; returns patched count."""
    if not _FAST_LORA_ENABLED:
        return 0
    patched = 0
    for module in model.modules():
        if type(module) is LoraLinear and "forward" not in module.__dict__:
            module.forward = functools.partial(_fast_lora_linear_forward, module)
            patched += 1
    if patched:
        logger.info(f"Installed fast tensor-core LoRA linear forward on {patched} modules")
    return patched
