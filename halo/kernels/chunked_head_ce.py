"""Chunked frozen-head cross-entropy over Liger's in-place Triton CE kernel: uses 2,048-row chunks rather than
Liger FLCE's ``BT / (V/H)`` heuristic, which slices large-vocabulary heads (202k tokens) into tiny chunks and re-reads
the head matrix dozens of times per step."""

from __future__ import annotations

import torch
import torch.nn.functional as F
import triton
from liger_kernel.ops.cross_entropy import liger_cross_entropy_kernel

from halo.kernels.logprobs import LABEL_IGNORE_INDEX

_DEFAULT_CHUNK_ROWS = 2048
_MAX_FUSED_SIZE = 65536 // 2


def _ce_launch_config(vocab_size: int) -> tuple[int, int]:
    block_size = min(_MAX_FUSED_SIZE, triton.next_power_of_2(vocab_size))
    num_warps = 32 if block_size >= 32768 else (16 if block_size >= 8192 else 8)
    return block_size, num_warps


class _ChunkedFrozenHeadCE(torch.autograd.Function):
    """Exact fp32 sum cross-entropy and argmax predictions for a frozen, bias-free ``lm_head`` in half precision."""

    @staticmethod
    def forward(
        ctx,
        hidden: torch.Tensor,
        weight: torch.Tensor,
        targets: torch.Tensor,
        logit_scale: float,
        softcap: float,
        chunk_rows: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        n_rows = hidden.shape[0]
        vocab = weight.shape[0]
        device = hidden.device
        h_scaled = hidden * logit_scale if logit_scale != 1.0 else hidden
        grad_h = torch.empty_like(hidden)
        predicted = torch.empty(n_rows, dtype=torch.long, device=device)
        total_loss = torch.zeros((), dtype=torch.float32, device=device)
        block_size, num_warps = _ce_launch_config(vocab)

        for start in range(0, n_rows, chunk_rows):
            end = min(start + chunk_rows, n_rows)
            m = end - start
            logits_c = F.linear(h_scaled[start:end], weight)
            loss_c = torch.empty(m, dtype=torch.float32, device=device)
            pred_c = predicted[start:end]
            liger_cross_entropy_kernel[(m,)](
                X_ptr=logits_c,
                X_stride=logits_c.stride(-2),
                Y_ptr=targets[start:end].contiguous(),
                Y_stride=1,
                weight_ptr=logits_c,
                loss_ptr=loss_c,
                z_loss_ptr=loss_c,
                loss_stride=1,
                token_accuracy_ptr=loss_c,
                token_accuracy_stride=1,
                predicted_tokens_ptr=pred_c,
                predicted_tokens_stride=1,
                n_cols=vocab,
                n_non_ignore=1,
                sum_non_ignore_weight=1.0,
                weight_sum=0.0,
                ignore_index=LABEL_IGNORE_INDEX,
                lse_square_scale=0.0,
                label_smoothing=0.0,
                reduction="sum",
                softcap=softcap,
                RETURN_Z_LOSS=False,
                RETURN_TOKEN_ACCURACY=False,
                RETURN_PREDICTED_TOKENS=True,
                BLOCK_SIZE=block_size,
                HAS_WEIGHT=False,
                HAS_SOFTCAPPING=softcap > 0.0,
                HAS_GRADIENTS=True,
                num_warps=num_warps,
            )
            total_loss.add_(loss_c.sum())
            torch.mm(logits_c, weight, out=grad_h[start:end])

        if logit_scale != 1.0:
            grad_h.mul_(logit_scale)
        ctx.save_for_backward(grad_h)
        return total_loss, predicted

    @staticmethod
    def backward(ctx, grad_loss: torch.Tensor, _grad_pred: torch.Tensor):
        (grad_h,) = ctx.saved_tensors
        return grad_h * grad_loss.to(grad_h.dtype), None, None, None, None, None


def chunked_frozen_head_ce(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    targets: torch.Tensor,
    *,
    logit_scale: float = 1.0,
    softcap: float = 0.0,
    chunk_rows: int = _DEFAULT_CHUNK_ROWS,
) -> tuple[torch.Tensor, torch.Tensor]:
    """``(ce_sum, predicted)`` over ``hidden`` ``[N, H]`` against a frozen bias-free ``weight`` ``[V, H]``."""
    return _ChunkedFrozenHeadCE.apply(hidden, weight, targets, logit_scale, softcap, chunk_rows)


def warm_chunked_head_ce(
    device: torch.device, dtype: torch.dtype, vocab_size: int, hidden_size: int, *, softcap: float = 0.0
) -> None:
    """Compile the in-place CE kernel for ``(device, dtype, vocab_size, softcap)``. Rank-local."""
    hidden = torch.zeros(16, hidden_size, dtype=dtype, device=device, requires_grad=True)
    weight = torch.zeros(vocab_size, hidden_size, dtype=dtype, device=device)
    targets = torch.zeros(16, dtype=torch.long, device=device)
    ce_sum, _ = chunked_frozen_head_ce(hidden, weight, targets, softcap=softcap, chunk_rows=16)
    torch.autograd.grad(ce_sum, hidden)
