#!/usr/bin/env python
"""Muse Glimmer's fused decoder forwards and the tensor-core LoRA linear compute the stock model's loss and gradients.

``apply_muse_glimmer_patches`` swaps the centered and weightless norms, the rotary, the SwiGLU and the attention's
query scale and output gate; ``install_fast_lora_forwards`` runs each adapter's two GEMMs in the activation dtype.
Both are checked on a tiny model of the release's layout against the stock model built from the same weights: in
fp32 the swap must match to round-off, and in bf16 its error against the fp32 stock model must stay within a small
multiple of the stock bf16 model's own error, since two correct bf16 implementations already differ. A norm with the
wrong offset, a gate on the wrong operand or a LoRA gradient scaled twice moves the loss or a gradient far past the
bounds below. The stock references run before the patch, which rebinds the classes for the rest of the process.

    torchrun --nproc_per_node=1 tests/gpu/kernels/test_muse_glimmer_kernels.py
"""

from __future__ import annotations

import functools
import statistics
from types import SimpleNamespace

import torch
from peft import LoraConfig, get_peft_model
from transformers.models.muse_glimmer import modeling_muse_glimmer

from halo.kernels.chunked_head_ce import chunked_frozen_head_ce
from halo.kernels.fused_rope import fused_apply_rotary_pos_emb
from halo.kernels.launch_bound import FUSED_MIN_ROWS
from halo.kernels.logprobs import LABEL_IGNORE_INDEX
from halo.model_loading.finalization import finalize_loaded_model
from halo.model_loading.liger.cross_entropy import fused_head_loss
from halo.models.families.muse_glimmer import apply_muse_glimmer_patches, install_muse_glimmer_lora_fast_path
from halo.models.gu_offload import GuOffloadManager
from halo.models.head_transform import resolve_head_transform
from halo.models.introspection.module_tree import hidden_state_backbone
from halo.models.peft_fast_lora import install_fast_lora_forwards
from halo.trainers.hidden_state_forward import HiddenStateForwardMixin
from halo.trainers.sft import DistributedSFTTrainer
from tests.common.harness import gpu_test_main, record_check
from tests.common.numerics import cos_sim, fro_rel_err
from tests.common.tiny_models import TINY_DENSE_FAMILIES, tiny_family_model

SEED = 0
# Rows past FUSED_MIN_ROWS, so every fused path runs.
BATCH, SEQ = 4, 512
LORA_TARGETS = (
    r".*language_model\.layers\.\d+\.(self_attn\.(q_proj|k_proj|v_proj|o_proj)|mlp\.(gate_proj|up_proj|down_proj))"
)

FP32_LOSS_RTOL = 1e-4
FP32_GRAD_COS_MIN = 0.9999
FP32_GRAD_NORM_RTOL = 2e-2
# The swap's bf16 error against the fp32 stock model, relative to the stock bf16 model's own error.
BF16_LOSS_ERROR_RATIO_MAX = 3.0
BF16_MEDIAN_GRAD_ERROR_RATIO_MAX = 2.0
BF16_ERROR_FLOOR = 5e-3
# One LoRA linear in bf16 against its fp64 value. The output and the input gradient round to bf16 once, as PEFT's do
# (unit round-off 2^-8). The A and B gradients, which PEFT computes in fp32 (~2e-7 here), go through two-term bf16
# splits, good to about 2^-16; plain bf16 adapter GEMMs leave them near 2.4e-3. A dropped or doubled scaling, or a
# transposed adapter, is off by order 1.
LAYER_TOKENS, LAYER_IN, LAYER_OUT, LAYER_RANK = FUSED_MIN_ROWS, 256, 384, 16
FAST_LORA_LAYER_REL_MAX = 1.5e-2
FAST_LORA_ADAPTER_GRAD_REL_MAX = 1e-4


def _loss_and_grads(model, input_ids) -> tuple[float, dict[str, torch.Tensor]]:
    model.zero_grad(set_to_none=True)
    out = model(input_ids=input_ids, labels=input_ids)
    out.loss.backward()
    grads = {n: p.grad.detach().float().cpu() for n, p in model.named_parameters() if p.grad is not None}
    return out.loss.item(), grads


class _FusedHeadLossCaller(HiddenStateForwardMixin):
    """The trainer's fused head loss on a bare model: the attributes ``_compute_fused_head_loss`` reads."""

    model_accepts_loss_kwargs = True
    accelerator = SimpleNamespace(unwrap_model=lambda model: model)
    _compute_fused_head_loss = DistributedSFTTrainer._compute_fused_head_loss

    def __init__(self, model):
        self._fused_head_loss = (
            hidden_state_backbone(model),
            functools.partial(fused_head_loss(model), frozen_head=False),
        )


def _fused_head_loss_and_grads(model, input_ids, labels) -> tuple[float, dict[str, torch.Tensor]]:
    model.zero_grad(set_to_none=True)
    items = (labels[:, 1:] != LABEL_IGNORE_INDEX).sum()
    loss, _ = _FusedHeadLossCaller(model)._compute_fused_head_loss(model, {"input_ids": input_ids}, labels, items)
    loss.backward()
    grads = {n: p.grad.detach().float().cpu() for n, p in model.named_parameters() if p.grad is not None}
    return loss.item(), grads


def _model(state: dict, dtype: torch.dtype):
    torch.manual_seed(SEED)
    model = tiny_family_model(TINY_DENSE_FAMILIES["muse_glimmer"])
    model.config._attn_implementation = model.config.get_text_config()._attn_implementation = "sdpa"
    model.load_state_dict(state)
    finalize_loaded_model(model)
    return model.cuda().to(dtype).train()


def _lora_model(state: dict, dtype: torch.dtype):
    """The model at ``dtype`` with fp32 adapters (PEFT's default cast), A and B both random so every gradient flows."""
    torch.manual_seed(SEED + 1)
    peft = get_peft_model(
        _model(state, dtype),
        LoraConfig(r=8, lora_alpha=16, target_modules=LORA_TARGETS, lora_dropout=0.0, init_lora_weights=False),
    )
    for name, param in peft.named_parameters():
        if "lora_" in name:
            param.data = param.data.float()
    return peft


def _compare(label: str, ref: tuple, stock16: tuple, got32: tuple | None, got16: tuple) -> dict:
    ref_loss, ref_grads = ref
    result = {"label": label, "ref_loss": ref_loss, "stock16_loss": stock16[0], "loss16": got16[0], "grads": {}}
    if got32 is not None:
        result["loss32"] = got32[0]
    for name, want in ref_grads.items():
        entry = {
            "rel16": fro_rel_err(got16[1][name], want),
            "stock_rel16": fro_rel_err(stock16[1][name], want),
        }
        if got32 is not None:
            got = got32[1][name]
            entry["cos32"] = cos_sim(got, want, label=f"{label} fp32 grad {name}")
            entry["norm_rel32"] = (
                abs(got.double().norm().item() - want.double().norm().item()) / want.double().norm().item()
            )
        result["grads"][name] = entry
    result["missing"] = sorted(set(ref_grads) ^ set(got16[1]))
    return result


def check_matches_the_stock_model(result: dict) -> None:
    label = result["label"]
    assert result["grads"], f"{label}: no gradient compared, the check would prove nothing"
    assert not result["missing"], f"{label}: gradient sets differ {result['missing']}"
    if "loss32" in result:
        loss_rel = abs(result["loss32"] - result["ref_loss"]) / abs(result["ref_loss"])
        assert loss_rel < FP32_LOSS_RTOL, f"{label}: fp32 loss {result['loss32']} vs stock {result['ref_loss']}"
        for name, entry in result["grads"].items():
            assert entry["cos32"] > FP32_GRAD_COS_MIN, f"{label}: fp32 grad {name} cos {entry['cos32']:.6f}"
            assert entry["norm_rel32"] < FP32_GRAD_NORM_RTOL, (
                f"{label}: fp32 grad {name} norm off {entry['norm_rel32']:.2e}"
            )
    swap_err = abs(result["loss16"] - result["ref_loss"])
    stock_err = abs(result["stock16_loss"] - result["ref_loss"])
    assert swap_err <= BF16_LOSS_ERROR_RATIO_MAX * stock_err + 1e-3 * abs(result["ref_loss"]), (
        f"{label}: bf16 loss error {swap_err:.2e} vs stock bf16 {stock_err:.2e}"
    )
    swap_median = statistics.median(e["rel16"] for e in result["grads"].values())
    stock_median = statistics.median(e["stock_rel16"] for e in result["grads"].values())
    assert swap_median <= BF16_MEDIAN_GRAD_ERROR_RATIO_MAX * stock_median + BF16_ERROR_FLOOR, (
        f"{label}: bf16 median gradient error {swap_median:.3e} vs stock bf16 {stock_median:.3e}"
    )


def _lora_layer_errors() -> dict[str, dict[str, float]]:
    """Relative error of the output and of the input, A and B gradients of one bf16 LoRA linear with fp32 adapters,
    PEFT's forward and the fast one, each against the fp64 value of the same function."""
    generator = torch.Generator().manual_seed(SEED)
    weight = torch.randn(LAYER_OUT, LAYER_IN, generator=generator) / LAYER_IN**0.5
    lora_a = torch.randn(LAYER_RANK, LAYER_IN, generator=generator) / LAYER_IN**0.5
    lora_b = torch.randn(LAYER_OUT, LAYER_RANK, generator=generator) / LAYER_RANK**0.5
    x = torch.randn(LAYER_TOKENS, LAYER_IN, generator=generator).bfloat16()
    grad_out = torch.randn(LAYER_TOKENS, LAYER_OUT, generator=generator).bfloat16()
    scaling = 2.0

    def reference() -> dict[str, torch.Tensor]:
        xs, a, b = (t.double().requires_grad_(True) for t in (x, lora_a, lora_b))
        out = xs @ weight.bfloat16().double().t() + scaling * (xs @ a.t()) @ b.t()
        out.backward(grad_out.double())
        return {"out": out.detach(), "x": xs.grad, "A": a.grad, "B": b.grad}

    def layer(fast: bool) -> dict[str, torch.Tensor]:
        base = torch.nn.Sequential(torch.nn.Linear(LAYER_IN, LAYER_OUT, bias=False))
        base[0].weight.data = weight.clone()
        model = get_peft_model(
            base, LoraConfig(r=LAYER_RANK, lora_alpha=scaling * LAYER_RANK, target_modules=["0"], lora_dropout=0.0)
        ).cuda()
        model.base_model.model[0].base_layer.weight.data = weight.bfloat16().cuda()
        module = model.base_model.model[0]
        module.lora_A["default"].weight.data = lora_a.cuda()
        module.lora_B["default"].weight.data = lora_b.cuda()
        if fast and install_fast_lora_forwards(model) != 1:
            raise AssertionError("the LoRA linear did not take the fast forward")
        xs = x.cuda().requires_grad_(True)
        out = module(xs)
        out.backward(grad_out.cuda())
        grads = {"A": module.lora_A["default"].weight.grad, "B": module.lora_B["default"].weight.grad}
        return {"out": out.detach(), "x": xs.grad, **grads}

    want = reference()
    return {
        label: {k: fro_rel_err(got[k].double().cpu(), want[k]) for k in want}
        for label, got in (("peft", layer(False)), ("fast", layer(True)))
    }


def check_fast_lora_follows_an_update() -> None:
    """A fused AdamW step updates the adapters in place and must reach the next fast-LoRA forward."""
    torch.manual_seed(SEED)
    base = torch.nn.Sequential(torch.nn.Linear(LAYER_IN, LAYER_OUT, bias=False))
    model = get_peft_model(
        base, LoraConfig(r=LAYER_RANK, lora_alpha=LAYER_RANK, target_modules=["0"], init_lora_weights=False)
    ).cuda()
    module = model.base_model.model[0]
    module.base_layer.weight.data = module.base_layer.weight.data.bfloat16()
    x = torch.randn(LAYER_TOKENS, LAYER_IN, device="cuda").bfloat16()
    stock_before = module(x)
    install_fast_lora_forwards(model)
    fast_before = module(x)
    adapters = [module.lora_A["default"].weight, module.lora_B["default"].weight]
    optimizer = torch.optim.AdamW(adapters, lr=0.5, fused=True)  # the reference row's adamw_torch_fused
    fast_before.float().square().mean().backward()
    optimizer.step()
    with torch.no_grad():
        fast_after = module(x)
    vars(module).pop("forward")
    with torch.no_grad():
        stock_after = module(x)
    for label, got, want in (("before", fast_before, stock_before), ("after", fast_after, stock_after)):
        err = fro_rel_err(got.double().cpu(), want.double().cpu())
        assert err < FAST_LORA_LAYER_REL_MAX, f"fast LoRA output {label} the update off PEFT's by {err:.2e}"


def check_fast_lora_leaves_launch_bound_rows_to_peft() -> None:
    """Under ``FUSED_MIN_ROWS`` tokens the installed forward is PEFT's, bit for bit."""
    torch.manual_seed(SEED)
    base = torch.nn.Sequential(torch.nn.Linear(LAYER_IN, LAYER_OUT, bias=False))
    model = get_peft_model(
        base, LoraConfig(r=LAYER_RANK, lora_alpha=LAYER_RANK, target_modules=["0"], init_lora_weights=False)
    ).cuda()
    module = model.base_model.model[0]
    module.base_layer.weight.data = module.base_layer.weight.data.bfloat16()
    x = torch.randn(FUSED_MIN_ROWS - 1, LAYER_IN, device="cuda").bfloat16()
    with torch.no_grad():
        stock = module(x)
        install_fast_lora_forwards(model)
        installed = module(x)
    assert torch.equal(installed, stock), "a launch-bound micro-batch left PEFT's forward"


def check_fast_lora_layer(errors: dict[str, dict[str, float]]) -> None:
    for name, err in errors["fast"].items():
        bound = FAST_LORA_ADAPTER_GRAD_REL_MAX if name in ("A", "B") else FAST_LORA_LAYER_REL_MAX
        assert err < bound, f"fast LoRA {name} off its fp64 value by {err:.2e} (PEFT {errors['peft'][name]:.2e})"


def check_fused_rope_matches_upstream() -> None:
    """``fused_apply_rotary_pos_emb`` matches upstream's half-split RoPE in forward and backward."""
    torch.manual_seed(SEED)
    for dtype, tol in ((torch.float32, 1e-5), (torch.bfloat16, 1.5e-2)):
        q0 = torch.randn(2, 8, 64, 64, device="cuda", dtype=dtype, requires_grad=True)
        k0 = torch.randn(2, 2, 64, 64, device="cuda", dtype=dtype, requires_grad=True)
        cos = torch.randn(2, 64, 64, device="cuda", dtype=dtype)
        sin = torch.randn(2, 64, 64, device="cuda", dtype=dtype)
        q1, k1 = q0.detach().clone().requires_grad_(True), k0.detach().clone().requires_grad_(True)
        dq_out, dk_out = torch.randn_like(q0), torch.randn_like(k0)

        qo0, ko0 = modeling_muse_glimmer.apply_rotary_pos_emb(q0, k0, cos, sin)
        (qo0 * dq_out).sum().add((ko0 * dk_out).sum()).backward()
        qo1, ko1 = fused_apply_rotary_pos_emb(q1, k1, cos, sin)
        (qo1 * dq_out).sum().add((ko1 * dk_out).sum()).backward()

        for label, got, want in (
            ("q_out", qo1, qo0),
            ("k_out", ko1, ko0),
            ("dq", q1.grad, q0.grad),
            ("dk", k1.grad, k0.grad),
        ):
            err = fro_rel_err(got.float().cpu(), want.float().cpu())
            assert err < tol, f"fused RoPE ({dtype}) {label} off upstream by {err:.2e}"


def check_chunked_frozen_head_ce_matches_flce(state: dict, input_ids: torch.Tensor) -> None:
    """``chunked_frozen_head_ce`` matches Liger FLCE on loss, predicted tokens and hidden gradient."""
    model = _model(state, torch.bfloat16)
    head = model.get_output_embeddings()
    transform = resolve_head_transform(model)
    fused = fused_head_loss(model)
    n_rows = 256
    h0 = torch.randn(n_rows, head.in_features, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    h1 = h0.detach().clone().requires_grad_(True)
    targets = input_ids.reshape(-1)[:n_rows].contiguous()
    l0, p0 = fused(h0, targets, frozen_head=True)
    l0.backward()
    l1, p1 = chunked_frozen_head_ce(
        transform.scale_hidden(h1),
        head.weight.detach(),
        targets,
        logit_scale=float(transform.logit_scale or 1.0),
        softcap=float(transform.softcap or 0.0),
        chunk_rows=64,
    )
    l1.backward()
    loss_rel = abs(l1.item() - l0.item()) / max(abs(l0.item()), 1e-6)
    grad_rel = fro_rel_err(h1.grad.float().cpu(), h0.grad.float().cpu())
    assert loss_rel < 1e-4, f"chunked head CE loss off FLCE by {loss_rel:.2e}"
    assert grad_rel < 5e-3, f"chunked head CE hidden grad off FLCE by {grad_rel:.2e}"
    assert torch.equal(p0, p1), "chunked head CE predicted tokens differ from FLCE"


def check_fused_glimmer_lora_matches_peft(state: dict, input_ids: torch.Tensor) -> None:
    """Fused PreNorm+MLP, QKVG, Gate+OProj, RNG-replayed dropout and async ``gu`` offload match stock PEFT."""
    # 1. Zero-dropout numerical check against stock PEFT (bf16 adapters, matching Halo's AdamWBF16 layout).
    stock = _lora_model(state, torch.bfloat16)
    for name, param in stock.named_parameters():
        if "lora_" in name:
            param.data = param.data.bfloat16()
    ref_loss, ref_grads = _loss_and_grads(stock, input_ids)
    del stock

    fused = _lora_model(state, torch.bfloat16)
    for name, param in fused.named_parameters():
        if "lora_" in name:
            param.data = param.data.bfloat16()
    n_installed = install_muse_glimmer_lora_fast_path(fused, gradient_checkpointing=False)
    assert n_installed > 0, "install_muse_glimmer_lora_fast_path installed 0 layers"
    # Exercise async gu offload on half the layers!
    layers = fused.base_model.model.model.language_model.layers
    mgr = GuOffloadManager(torch.device("cuda", 0))
    offloaded = []
    for idx, layer in enumerate(layers):
        layer._halo_gu_offload_mgr = mgr
        if idx % 2 == 0:
            layer._halo_offload_gu = True
            offloaded.append(layer.self_attn.layer_idx)
    mgr.reset_step(offloaded)
    got_loss, got_grads = _loss_and_grads(fused, input_ids)
    loss_rel = abs(got_loss - ref_loss) / abs(ref_loss)
    assert loss_rel < 5e-3, f"fused Glimmer LoRA loss {got_loss} vs stock {ref_loss} (rel {loss_rel:.2e})"
    assert set(got_grads) == set(ref_grads), "fused Glimmer LoRA gradient key set differs from stock"
    med_err = statistics.median(fro_rel_err(got_grads[k], ref_grads[k]) for k in ref_grads)
    assert med_err < 3e-2, f"fused Glimmer LoRA median grad error {med_err:.3e}"
    del fused

    # 2. Finite loss & matching grad keys under lora_dropout=0.05 (RNG-replayed backward).
    torch.manual_seed(SEED + 2)
    drop_peft = get_peft_model(
        _model(state, torch.bfloat16),
        LoraConfig(r=8, lora_alpha=16, target_modules=LORA_TARGETS, lora_dropout=0.05, init_lora_weights=False),
    )
    for name, param in drop_peft.named_parameters():
        if "lora_" in name:
            param.data = param.data.bfloat16()
    assert install_muse_glimmer_lora_fast_path(drop_peft, gradient_checkpointing=True) > 0
    drop_loss, drop_grads = _loss_and_grads(drop_peft, input_ids)
    assert torch.isfinite(torch.tensor(drop_loss)) and abs(drop_loss - ref_loss) / abs(ref_loss) < 5e-2
    assert set(drop_grads) == set(ref_grads) and all(torch.isfinite(g).all() for g in drop_grads.values())


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


@gpu_test_main(exact_world_size=1, prefix="muse_glimmer_kernels")
def run(ctx) -> dict:
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.manual_seed(SEED)
    base = tiny_family_model(TINY_DENSE_FAMILIES["muse_glimmer"]).float()
    state = {k: v.clone() for k, v in base.state_dict().items()}
    vocab = base.config.get_text_config().vocab_size
    input_ids = torch.randint(0, vocab, (BATCH, SEQ), generator=torch.Generator().manual_seed(SEED)).cuda()

    stock = {dtype: _loss_and_grads(_model(state, dtype), input_ids) for dtype in (torch.float32, torch.bfloat16)}
    lora_ref = _loss_and_grads(_lora_model(state, torch.float32), input_ids)
    lora_stock16 = _loss_and_grads(_lora_model(state, torch.bfloat16), input_ids)

    # The model's own loss over half-masked labels, against the trainer's backbone forward and fused head loss.
    labels = input_ids.clone()
    labels[:, : SEQ // 2] = LABEL_IGNORE_INDEX
    masked = _model(state, torch.float32)
    masked.zero_grad(set_to_none=True)
    out = masked(input_ids=input_ids, labels=labels)
    out.loss.backward()
    model_loss = (
        out.loss.item(),
        {n: p.grad.detach().float().cpu() for n, p in masked.named_parameters() if p.grad is not None},
    )
    head_loss = _fused_head_loss_and_grads(_model(state, torch.float32), input_ids, labels)

    fast = _lora_model(state, torch.bfloat16)
    patched = install_fast_lora_forwards(fast)
    lora_fast16 = _loss_and_grads(fast, input_ids)
    del fast

    apply_muse_glimmer_patches()
    swapped = {dtype: _loss_and_grads(_model(state, dtype), input_ids) for dtype in (torch.float32, torch.bfloat16)}

    checks: dict[str, bool] = {}
    decoder = _compare(
        "decoder swap", stock[torch.float32], stock[torch.bfloat16], swapped[torch.float32], swapped[torch.bfloat16]
    )
    record_check(checks, "decoder_swap_matches_the_stock_model", lambda: check_matches_the_stock_model(decoder))
    lora = _compare("fast LoRA", lora_ref, lora_stock16, None, lora_fast16)
    record_check(checks, "fast_lora_installed", lambda: _require(patched > 0, "no LoRA linear took the fast forward"))
    record_check(checks, "fast_lora_matches_peft", lambda: check_matches_the_stock_model(lora))
    layer_errors = _lora_layer_errors()
    record_check(checks, "fast_lora_layer_matches_its_fp64_value", lambda: check_fast_lora_layer(layer_errors))
    record_check(checks, "fast_lora_follows_an_optimizer_update", check_fast_lora_follows_an_update)
    record_check(
        checks, "fast_lora_leaves_launch_bound_rows_to_peft", check_fast_lora_leaves_launch_bound_rows_to_peft
    )
    head = _compare("fused head loss", model_loss, model_loss, head_loss, head_loss)
    record_check(checks, "fused_head_loss_matches_the_model_loss", lambda: check_matches_the_stock_model(head))
    record_check(checks, "fused_rope_matches_upstream", check_fused_rope_matches_upstream)
    record_check(
        checks, "chunked_frozen_head_ce_matches_flce", lambda: check_chunked_frozen_head_ce_matches_flce(state, input_ids)
    )
    record_check(
        checks, "fused_glimmer_lora_matches_peft", lambda: check_fused_glimmer_lora_matches_peft(state, input_ids)
    )
    return {
        "checks": checks,
        "metrics": {f"lora_{side}_{k}": v for side, e in layer_errors.items() for k, v in e.items()},
    }


if __name__ == "__main__":
    run()
