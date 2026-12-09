# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: opt-meta
- Model: meta-models/Muse-Glimmer-30B
- Category (optimization tracks): sft-step-time
- Reference row (optimization tracks): muse-glimmer-30b-sft-lora-1gpu
- Best-use tracks: modal
- Team lead: @Parassharmaa
- Writeup: https://huggingface.co/spaces/blazeofchi/halo-opt-meta-muse-glimmer
- Branch of the public fork that holds the final code: opt-meta-muse-glimmer

## What changed and why

Five changes speed up single-GPU LoRA SFT on Muse Glimmer 30B without adding config keys; each is on by default with a `HALO_*` switch to disable it:

- **Adaptive sub-layer checkpointing & reversible vision offload** (`halo/models/adaptive_checkpointing.py`): solves a per-batch sub-layer knapsack from live GPU and host/cgroup memory (MLP sub-layers first, full-attention layers second, reserving one active recomputed sub-layer) and offloads the unused `3.58 GiB` frozen vision tower on text batches (restoring automatically if images arrive).
- **Async PCIe Gen5 MLP `[gate | up]` offload** (`halo/models/gu_offload.py`): double-buffers forward D2H and 1-layer-ahead backward H2D prefetch across two fixed GPU staging buffers so high-token batches (`16k–32k`) avoid MLP recomputation without allocator fragmentation.
- **Fused Muse Glimmer LoRA decoder blocks & Triton kernels** (`halo/models/families/muse_glimmer.py`, `halo/kernels/fused_glu.py`, `halo/kernels/sigmoid_gate.py`, `halo/kernels/fused_rope.py`): zero-copy packs frozen `[gate; up]` and `[q; k; v; attn_gate]` weights, runs direct Liger `rms_norm_forward/backward`, supports `lora_dropout=0.05` via zero-VRAM CUDA RNG replay, uses single-pass in-place Triton SwiGLU and sigmoid-gate backward+recompute kernels, and fuses half-split RoPE into a single Triton launch, all warmed at load.
- **2,048-row chunked frozen-head CE** (`halo/kernels/chunked_head_ce.py`, `halo/trainers/sft.py`): scores only supervised positions directly over Liger's in-place cross-entropy kernel at all token counts without building a full `[tokens, vocab]` logits plane.
- **Hopper `(9, 0)` multi-tensor `AdamWBF16`** (`halo/optimizers/adamw_bf16.py`): collapses 728 per-parameter Triton optimizer launches/step into 3 bit-identical batched launches.

## Result

**From 2,368.6 to 4,138.5 tokens/s/GPU (1.747× / +74.72%)**, geometric mean over the 9 points both sides fit. Reference row `muse-glimmer-30b-sft-lora-1gpu` on 1× H200, `meta-models/Muse-Glimmer-30B`, 25 steps, seed 42, 3 interleaved repeats + 1 warm-up per side against base `d1828363` from a clean clone (`modified: false`). Every check (`finite_loss`, `batch_digests`, `order`, `data`, `step1_loss`, `loss_band`, `loss_mean`) passed on every repeat. Full output: `competition/results/muse-glimmer-30b-sft-lora-1gpu/`.

| Point | Base tok/s | Head tok/s | Speedup | Peak GiB base → head |
|---|---:|---:|---:|---|
| seq 1k, batch 1 | 1,626.3 | 3,238.8 | 1.992× | 61.1 → 64.0 |
| seq 1k, largest batch that fits (16) | 2,601.2 | 4,410.9 | 1.696× | 111.8 → 129.6 |
| seq 2k, batch 1 | 2,188.5 | 4,181.3 | 1.911× | 64.4 → 73.9 |
| seq 2k, largest batch that fits (8) | 2,587.4 | 4,370.0 | 1.689× | 111.8 → 129.7 |
| seq 4k, batch 1 | 2,428.1 | 4,342.9 | 1.789× | 71.2 → 93.6 |
| seq 4k, largest batch that fits (5) | 2,569.6 | 4,170.7 | 1.623× | 125.3 → 129.4 |
| seq 8k, batch 1 | 2,499.1 | 4,341.1 | 1.737× | 84.7 → 130.9 |
| seq 8k, largest batch that fits (2) | 2,535.1 | 4,221.8 | 1.665× | 111.8 → 129.7 |
| seq 16k, batch 1 & largest batch (1) | 2,478.4 | 4,109.6 | 1.658× | 111.8 → 129.7 |
| seq 32k, batch 1 & largest batch (1) | OOM | 3,609.1 | — | — → 129.7 |

No point is slower; all 9 shared points are outside noise. Both 32k points fit only on head and are excluded from the gain.

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure muse-glimmer-30b-sft-lora-1gpu --point 4096x1
```

1× NVIDIA H200; verified from an empty HF + scratch cache in **5.91 min** on HEAD (`4,238.7 tok/s/GPU`) and **1.70 min** on warm-cache base (`2,369.8 tok/s/GPU`).

## What it builds on

Nothing beyond Halo and its pre-installed dependencies (PyTorch, Triton, Liger Kernel, PEFT, Transformers, TRL).

## Limits

- Single-GPU LoRA SFT only (`gradient_accumulation_steps: 1` for adaptive checkpointing; frozen bias-free bf16/fp16 LM head on one process with `use_liger_kernel: false` for chunked CE). Multi-GPU, MoE, MTP, Liger, image rows, DoRA, multi-adapter, and non-NLL runs fall back to the stock path.
- Measured on 1× H200 only; async `gu` offload scales to available host/cgroup RAM and disables when constrained.

## Acknowledgment

- Rules read and accepted by: @Parassharmaa, 2026-12-08
