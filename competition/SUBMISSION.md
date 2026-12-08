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
- Branch of the public fork that holds the final code: opt-meta-muse-glimmer

## What changed and why

Three changes speed up single-GPU LoRA SFT on Muse Glimmer 30B. Each is on by default, needs no config key, and has a `HALO_` switch that turns it off.

- **Fused decoder kernels** (`halo/models/families/muse_glimmer.py`, `halo/kernels/sigmoid_gate.py`): the centered `(1+w)` RMSNorm runs as Liger's Gemma-mode kernel, the other RMSNorms as torch's fused `rms_norm`, the MLP as Halo's fused GLU, and the attention output gate as one Triton kernel per direction. Every kernel is warmed at load, so no step compiles.
- **Tensor-core LoRA** (`halo/models/peft_fast_lora.py`): each plain PEFT LoRA linear runs as one autograd function. Its adapter GEMMs run on bf16 tensor cores with each fp32 factor split into a bf16 high and low term, which keeps adapter gradients within 4e-6 of fp64 (plain bf16 gives 2.4e-3).
- **Active-token head loss** (`halo/trainers/sft.py`): the trainer keeps only the supervised positions of the backbone's last hidden state and runs Liger's fused linear cross-entropy over the 202,048-word head, so the full logits tensor is never built.

Under 2,048 tokens per micro-batch, where kernel launches from the host set the step time, the fused paths other than torch's `rms_norm` step aside for the stock code. The kit's data and loss checks pass at every point, so the rows, token IDs and losses match the base.

## Result

**From 2,362.6 to 2,839.8 tokens/s/GPU (+20.2%)**, the geometric mean over the 9 points both sides fit. Reference row `muse-glimmer-30b-sft-lora-1gpu` on 1× H200, `meta-models/Muse-Glimmer-30B`, 25 steps, seed 42, 3 interleaved repeats per side against base `d1828363`. Every check passed on every repeat. Full output: `competition/results/muse-glimmer-30b-sft-lora-1gpu/`.

| Point | Base tok/s | Head tok/s | Peak GiB base → head |
|---|---:|---:|---|
| seq 1k, batch 1 | 1,651.6 | 1,824.1 | 61.1 → 61.1 |
| seq 1k, largest batch that fits (16) | 2,606.4 | 3,201.0 | 111.8 → 74.6 |
| seq 2k, batch 1 | 2,130.7 | 2,551.5 | 64.4 → 59.8 |
| seq 2k, largest batch that fits (8) | 2,582.6 | 3,170.7 | 111.8 → 74.6 |
| seq 4k, batch 1 | 2,404.2 | 2,893.9 | 71.2 → 61.9 |
| seq 4k, largest batch that fits (5) | 2,569.4 | 3,137.8 | 125.3 → 78.9 |
| seq 8k, batch 1 | 2,487.9 | 3,019.8 | 84.7 → 66.2 |
| seq 8k, largest batch that fits (2) | 2,530.4 | 3,075.6 | 111.8 → 74.7 |
| seq 16k, batch 1 | 2,490.0 | 3,015.4 | 111.8 → 74.7 |
| seq 16k, largest batch that fits (1) | 2,490.0 | 3,015.4 | 111.8 → 74.7 |
| seq 32k, batch 1 and largest batch (1) | does not fit | 2,934.9 | — → 91.6 |

No point is slower. The 32k points fit only on the head, so they are left out of the gain.

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure muse-glimmer-30b-sft-lora-1gpu --point 4096x1
```

One GPU; measured on H200. The time from an empty cache has not been measured yet.

## What it builds on

Nothing beyond Halo and its own dependencies (Liger Kernel, PEFT, Triton).

## Limits

- Single-GPU LoRA SFT only. The fused head loss steps aside for more than one process, routed experts, MTP, Liger, a non-NLL loss, image rows, or a loss that reads logits. Fast LoRA steps aside for DoRA, dropout in training, adapter biases, several adapters, or ZeRO-3. In each case the stock path runs.
- Measured on H200 only.
- The recorded head tree is marked modified: the measurement container left out `.env.example` and the two skills symlinks, which no training code reads.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @Parassharmaa, 2026-12-08
