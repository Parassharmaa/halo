# Submission

## Track

- Track: opt-hf
- Model: Qwen/Qwen3-4B-Instruct-2507
- Category (optimization tracks): data-processing
- Reference row (optimization tracks): qwen3-4b-data-processing-cpu16
- Best-use tracks: modal
- Team lead: @Parassharmaa
- Writeup: https://huggingface.co/spaces/blazeofchi/halo-opt-hf-data-processing
- Branch of the public fork that holds the final code: work

## What changed and why

Added [halo/data/preprocessed/text_bake.py](../halo/data/preprocessed/text_bake.py) and wired it into `halo/data/preprocessed/preparation.py`, `halo/data/preprocessed/tokenization.py`, `halo/data/pipeline/coordinated_map.py`, and `halo/data/sources/loading.py` to optimize offline raw-text dataset preparation under `tokenizer_backend: hf`.
Baseline Halo copied local Parquet files into `HF_DATASETS_CACHE`, tokenized row by row while allocating unused `attention_mask` lists, ran a separate second-pass filter over 104M tokens, packed in another map pass, and rewrote Arrow shards in `save_to_disk`.
The new path loads local Parquet files directly into Arrow memory, checks non-empty strings zero-copy via `binary_length`, forks 16 copy-on-write workers over lightweight `os.fork()` + `selectors` pipes, and schedules exact 1,000-row batches longest-first (LPT) to minimize tail imbalance.
Each worker pre-tokenizes with C-regex, caches exact HuggingFace `BPE.tokenize` outputs as packed 4-byte `int32` buffers wrapped zero-copy into Arrow `ListArray`s (`pa.Array.from_buffers`), runs TRL's BFD packer inline, and writes final Arrow IPC shard files directly to the output split directory.
Startup parity self-checks verify every ByteLevel BPE plan against `backend.encode`, and documents containing special/added tokens fall back to `backend.encode`, keeping outputs bit-for-bit identical to baseline (`batch_digests ok`).

## Result

- **Headline (NVIDIA H200 host, 16 pinned CPUs, 100,000 FineWeb-Edu `sample-10BT` rows, `max_length=4096`, `packing_strategy=bfd`, 3 interleaved repeats + 1 warm-up per side, `seed: null`):** **3,233.0 → 14,721.0 rows/s** (**4.553× / +355.3%**, outside noise; whole-launch median `49.0 s → 24.6 s`; all checks `inputs`, `batch_digests`, `cold_launches`, `whole_launch` passed).
- `whole sample`: baseline **3,233.0 rows/s** → head **14,721.0 rows/s**.

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure qwen3-4b-data-processing-cpu16
```

- Hardware: 1× `H200` (16 pinned CPUs, `config: scripts/benchmarks/reference/configs/preparation-fineweb-edu.yaml`).
- Runtime: ~1.5 minutes from an empty scratch root and HuggingFace cache (including model/sample download).

## What it builds on

Nothing beyond Halo's existing dependencies (`tokenizers`, `pyarrow`, `regex`, `orjson`, `datasets`, `trl`).

## Limits

- Applies to raw-text (`mode: text`, `is_vlm: false`) preparation with `tokenizer_backend: hf`.
- The ByteLevel BPE word-cache activates only for verified `Sequence([Split(Regex, Isolated), ByteLevel])` BPE tokenizers with `None`/`NFC` normalizers; other fast tokenizers fall back to batched Rust `encode_batch_fast` with a 500k BPE cache.
- Direct Arrow IPC shard writing applies when `num_shards == 1`. Chat-mode and VLM preparation paths are unchanged.

## Acknowledgment

- Rules read and accepted by: @Parassharmaa, 2026-12-08
