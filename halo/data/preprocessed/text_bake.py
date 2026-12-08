"""Fast batched raw-text tokenization and fused packing over Arrow columns using COW-forked workers."""

from __future__ import annotations

import array
import contextlib
import ctypes
import json
import logging
import multiprocessing as mp
import os
import pickle
import re
import selectors
import signal
import struct
import unicodedata
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
import orjson
import pyarrow as pa
import pyarrow.compute as pc
import regex as unicode_re
import tokenizers
from datasets import Dataset, DatasetInfo, Features, load_from_disk
from transformers import PreTrainedTokenizerBase

from halo.data.pipeline.coordinated_map import (
    PACK_BATCH_ROWS,
    resolve_map_num_proc,
    resolve_packer,
    run_load_rank_first,
)
from halo.data.pipeline.rejected_rows import report_rejected_rows
from halo.data.preprocessed.metadata import PreprocessingConfig

logger = logging.getLogger(__name__)

# Raised BPE cache capacity prevents HF tokenizers' non-LRU cache from clearing every 10k unique words.
_BPE_CACHE_CAPACITY = 500_000
# Minimum valid rows before spawning COW-fork workers outweighs in-process batching.
_MIN_FORK_ROWS = 2 * PACK_BATCH_ROWS
# Probe covering contractions, punctuation, whitespace, NFC normalization and emoji for parity self-checks.
_PARITY_PROBES = (
    "The quick brown fox's 12345 jumps - isn't it?\n\n   trailing   spaces\t\r\n",
    "Café naïve résumé — “quotes” and emoji 🚀🔥 2026!",
    "".join(chr(c) for c in range(1, 128)),
)

# Read-only worker state inherited across fork() without pickling large Arrow buffers or tokenizers.
_fork_state: dict[str, Any] = {}


@dataclass(frozen=True)
class _ByteLevelBpePlan:
    """Verified C-regex + per-worker word-cache plan for standard ByteLevel BPE tokenizers."""

    pat_unicode: Any
    pat_ascii: re.Pattern[str] | None
    added_re: re.Pattern[str] | None
    added_prefix: str | None
    needs_nfc: bool
    byte_to_char: tuple[str, ...]
    ascii_trans: dict[int, int]


def _build_byte_level_tables() -> tuple[tuple[str, ...], dict[int, int]]:
    """GPT-2 ByteLevel byte-to-unicode lookup table and ASCII ``str.translate`` map."""
    raw_bytes = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    codepoints = raw_bytes[:]
    extra = 0
    for byte_val in range(256):
        if byte_val not in raw_bytes:
            raw_bytes.append(byte_val)
            codepoints.append(256 + extra)
            extra += 1
    byte_to_char = tuple(chr(cp) for _, cp in sorted(zip(raw_bytes, codepoints, strict=True)))
    ascii_trans = str.maketrans({chr(b): byte_to_char[b] for b in range(128)})
    return byte_to_char, ascii_trans


_BYTE_TO_CHAR, _ASCII_TRANS = _build_byte_level_tables()
_PACK_INT32 = struct.Struct("=i").pack


def _try_build_ascii_regex(pat_str: str, pat_unicode: Any) -> re.Pattern[str] | None:
    """Derive a stdlib ``re`` ASCII-equivalent pattern when it splits all 128 ASCII chars identically."""
    prop_map = {
        r"\p{Lu}": "A-Z",
        r"\p{Ll}": "a-z",
        r"\p{Lt}": "",
        r"\p{Lm}": "",
        r"\p{Lo}": "",
        r"\p{M}": "",
        r"\p{L}": "A-Za-z",
        r"\p{N}": "0-9",
    }
    ws_chars = r"\t\n\x0b\x0c\r\x1c-\x1f "
    out: list[str] = []
    in_class = False
    idx = 0
    while idx < len(pat_str):
        if pat_str.startswith((r"\p{", r"\P{"), idx):
            end = pat_str.find("}", idx)
            if end < 0:
                return None
            tok = pat_str[idx : end + 1]
            dst = prop_map.get(tok)
            if dst is None:
                return None
            if in_class:
                out.append(dst)
            else:
                if not dst:
                    return None
                out.append(f"[{dst}]")
            idx = end + 1
            continue
        ch = pat_str[idx]
        if ch == "\\" and idx + 1 < len(pat_str):
            nxt = pat_str[idx + 1]
            if nxt == "s":
                out.append(ws_chars if in_class else f"[{ws_chars}]")
                idx += 2
                continue
            if nxt == "S" and not in_class:
                out.append(f"[^{ws_chars}]")
                idx += 2
                continue
            out.append(pat_str[idx : idx + 2])
            idx += 2
            continue
        if ch == "[":
            in_class = True
        elif ch == "]":
            in_class = False
        out.append(ch)
        idx += 1
    try:
        compiled = re.compile("".join(out), re.ASCII)
    except re.error:
        return None
    for sample in (_PARITY_PROBES[0], _PARITY_PROBES[2]):
        if compiled.findall(sample) != pat_unicode.findall(sample):
            return None
    return compiled


def _extract_byte_level_split_regex(pre_tokenizer: Any) -> str | None:
    """Return the split regex of a standard ``Sequence([Split(Regex), ByteLevel])`` pre-tokenizer, else None."""
    if not isinstance(pre_tokenizer, dict) or pre_tokenizer.get("type") != "Sequence":
        return None
    steps = pre_tokenizer.get("pretokenizers")
    if not isinstance(steps, list) or len(steps) != 2:
        return None
    split_step, byte_step = steps
    if not isinstance(split_step, dict) or not isinstance(byte_step, dict):
        return None
    if split_step.get("type") != "Split" or split_step.get("behavior") != "Isolated" or split_step.get("invert"):
        return None
    pattern = split_step.get("pattern")
    if not isinstance(pattern, dict) or not isinstance(pattern.get("Regex"), str):
        return None
    if byte_step.get("type") != "ByteLevel" or byte_step.get("add_prefix_space") or byte_step.get("use_regex"):
        return None
    return pattern["Regex"]


def _encode_single_with_plan(
    text: str,
    backend: tokenizers.Tokenizer,
    bpe_tokenize: Callable[[str], list[Any]],
    plan: _ByteLevelBpePlan,
    word_cache: dict[str, tuple[int, ...]],
) -> list[int]:
    """Encode one string through ``plan`` for startup parity verification."""
    if (
        plan.added_re is not None
        and (plan.added_prefix is None or plan.added_prefix in text)
        and plan.added_re.search(text) is not None
    ):
        return backend.encode(text, add_special_tokens=False).ids
    if text.isascii():
        pieces = (plan.pat_ascii or plan.pat_unicode).findall(text)
    else:
        normalized = unicodedata.normalize("NFC", text) if plan.needs_nfc else text
        pieces = plan.pat_unicode.findall(normalized)
    out: list[int] = []
    for piece in pieces:
        toks = word_cache.get(piece)
        if toks is None:
            mapped = (
                piece.translate(plan.ascii_trans)
                if piece.isascii()
                else "".join(plan.byte_to_char[b] for b in piece.encode("utf-8"))
            )
            toks = tuple(tok.id for tok in bpe_tokenize(mapped))
            word_cache[piece] = toks
        out.extend(toks)
    return out


def _try_build_byte_level_bpe_plan(
    backend: tokenizers.Tokenizer, spec: dict[str, Any]
) -> _ByteLevelBpePlan | None:
    """Build and parity-verify a fast C-regex + word-cache BPE plan for standard ByteLevel BPE tokenizers."""
    model = spec.get("model")
    if not isinstance(model, dict) or model.get("type") != "BPE":
        return None
    if (
        model.get("dropout") is not None
        or model.get("byte_fallback")
        or model.get("ignore_merges")
        or model.get("fuse_unk")
        or model.get("continuing_subword_prefix")
        or model.get("end_of_word_suffix")
    ):
        return None
    normalizer = spec.get("normalizer")
    if normalizer is None:
        needs_nfc = False
    elif isinstance(normalizer, dict) and normalizer.get("type") == "NFC":
        needs_nfc = True
    else:
        return None
    pat_str = _extract_byte_level_split_regex(spec.get("pre_tokenizer"))
    if pat_str is None:
        return None
    try:
        pat_unicode = unicode_re.compile(pat_str)
    except unicode_re.error:
        return None

    pat_ascii = _try_build_ascii_regex(pat_str, pat_unicode)
    added_tokens = [
        at["content"]
        for at in spec.get("added_tokens", ())
        if isinstance(at, dict) and isinstance(at.get("content"), str) and at["content"]
    ]
    added_re = (
        re.compile("|".join(re.escape(tok) for tok in sorted(added_tokens, key=len, reverse=True)))
        if added_tokens
        else None
    )
    common_prefix = os.path.commonprefix(added_tokens) if added_tokens else ""
    added_prefix = common_prefix if common_prefix else None

    plan = _ByteLevelBpePlan(
        pat_unicode=pat_unicode,
        pat_ascii=pat_ascii,
        added_re=added_re,
        added_prefix=added_prefix,
        needs_nfc=needs_nfc,
        byte_to_char=_BYTE_TO_CHAR,
        ascii_trans=_ASCII_TRANS,
    )
    # Verify bit-exact parity against HF's backend before enabling the fast path.
    probe_cache: dict[str, tuple[int, ...]] = {}
    bpe_tokenize = backend.model.tokenize
    for sample in _PARITY_PROBES:
        expected = backend.encode(sample, add_special_tokens=False).ids
        actual = _encode_single_with_plan(sample, backend, bpe_tokenize, plan, probe_cache)
        if actual != expected:
            return None
    return plan


def _build_cached_rust_tokenizer(
    backend: tokenizers.Tokenizer, spec: dict[str, Any], raw_str: str
) -> tokenizers.Tokenizer:
    """Clone the fast Rust tokenizer with a larger BPE word cache when its model is BPE."""
    model = spec.get("model")
    if not isinstance(model, dict) or model.get("type") != "BPE":
        return backend
    raw_merges = model.get("merges")
    vocab = model.get("vocab")
    if not isinstance(vocab, dict) or not isinstance(raw_merges, list):
        return backend
    merges = []
    for pair in raw_merges:
        parts = tuple(pair) if isinstance(pair, list) else tuple(pair.split(" ", 1))
        if len(parts) != 2:
            return backend
        merges.append(parts)
    rebuilt = tokenizers.Tokenizer.from_str(raw_str)
    rebuilt.model = tokenizers.models.BPE(
        vocab=vocab,
        merges=merges,
        cache_capacity=_BPE_CACHE_CAPACITY,
        dropout=model.get("dropout"),
        unk_token=model.get("unk_token"),
        continuing_subword_prefix=model.get("continuing_subword_prefix") or "",
        end_of_word_suffix=model.get("end_of_word_suffix") or "",
        fuse_unk=bool(model.get("fuse_unk", False)),
        byte_fallback=bool(model.get("byte_fallback", False)),
        ignore_merges=bool(model.get("ignore_merges", False)),
    )
    return rebuilt


def supports_fast_text_bake(tokenizer: Any, config: PreprocessingConfig) -> bool:
    """True when ``tokenizer`` carries a fast Rust backend usable on the batched raw-text path."""
    return (
        config.mode == "text"
        and not config.is_vlm
        and config.tokenizer_backend == "hf"
        and isinstance(tokenizer, PreTrainedTokenizerBase)
        and getattr(tokenizer, "backend_tokenizer", None) is not None
    )


def _extract_valid_text_column(dataset: Dataset, config: PreprocessingConfig, split_name: str) -> pa.ChunkedArray:
    """Return non-empty strings from ``config.text_field`` as an Arrow column, raising if every row drops."""
    original_len = len(dataset)
    if original_len == 0:
        return pa.chunked_array([], type=pa.string())

    if dataset._indices is None:
        col = dataset.data.table.column(config.text_field)
    else:
        col = dataset.select_columns([config.text_field]).with_format("arrow")[:].column(config.text_field)
    if pa.types.is_string(col.type) or pa.types.is_large_string(col.type):
        if col.null_count == 0 and (pc.min(pc.binary_length(col)).as_py() or 0) > 0:
            valid_col = col
            kept_len = original_len
        else:
            valid_mask = pc.and_(pc.is_valid(col), pc.greater(pc.binary_length(col), 0))
            valid_col = pc.filter(col, valid_mask)
            kept_len = len(valid_col)
    else:
        raw = col.to_pylist()
        kept = [value for value in raw if isinstance(value, str) and value]
        valid_col = pa.chunked_array([pa.array(kept, type=pa.string())])
        kept_len = len(kept)

    if original_len > 0 and kept_len == 0:
        raise ValueError(
            f"Every example in the '{split_name}' split was dropped during tokenization "
            f"({original_len} → 0). The usual cause is a wrong field name (check conversation_field / text_field) "
            f"or an assistant_message_template that does not match the rendered assistant turn, "
            f"not max_length={config.max_length}. Inspect one raw example against the config."
        )

    report_rejected_rows(
        original_len,
        kept_len,
        f"tokenization of '{split_name}' (rows over max_length={config.max_length})",
    )
    return valid_col


def _init_fork_worker() -> None:
    """Keep each forked worker single-threaded inside Rust tokenizers without touching the parent env."""
    os.environ["TOKENIZERS_PARALLELISM"] = "false"


def _encode_batch_with_plan(
    texts: list[str],
    rust_tok: tokenizers.Tokenizer,
    plan: _ByteLevelBpePlan,
    word_cache: dict[str, bytes],
    *,
    eos_id: int | None,
    append_eos: bool,
    truncate: bool,
    max_length: int,
) -> pa.Array:
    """Batch-encode ``texts`` via C-regex + packed-int32 word cache + zero-copy Arrow ``ListArray``."""
    findall_u = plan.pat_unicode.findall
    findall_a = plan.pat_ascii.findall if plan.pat_ascii is not None else findall_u
    added_re = plan.added_re
    added_search = added_re.search if added_re is not None else None
    added_prefix = plan.added_prefix
    needs_nfc = plan.needs_nfc
    nfc = unicodedata.normalize
    bpe_tokenize = rust_tok.model.tokenize
    ascii_trans = plan.ascii_trans
    byte_to_char = plan.byte_to_char

    pack_i = _PACK_INT32
    eos_bytes = pack_i(eos_id) if (append_eos and eos_id is not None) else b""
    cap_toks = (max_length - 1 if eos_bytes else max_length) if truncate else None
    cap_bytes = cap_toks * 4 if cap_toks is not None else None

    join_bytes = b"".join
    getitem = word_cache.__getitem__
    chunks: list[bytes] = []
    append_chunk = chunks.append
    offsets = array.array("i", [0])
    append_offset = offsets.append
    offset = 0

    for text in texts:
        if (
            added_search is not None
            and (added_prefix is None or added_prefix in text)
            and added_search(text) is not None
        ):
            ids = rust_tok.encode(text, add_special_tokens=False).ids
            if cap_toks is not None and len(ids) > cap_toks:
                del ids[cap_toks:]
            if eos_bytes:
                ids.append(eos_id)
            chunk = array.array("i", ids).tobytes()
            append_chunk(chunk)
            offset += len(ids)
            append_offset(offset)
            continue

        pieces = findall_a(text) if text.isascii() else findall_u(nfc("NFC", text) if needs_nfc else text)
        try:
            chunk = join_bytes(map(getitem, pieces))
        except KeyError:
            for piece in pieces:
                if piece not in word_cache:
                    mapped = (
                        piece.translate(ascii_trans)
                        if piece.isascii()
                        else "".join(byte_to_char[b] for b in piece.encode("utf-8"))
                    )
                    toks = bpe_tokenize(mapped)
                    word_cache[piece] = (
                        pack_i(toks[0].id) if len(toks) == 1 else array.array("i", (tok.id for tok in toks)).tobytes()
                    )
            chunk = join_bytes(map(getitem, pieces))

        if cap_bytes is not None and len(chunk) > cap_bytes:
            chunk = chunk[:cap_bytes]
        if eos_bytes:
            append_chunk(chunk)
            append_chunk(eos_bytes)
            offset += (len(chunk) >> 2) + 1
        else:
            append_chunk(chunk)
            offset += len(chunk) >> 2
        append_offset(offset)

    flat_bytes = join_bytes(chunks)
    values = pa.Array.from_buffers(pa.int32(), offset, [None, pa.py_buffer(flat_bytes)])
    offsets_arr = pa.Array.from_buffers(pa.int32(), len(offsets), [None, pa.py_buffer(offsets.tobytes())])
    return pa.ListArray.from_arrays(offsets_arr, values)


def _encode_batch_with_rust(
    texts: list[str],
    rust_tok: tokenizers.Tokenizer,
    *,
    eos_id: int | None,
    append_eos: bool,
    truncate: bool,
    max_length: int,
) -> pa.Array:
    """Batch-encode ``texts`` via ``encode_batch_fast`` into an ``int32`` Arrow ``ListArray``."""
    encodings = rust_tok.encode_batch_fast(texts, add_special_tokens=False)
    add_eos = append_eos and eos_id is not None
    cap = (max_length - 1 if add_eos else max_length) if truncate else None

    rows = []
    for enc in encodings:
        ids = enc.ids
        if cap is not None and len(ids) > cap:
            del ids[cap:]
        if add_eos:
            ids.append(eos_id)
        rows.append(ids)
    return pa.array(rows, type=pa.list_(pa.int32()))


def _encode_batch(
    texts: list[str],
    rust_tok: tokenizers.Tokenizer,
    plan: _ByteLevelBpePlan | None,
    word_cache: dict[str, bytes],
    *,
    eos_id: int | None,
    append_eos: bool,
    truncate: bool,
    max_length: int,
) -> pa.Array:
    if plan is not None:
        return _encode_batch_with_plan(
            texts,
            rust_tok,
            plan,
            word_cache,
            eos_id=eos_id,
            append_eos=append_eos,
            truncate=truncate,
            max_length=max_length,
        )
    return _encode_batch_with_rust(
        texts,
        rust_tok,
        eos_id=eos_id,
        append_eos=append_eos,
        truncate=truncate,
        max_length=max_length,
    )


def _serialize_table(table: pa.Table) -> bytes:
    sink = pa.BufferOutputStream()
    with pa.ipc.new_stream(sink, table.schema) as writer:
        writer.write_table(table)
    return sink.getvalue().to_pybytes()


def _deserialize_table(blob: bytes) -> pa.Table:
    return pa.ipc.open_stream(blob).read_all()


def _worker_pack_dynamic(_worker_id: int) -> list[tuple[int, str | bytes, int]]:
    """Dynamically claim ``PACK_BATCH_ROWS`` batches, tokenize and pack them, writing shards directly when enabled."""
    col: pa.ChunkedArray = _fork_state["col"]
    rust_tok: tokenizers.Tokenizer = _fork_state["rust_tok"]
    plan: _ByteLevelBpePlan | None = _fork_state["plan"]
    eos_id: int | None = _fork_state["eos_id"]
    append_eos: bool = _fork_state["append_eos"]
    max_length: int = _fork_state["max_length"]
    packer: Callable[[pa.Table, int], pa.Table] = _fork_state["packer"]
    split_output_dir: str | None = _fork_state["split_output_dir"]
    counter = _fork_state["counter"]
    batch_order: list[int] = _fork_state["batch_order"]
    num_batches = len(batch_order)
    total_rows = len(col)

    word_cache: dict[str, bytes] = {}
    outputs: list[tuple[int, str | bytes, int]] = []
    while True:
        with counter.get_lock():
            slot = counter.value
            counter.value = slot + 1
        if slot >= num_batches:
            break
        batch_idx = batch_order[slot]
        start = batch_idx * PACK_BATCH_ROWS
        length = min(PACK_BATCH_ROWS, total_rows - start)
        texts = col.slice(start, length).to_pylist()
        ids_array = _encode_batch(
            texts,
            rust_tok,
            plan,
            word_cache,
            eos_id=eos_id,
            append_eos=append_eos,
            truncate=False,
            max_length=max_length,
        )
        packed = packer(pa.table({"input_ids": ids_array}), max_length)
        if split_output_dir is not None:
            filename = f"data-{batch_idx:05d}.arrow"
            filepath = os.path.join(split_output_dir, filename)
            with pa.OSFile(filepath, "wb") as sink, pa.ipc.new_stream(sink, packed.schema) as writer:
                writer.write_table(packed)
            outputs.append((batch_idx, filename, packed.num_rows))
        else:
            outputs.append((batch_idx, _serialize_table(packed), packed.num_rows))
    return outputs


def _worker_tokenize_dynamic(_worker_id: int) -> list[tuple[int, bytes]]:
    """Dynamically claim ``PACK_BATCH_ROWS`` batches and emit tokenized ``input_ids`` + ``attention_mask`` streams."""
    col: pa.ChunkedArray = _fork_state["col"]
    rust_tok: tokenizers.Tokenizer = _fork_state["rust_tok"]
    plan: _ByteLevelBpePlan | None = _fork_state["plan"]
    eos_id: int | None = _fork_state["eos_id"]
    append_eos: bool = _fork_state["append_eos"]
    truncate: bool = _fork_state["truncate"]
    max_length: int = _fork_state["max_length"]
    counter = _fork_state["counter"]
    batch_order: list[int] = _fork_state["batch_order"]
    num_batches = len(batch_order)
    total_rows = len(col)

    word_cache: dict[str, bytes] = {}
    outputs: list[tuple[int, bytes]] = []
    while True:
        with counter.get_lock():
            slot = counter.value
            counter.value = slot + 1
        if slot >= num_batches:
            break
        batch_idx = batch_order[slot]
        start = batch_idx * PACK_BATCH_ROWS
        length = min(PACK_BATCH_ROWS, total_rows - start)
        texts = col.slice(start, length).to_pylist()
        ids_array = _encode_batch(
            texts,
            rust_tok,
            plan,
            word_cache,
            eos_id=eos_id,
            append_eos=append_eos,
            truncate=truncate,
            max_length=max_length,
        )
        ones = pa.array(np.ones(len(ids_array.values), dtype=np.int8))
        mask_array = pa.ListArray.from_arrays(ids_array.offsets, ones)
        table = pa.table({"input_ids": ids_array, "attention_mask": mask_array})
        outputs.append((batch_idx, _serialize_table(table)))
    return outputs


def _parse_tokenizer_header_spec(raw_str: str) -> dict[str, Any]:
    """Parse tokenizer metadata without deserializing large BPE ``vocab``/``merges`` tables when possible."""
    vocab_idx = raw_str.find('"vocab":')
    if vocab_idx > 0:
        try:
            spec = orjson.loads(raw_str[:vocab_idx] + '"vocab":{},"merges":[]}}')
            if isinstance(spec, dict) and "model" in spec:
                return spec
        except orjson.JSONDecodeError:
            pass
    return orjson.loads(raw_str)


def _prepare_tokenizer_plan(tokenizer: PreTrainedTokenizerBase) -> tuple[tokenizers.Tokenizer, _ByteLevelBpePlan | None]:
    """Return ``(rust_tokenizer, byte_level_plan)``; falls back to enlarged BPE cache if no fast plan applies."""
    backend = tokenizer.backend_tokenizer
    raw_str = backend.to_str()
    header_spec = _parse_tokenizer_header_spec(raw_str)
    plan = _try_build_byte_level_bpe_plan(backend, header_spec)
    if plan is not None:
        return backend, plan
    return _build_cached_rust_tokenizer(backend, orjson.loads(raw_str), raw_str), None


def _compute_lpt_batch_order(col: pa.ChunkedArray, num_batches: int) -> list[int]:
    """Order ``PACK_BATCH_ROWS`` batches longest-first by total UTF-8 byte length to reduce tail imbalance."""
    if num_batches <= 1 or not (pa.types.is_string(col.type) or pa.types.is_large_string(col.type)):
        return list(range(num_batches))
    lengths = pc.binary_length(col).combine_chunks().to_numpy(zero_copy_only=False)
    total_rows = len(lengths)
    return sorted(
        range(num_batches),
        key=lambda bi: int(lengths[bi * PACK_BATCH_ROWS : min(total_rows, (bi + 1) * PACK_BATCH_ROWS)].sum()),
        reverse=True,
    )


def _write_hf_split_metadata(
    split_output_dir: str,
    filenames: list[str],
    schema: pa.Schema,
    split_name: str,
) -> Dataset:
    """Write standard HF ``state.json`` and ``dataset_info.json`` for directly written Arrow shard files."""
    features = Features.from_arrow_schema(schema)
    DatasetInfo(features=features).write_to_directory(split_output_dir)
    state = {
        "_data_files": [{"filename": name} for name in filenames],
        "_fingerprint": uuid.uuid4().hex[:16],
        "_format_columns": None,
        "_format_kwargs": {},
        "_format_type": None,
        "_output_all_columns": False,
        "_split": split_name,
    }
    with open(os.path.join(split_output_dir, "state.json"), "w", encoding="utf-8") as handle:
        json.dump(state, handle)
    return load_from_disk(split_output_dir)


def _run_dynamic_workers(worker_fn: Callable[[int], Any], workers: int, state: dict[str, Any]) -> list[Any]:
    """Execute ``worker_fn`` across ``workers`` COW-forked children over pipes, reaping every child cleanly."""
    _fork_state.clear()
    _fork_state.update(state)
    pids: list[int] = []
    buffers: dict[int, bytearray] = {}
    selector = selectors.DefaultSelector()
    try:
        for worker_id in range(workers):
            r_fd, w_fd = os.pipe()
            pid = os.fork()
            if pid == 0:
                os.close(r_fd)
                for parent_fd in buffers:
                    os.close(parent_fd)
                try:
                    _init_fork_worker()
                    payload = pickle.dumps(("ok", worker_fn(worker_id)), protocol=pickle.HIGHEST_PROTOCOL)
                except BaseException as exc:
                    payload = pickle.dumps(
                        ("err", f"{type(exc).__name__}: {exc}"), protocol=pickle.HIGHEST_PROTOCOL
                    )
                try:
                    with os.fdopen(w_fd, "wb") as handle:
                        handle.write(payload)
                finally:
                    os._exit(0)
            os.close(w_fd)
            pids.append(pid)
            buffers[r_fd] = bytearray()
            selector.register(r_fd, selectors.EVENT_READ)

        while selector.get_map():
            for key, _ in selector.select():
                fd = key.fileobj
                assert isinstance(fd, int)
                chunk = os.read(fd, 1 << 20)
                if chunk:
                    buffers[fd].extend(chunk)
                else:
                    selector.unregister(fd)
                    os.close(fd)
    except BaseException:
        for pid in pids:
            with contextlib.suppress(ProcessLookupError):
                os.kill(pid, signal.SIGTERM)
        for key in list(selector.get_map().values()):
            fd = key.fileobj
            selector.unregister(fd)
            if isinstance(fd, int):
                os.close(fd)
        raise
    finally:
        selector.close()
        for pid in pids:
            with contextlib.suppress(ChildProcessError):
                os.waitpid(pid, 0)
        _fork_state.clear()

    merged: list[Any] = []
    for raw in buffers.values():
        if not raw:
            raise RuntimeError("A forked text-bake worker exited without returning its shard list.")
        status, value = pickle.loads(raw)
        if status != "ok":
            raise RuntimeError(f"Forked text-bake worker failed: {value}")
        merged.extend(value)
    return merged


def tokenize_and_pack_text_split(
    dataset: Dataset,
    tokenizer: PreTrainedTokenizerBase,
    config: PreprocessingConfig,
    split_name: str = "train",
    *,
    split_output_dir: str | None = None,
) -> Dataset:
    """Single-pass raw-text tokenize, filter and pack matching ``tokenize_dataset`` followed by ``coordinated_pack``."""
    packer = resolve_packer(config.packing_strategy)
    logger.info(f"Tokenizing and packing {split_name} split ({len(dataset)} examples)...")

    def _run() -> Dataset:
        col = _extract_valid_text_column(dataset, config, split_name)
        total_rows = len(col)
        if total_rows == 0:
            raise ValueError(f"Cannot pack the {split_name} split: it has no rows.")

        rust_tok, plan = _prepare_tokenizer_plan(tokenizer)
        num_proc = resolve_map_num_proc(config.num_proc)
        num_batches = (total_rows + PACK_BATCH_ROWS - 1) // PACK_BATCH_ROWS
        if split_output_dir is not None:
            os.makedirs(split_output_dir, exist_ok=True)

        use_fork = hasattr(os, "fork") and num_proc > 1 and total_rows >= _MIN_FORK_ROWS
        workers = max(1, min(num_proc, num_batches)) if use_fork else 1
        state = {
            "col": col,
            "rust_tok": rust_tok,
            "plan": plan,
            "eos_id": tokenizer.eos_token_id,
            "append_eos": config.append_eos,
            "max_length": config.max_length,
            "packer": packer,
            "split_output_dir": split_output_dir,
            "counter": mp.Value(ctypes.c_int, 0),
            "batch_order": _compute_lpt_batch_order(col, num_batches),
        }

        if use_fork:
            results = _run_dynamic_workers(_worker_pack_dynamic, workers, state)
        else:
            _fork_state.clear()
            _fork_state.update(state)
            try:
                results = _worker_pack_dynamic(0)
            finally:
                _fork_state.clear()

        results.sort(key=lambda item: item[0])
        if split_output_dir is not None:
            filenames = [str(item[1]) for item in results]
            first_path = os.path.join(split_output_dir, filenames[0])
            with pa.memory_map(first_path, "r") as source, pa.ipc.open_stream(source) as reader:
                schema = reader.schema
            return _write_hf_split_metadata(split_output_dir, filenames, schema, split_name)

        return Dataset(pa.concat_tables([_deserialize_table(item[1]) for item in results]))

    return run_load_rank_first(_run, f"tokenizing and packing {split_name}")


def tokenize_text_split(
    dataset: Dataset,
    tokenizer: PreTrainedTokenizerBase,
    config: PreprocessingConfig,
    split_name: str = "train",
) -> Dataset:
    """Batched raw-text tokenization with inline empty-row filtering, matching ``tokenize_dataset`` in text mode."""
    logger.info(f"Tokenizing {split_name} split ({len(dataset)} examples)...")

    def _run() -> Dataset:
        col = _extract_valid_text_column(dataset, config, split_name)
        total_rows = len(col)
        if total_rows == 0:
            empty = pa.table(
                {
                    "input_ids": pa.array([], type=pa.list_(pa.int32())),
                    "attention_mask": pa.array([], type=pa.list_(pa.int8())),
                }
            )
            return Dataset(empty)

        rust_tok, plan = _prepare_tokenizer_plan(tokenizer)
        num_proc = resolve_map_num_proc(config.num_proc)
        num_batches = (total_rows + PACK_BATCH_ROWS - 1) // PACK_BATCH_ROWS
        use_fork = hasattr(os, "fork") and num_proc > 1 and total_rows >= _MIN_FORK_ROWS
        workers = max(1, min(num_proc, num_batches)) if use_fork else 1
        state = {
            "col": col,
            "rust_tok": rust_tok,
            "plan": plan,
            "eos_id": tokenizer.eos_token_id,
            "append_eos": config.append_eos,
            "truncate": not config.pack_sequences,
            "max_length": config.max_length,
            "counter": mp.Value(ctypes.c_int, 0),
            "batch_order": _compute_lpt_batch_order(col, num_batches),
        }

        if use_fork:
            results = _run_dynamic_workers(_worker_tokenize_dynamic, workers, state)
        else:
            _fork_state.clear()
            _fork_state.update(state)
            try:
                results = _worker_tokenize_dynamic(0)
            finally:
                _fork_state.clear()

        results.sort(key=lambda item: item[0])
        return Dataset(pa.concat_tables([_deserialize_table(item[1]) for item in results]))

    return run_load_rank_first(_run, f"tokenizing {split_name}")
