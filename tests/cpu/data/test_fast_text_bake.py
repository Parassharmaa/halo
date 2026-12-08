#!/usr/bin/env python3
"""Parity and edge-case tests for the fast batched raw-text bake (:mod:`halo.data.preprocessed.text_bake`)."""

from __future__ import annotations

import pytest
from datasets import Dataset, load_from_disk

from halo.data.pipeline.coordinated_map import coordinated_filter, coordinated_map, coordinated_pack
from halo.data.pipeline.rejected_rows import is_valid_example
from halo.data.pipeline.text_rows import build_text_row_processor
from halo.data.preprocessed.metadata import PreprocessingConfig
from halo.data.preprocessed.preparation import preprocess_dataset
from halo.data.preprocessed.text_bake import tokenize_and_pack_text_split, tokenize_text_split
from tests.common.models import QWEN3_0_6B
from tests.common.tokenizers import load_cached_tokenizer


def _reference_text_tokenize(dataset: Dataset, tokenizer, config: PreprocessingConfig) -> Dataset:
    processor = build_text_row_processor(
        tokenizer=tokenizer,
        max_length=config.max_length,
        text_field=config.text_field,
        append_eos=config.append_eos,
        truncate=not config.pack_sequences,
    )
    tokenized = coordinated_map(dataset, processor, num_proc=1, remove_columns=list(dataset.column_names))
    return coordinated_filter(tokenized, is_valid_example, num_proc=1)


@pytest.mark.parametrize("strategy", ["bfd", "bfd_split", "wrapped"])
def test_fast_packed_text_matches_reference_with_empty_and_null_rows(tmp_path, monkeypatch, strategy):
    """Inline empty/null filtering must align 1,000-row pack batches identically to map+filter+pack."""
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "cache"))
    tokenizer = load_cached_tokenizer(QWEN3_0_6B)
    texts = [
        None if i % 17 == 0 else ("" if i % 11 == 0 else f"Document {i}: " + "hello world " * (1 + (i % 15)))
        for i in range(2_200)
    ]
    dataset = Dataset.from_dict({"id": list(range(len(texts))), "text": texts})
    config = PreprocessingConfig(
        model_name_or_path=QWEN3_0_6B,
        mode="text",
        max_length=64,
        pack_sequences=True,
        packing_strategy=strategy,
        num_proc=2,
    )

    ref_tok = _reference_text_tokenize(dataset, tokenizer, config)
    expected = coordinated_pack(ref_tok, seq_length=64, strategy=strategy, num_proc=1)
    actual = tokenize_and_pack_text_split(dataset, tokenizer, config)

    assert actual.column_names == expected.column_names
    assert actual[:] == expected[:]


@pytest.mark.parametrize("append_eos", [True, False])
def test_fast_unpacked_text_matches_reference_truncation(tmp_path, monkeypatch, append_eos):
    """Unpacked text mode truncates and reserves the trailing EOS slot identically to the row processor."""
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "cache"))
    tokenizer = load_cached_tokenizer(QWEN3_0_6B)
    texts = ["", "short text", " ".join(f"word{i}" for i in range(40)), None, "another doc"]
    dataset = Dataset.from_dict({"text": texts})
    config = PreprocessingConfig(
        model_name_or_path=QWEN3_0_6B,
        mode="text",
        max_length=12,
        append_eos=append_eos,
        pack_sequences=False,
        num_proc=1,
    )

    expected = _reference_text_tokenize(dataset, tokenizer, config)
    actual = tokenize_text_split(dataset, tokenizer, config)

    assert actual[:] == expected[:]


def test_fast_text_bake_respects_indexed_split_subset(tmp_path, monkeypatch):
    """A ``train_test_split`` dataset carries ``_indices``; the fast path must bake only the split's rows in order."""
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "cache"))
    tokenizer = load_cached_tokenizer(QWEN3_0_6B)
    full = Dataset.from_dict({"text": [f"Row number {i} with distinct content {i * 7}." for i in range(60)]})
    split = full.train_test_split(test_size=0.2, seed=42)
    assert split["train"]._indices is not None

    config = PreprocessingConfig(
        model_name_or_path=QWEN3_0_6B,
        mode="text",
        max_length=32,
        pack_sequences=True,
        packing_strategy="bfd",
        num_proc=1,
    )
    expected_train = coordinated_pack(_reference_text_tokenize(split["train"], tokenizer, config), 32, "bfd", num_proc=1)
    result = preprocess_dataset(split, tokenizer, config)

    assert result["train"][:] == expected_train[:]


def test_fast_text_bake_raises_when_all_rows_empty(tmp_path, monkeypatch):
    """All-empty input must still raise loudly instead of writing an empty artifact."""
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "cache"))
    tokenizer = load_cached_tokenizer(QWEN3_0_6B)
    dataset = Dataset.from_dict({"text": ["", None, ""]})
    config = PreprocessingConfig(
        model_name_or_path=QWEN3_0_6B,
        mode="text",
        max_length=32,
        pack_sequences=True,
        num_proc=1,
    )
    with pytest.raises(ValueError, match="Every example in the 'train' split was dropped"):
        tokenize_and_pack_text_split(dataset, tokenizer, config)


def test_fast_text_bake_matches_reference_on_special_tokens_unicode_and_direct_save(tmp_path, monkeypatch):
    """Special/added tokens, Unicode NFC normalization and direct on-disk Arrow shards must match reference."""
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "cache"))
    tokenizer = load_cached_tokenizer(QWEN3_0_6B)
    texts = [
        "Plain ASCII text with contractions: don't, isn't, we'll, 12345.",
        "Decomposed NFC cafe\u0301 na\u0308ive — curly “quotes” and emoji 🚀🔥!",
        f"Embedded special token {tokenizer.eos_token} inside text.",
        "Control chars \x1c\x1d\x1e\x1f and tabs\t\r\n  spaces   ",
    ]
    dataset = Dataset.from_dict({"text": texts})
    config = PreprocessingConfig(
        model_name_or_path=QWEN3_0_6B,
        mode="text",
        max_length=64,
        pack_sequences=True,
        packing_strategy="bfd",
        num_proc=1,
    )
    expected = coordinated_pack(_reference_text_tokenize(dataset, tokenizer, config), 64, "bfd", num_proc=1)
    out_dir = tmp_path / "prepared"
    preprocess_dataset(dataset, tokenizer, config, output_dir=str(out_dir))
    reloaded = load_from_disk(str(out_dir))["train"]

    assert reloaded.column_names == expected.column_names
    assert reloaded[:] == expected[:]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
