"""
Tests for the BPE tokenizer: round-trip correctness and special-token handling.

Usage:
    pytest tests/test_tokenizer.py --data-path /path/to/validation.txt

If --data-path is not provided, a small built-in sample of text is used
instead, so this file can also run with no external data at all
(useful for CI / quick sanity checks without needing the real corpus).
"""
import random

import pytest

from src.Tokenizer import train_bpe, ByteTokenizer
from src.data import load_sample_docs


SPECIAL_TOKEN = "<|endoftext|>"




@pytest.fixture(scope="module")
def sample_and_tokenizer(request):
    """
    Builds a small tokenizer trained on a sample of documents, and returns
    (sample_docs, tokenizer) for the tests below to share -- training BPE
    is somewhat expensive, so we do it once per test session, not per test.
    """
    data_path = request.config.getoption("--data-path")

    
    sample = load_sample_docs(data_path, SPECIAL_TOKEN, n_docs=100, seed=42)
    
    sample_text = SPECIAL_TOKEN.join(sample)

    vocab, merges, _ = train_bpe(sample_text, 300, special_tokens=(SPECIAL_TOKEN,))
    tokenizer = ByteTokenizer(vocab, merges)

    return sample, tokenizer


def test_roundtrip(sample_and_tokenizer):
    """decode(encode(doc)) == doc for every sampled document."""
    sample, tokenizer = sample_and_tokenizer

    failures = []
    for doc in sample:
        ids = tokenizer.encode(doc)
        recovered = tokenizer.decode(ids)
        if recovered != doc:
            failures.append(doc[:50])

    assert not failures, f"{len(failures)} / {len(sample)} documents failed round-trip: {failures[:5]}"


def test_special_token_single_occurrence(sample_and_tokenizer):
    """A document containing the special token encodes to exactly one occurrence of its ID."""
    _, tokenizer = sample_and_tokenizer

    text = f"some preceding text {SPECIAL_TOKEN} some following text"
    ids = tokenizer.encode(text)
    count = ids.count(tokenizer.special_token_id)
    assert count == 1, f"expected exactly 1 occurrence, got {count}"


def test_special_token_edge_positions(sample_and_tokenizer):
    """Special token at the very start, end, and consecutive occurrences all count correctly."""
    _, tokenizer = sample_and_tokenizer

    cases = [
        SPECIAL_TOKEN,
        f"{SPECIAL_TOKEN}abc",
        f"abc{SPECIAL_TOKEN}",
        f"abc{SPECIAL_TOKEN}{SPECIAL_TOKEN}def",
    ]
    for text in cases:
        ids = tokenizer.encode(text)
        expected = text.count(SPECIAL_TOKEN)
        actual = ids.count(tokenizer.special_token_id)
        assert actual == expected, f"on {text!r}: expected {expected}, got {actual}"


def test_ids_fit_uint16(sample_and_tokenizer):
    """Every token ID must fit in uint16 (0-65535), since encoded corpora are saved as uint16."""
    sample, tokenizer = sample_and_tokenizer

    for doc in sample:
        ids = tokenizer.encode(doc)
        assert all(0 <= i <= 65535 for i in ids), f"some ID out of uint16 range in doc: {doc[:50]!r}"