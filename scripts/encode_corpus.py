"""
Tests for the BPE tokenizer: round-trip correctness and special-token handling.

Usage:
    pytest tests/test_tokenizer.py --data-path /path/to/validation.txt

If --data-path is not provided, a small built-in sample of text is used
instead, so this file can also run with no external data at all
(useful for CI / quick sanity checks without needing the real corpus).
"""
import random

import pytest # type: ignore

from src.Tokenizer import train_bpe, ByteTokenizer


SPECIAL_TOKEN = "<|endoftext|>"

# Fallback text used when no real validation file is provided -- enough
# variety (repeated words, punctuation, a few different "documents") to
# exercise pretokenization and merging meaningfully.
FALLBACK_TEXT = SPECIAL_TOKEN.join([
    "The quick brown fox jumps over the lazy dog.",
    "Pack my box with five dozen liquor jugs!",
    "How vexingly quick daft zebras jump.",
    "The five boxing wizards jump quickly.",
    "Sphinx of black quartz, judge my vow.",
    "Amazingly few discotheques provide jukeboxes.",
] * 20)  # repeat for enough frequency signal to produce real merges


def pytest_addoption(parser):
    parser.addoption("--data-path", action="store", default=None,
                      help="path to a validation text file; if omitted, uses built-in fallback text")


@pytest.fixture(scope="module")
def sample_and_tokenizer(request):
    """
    Builds a small tokenizer trained on a sample of documents, and returns
    (sample_docs, tokenizer) for the tests below to share -- training BPE
    is somewhat expensive, so we do it once per test session, not per test.
    """
    data_path = request.config.getoption("--data-path")

    if data_path:
        with open(data_path, "r", encoding="utf-8") as f:
            valid_text = f.read()
    else:
        valid_text = FALLBACK_TEXT

    docs = [d for d in valid_text.split(SPECIAL_TOKEN) if d.strip()]
    random.seed(42)
    sample = random.sample(docs, min(100, len(docs)))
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