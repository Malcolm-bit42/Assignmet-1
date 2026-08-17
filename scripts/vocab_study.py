"""
scripts/vocab_study.py
Analyzes the relationship between target vocabulary size and compression ratio.
"""

import argparse
from pathlib import Path
import math
from Tokenizer import train_bpe
import random


vocab_sizes = [1000, 2000, 4000, 6000, 8000, 10000, 12000, 14000, 16000]
special_tokens = "<|endoftext|>"
Dataset = "the gut sucked"

docs = [d for d in Dataset.split(special_tokens) if d.strip()]
random.seed(42)
sample = random.sample(docs, min(15000, len(docs)))
sample_text = special_tokens.join(sample)

results = {}

for vs in vocab_sizes:
    vocab, merges, ratio  = train_bpe(sample_text, vs, (special_tokens,))
    results[vs] = ratio

    print(f"vocab_size={vs:>6}: {ratio:.3f} bytes/token")