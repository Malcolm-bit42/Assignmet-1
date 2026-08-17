import json
import regex as re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Tuple


PAT = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+
(?!\S)|\s+"""

pretoken_re = re.compile(PAT)

def pretokenize(text):
    return re.findall(pretoken_re, text)

def count_pretokens(text, special_tokens = ("<|endoftext|>",)):
    counts = Counter()
    split_pattern = "|".join(re.escape(s) for s in special_tokens)
    for document in re.split(split_pattern, text):
        counts.update(pretokenize(document))
    return counts

def count_pairs(words_freqs):
    pair_counts = Counter()
    for symbols, freq in words_freqs.items():
        for pair in enumerate(zip(symbols, symbols[1:])):
            pair_counts[pair] += freq
    return pair_counts

def merge_word(symbols, pair):
    merged =[]
    i = 0
    while i < len(symbols):
        if i < len(symbols) - 1 and (symbols[i], symbols[i+1])==pair:
            merged.append(symbols[i] + symbols[i+1])
        else:
            merged.append(symbols[i])
            i +=1
    return tuple(merged)

def str_to_byte(word):
    encoded = word.encode("utf-8")
    return tuple(bytes([c]) for c in encoded)

def train_bpe(input_path, vocab_size, special_tokens):
    vocab = {i: bytes([i]) for i in range(256)} | {256 + i: tok.encode("utf-8") for i, tok in enumerate(special_tokens)}
    next_id = 256 + len(special_tokens)
    num_merges  = vocab_size - len(vocab)

    pretoken_counts = count_pretokens(input_path)

    word_freqs = {}
    for pretoken, freq in pretoken_counts.items():
        symbols = str_to_byte(pretoken)
        word_freqs[pretoken] = [symbols, freq]


    total_bytes = sum(len(symbols) * freq for symbols, freq in word_freqs.values())
    total_tokens = total_bytes

    pair_counts = defaultdict(int)
    pair_to_pretokens =  defaultdict(set)
    for pretoken, (symbols, freq) in word_freqs.items():
        for pair in zip(symbols, symbols[1:]):
            pair_counts[pair] += freq
            pair_to_pretokens[pair].add(pretoken)
    merges = []

    for step in range(num_merges):
        if not pair_counts:
            break
        best_count = max(pair_counts.values())
        best_pair = max(x for x, y in pair_counts.items() if y == best_count)
        total_tokens -= best_count
 
        affected = list(pair_to_pretokens[best_pair])
        for pretoken in affected:
            old, freq = word_freqs[pretoken]
 
            for pair in zip(old, old[1:]):
                pair_counts[pair] -= freq
                if pair_counts[pair] <= 0:
                    del pair_counts[pair]
                pair_to_pretokens[pair].discard(pretoken)
 
            new_symbol = merge_word(old, best_pair)
            word_freqs[pretoken][0] = new_symbol
 
            for pair in zip(new_symbol, new_symbol[1:]):
                pair_counts[pair] += freq

                pair_to_pretokens[pair].add(pretoken)
 
        merges.append(best_pair)
        new_token = best_pair[0] + best_pair[1]
        vocab[next_id] = new_token
        next_id += 1
 
    compression_ratio = total_bytes / total_tokens
    return vocab, merges, compression_ratio


def train_bpe_old(input_path, vocab_size, special_tokens):
    pretoken_counts = count_pretokens(input_path, special_tokens=tuple(special_tokens))
    word_freqs = {str_to_byte(pretoken): count for pretoken, count in pretoken_counts.items()}
 
    vocab = {i: bytes([i]) for i in range(256)}
    for i, token in enumerate(special_tokens):
        vocab[256 + i] = token.encode("utf-8")
    merges = []
    next_iter = 256 + len(special_tokens)
 
    num_merges = vocab_size - len(vocab)
    if num_merges < 0:
        raise ValueError(f"vocab_size={vocab_size} is smaller than the {len(vocab)} "
                         f"special tokens + characters")
 
    for step in range(num_merges):
        pair_counts = count_pairs(word_freqs)
        if not pair_counts:
            break
 
        best_count = max(pair_counts.values())
        best_pair = max(pair for pair, count in pair_counts.items() if count == best_count)
 
        word_freqs = {merge_word(word, best_pair): freq for word, freq in word_freqs.items()}
 
        merges.append(best_pair)
        new_vocab_bytes = best_pair[0] + best_pair[1]
        vocab[next_iter] = new_vocab_bytes
        next_iter += 1
 
    return vocab, merges

def save_vocab(vocab, path):
    serializable = {str(i): tok.decode("latin-1") for i, tok in vocab.items()}
    with open(path, "w", encoding="utf-8") as f:
        json.dump(serializable, f)
 
 
def load_vocab(path):
    with open(path, "r", encoding="utf-8") as f:
        raw = json.load(f)
    return {int(id_str): tok.encode("latin-1") for id_str, tok in raw.items()}
 
 
def save_merges(merges, path):
    serializable = [[left.decode("latin-1"), right.decode("latin-1")] for left, right in merges]
    with open(path, "w", encoding="utf-8") as f:
        json.dump(serializable, f)
 
 
def load_merges(path):
    with open(path, "r", encoding="utf-8") as f:
        raw = json.load(f)
    return [(left.encode("latin-1"), right.encode("latin-1")) for left, right in raw]
 
 
class ByteTokenizer:
    def __init__(self, vocab, merges, special_tokens=None):
        self.vocab  = vocab
        self.merges = merges
        self.token_to_id = {token: i for i, token in vocab.items()}
        self.merge_ranks = {pair: rank for rank, pair in enumerate(merges)}

        self._cache = {}
        self.special_token = "<|endoftext|>"
        _bytes = self.special_token.encode("utf-8")
        self.special_token_id = self.token_to_id[_bytes]

    @classmethod
    
    @classmethod
    def from_files(cls, vocab_path, merges_path, special_tokens=None):
        vocab = load_vocab(vocab_path)
        merges = load_merges(merges_path)
        return cls(vocab, merges, special_tokens)
 
    def encode(self, text):
        """
        Encode a string into a list of integer token IDs.
        params:
            text: raw input string
        """
        ids = []
        split_pattern = "(" + re.escape(self.special_token) + ")"
        for chunk in re.split(split_pattern, text):
            if not chunk:
                continue
            if chunk == self.special_token:
                ids.append(self.special_token_id)
            else:
                for pretoken in pretokenize(chunk):
                    ids.extend(self._encode_pretoken(pretoken))
        return ids
 
    def encode_iterable(self, iterable) :


        """Memory-efficient streaming encode."""
        for line in iterable:
            yield from self.encode(line)
 
    def decode(self, ids: list[int]):
        """Decode a list of integer token IDs back into a string."""
        text_bytes = b"".join(self.vocab[i] for i in ids)
        return text_bytes.decode("utf-8", errors="replace")
 
    def _apply_merges(self, symbols):
        """
        Greedily apply learned merges to one pre-token, earliest-learned merge first.
        params:
            symbols: list of single-byte bytes objects
        returns:
            list of token bytes
        """
        symbols = list(symbols)
        while len(symbols) > 1:
            best_rank, best_index = None, None
            for i, pair in enumerate(zip(symbols, symbols[1:])):
                rank = self.merge_ranks.get(pair)
                if rank is not None and (best_rank is None or rank < best_rank):
                    best_rank, best_index = rank, i
            if best_index is None:
                break
            symbols[best_index:best_index + 2] = [symbols[best_index] + symbols[best_index + 1]]
        return symbols
 
    def _encode_pretoken(self, pretoken):
        if pretoken not in self._cache:
            safe = [bytes([c]) for c in pretoken.encode("utf-8")]
            tokens = self._apply_merges(safe)
            self._cache[pretoken] = [self.token_to_id[t] for t in tokens]
        return self._cache[pretoken]