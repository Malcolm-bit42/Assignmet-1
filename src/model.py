
# tokenizer.py
import regex as re
import json
from collections import Counter, defaultdict
from typing import Iterator, Optional
END_OF_TEXT = "<|endoftext|>"
PAT = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""

pretoken_re = re.compile(PAT)

def pretokenize(text):
    return re.findall(pretoken_re, text)

def str_to_byte(word):
    """Convert string to bytes tuple"""

    encoded = word.encode("utf-8")
    return tuple(bytes([c]) for c in encoded)

def count_pretokens(text, special_tokens=(END_OF_TEXT,)):
    """Count how often each pre-token occurs in the corpus."""
    counts = Counter()
    split_pattern = "|".join(re.escape(s) for s in special_tokens)
    for document in re.split(split_pattern, text):
        counts.update(pretokenize(document))
    return counts

def count_pairs(word_freqs):
    """Count how often each adjacent pair of symbols occurs."""
    pair_counts = Counter()
    for symbols, freq in word_freqs.items():
        for pair in zip(symbols, symbols[1:]):
            pair_counts[pair] += freq
    return pair_counts

def merge_word(symbols, pair):
    """Replace every occurrence of `pair` in `symbols` with the single merged symbol."""
    merged = []
    i = 0
    while i < len(symbols):
        if i < len(symbols) - 1 and (symbols[i], symbols[i + 1]) == pair:
            merged.append(symbols[i] + symbols[i + 1])
            i += 2
        else:
            merged.append(symbols[i])
            i += 1
    return tuple(merged)

def train_bpe(input_text: str, vocab_size: int, special_tokens: list[str]):
    """Train a byte-level BPE tokenizer (optimized implementation)."""
    # Initial vocabulary: 256 byte values plus special tokens
    vocab = {i: bytes([i]) for i in range(256)}
    for i, token in enumerate(special_tokens):
        vocab[256 + i] = token.encode("utf-8")
    
    next_id = 256 + len(special_tokens)
    num_merges = vocab_size - len(vocab)
    
    pretoken_counts = count_pretokens(input_text)
    
    word_freqs = {}
    for pretoken, freq in pretoken_counts.items():
        symbols = str_to_byte(pretoken)
        word_freqs[pretoken] = [symbols, freq]
    
    total_bytes = sum(len(symbols) * freq for symbols, freq in word_freqs.values())
    total_tokens = total_bytes
    
    pair_counts = defaultdict(int)
    pair_to_pretokens = defaultdict(set)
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



class ByteBPETokenizer:
    """Byte-level BPE tokenizer."""
    
    def __init__(self, vocab, merges, special_tokens=None):
        self.vocab = vocab
        self.merges = merges
        self.token_to_id = {token: i for i, token in vocab.items()}
        self.merge_ranks = {pair: rank for rank, pair in enumerate(merges)}
        self._cache = {}
        
        if special_tokens:
            self.special_token = special_tokens[0] if isinstance(special_tokens, list) else special_tokens
        else:
            self.special_token = END_OF_TEXT
        
        _bytes = self.special_token.encode("utf-8")
        self.special_token_id = self.token_to_id[_bytes]
    
    @classmethod
    def from_files(cls, vocab_path, merges_path, special_tokens=None):
        vocab = load_vocab(vocab_path)
        merges = load_merges(merges_path)
        return cls(vocab, merges, special_tokens)
    
    def encode(self, text):
        """Encode a string into a list of integer token IDs."""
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
    
    def decode(self, ids):
        """Decode a list of integer token IDs back into a string."""
        text_bytes = b"".join(self.vocab[i] for i in ids)
        return text_bytes.decode("utf-8", errors="replace")
    
    def _apply_merges(self, symbols):
        """Greedily apply learned merges to one pre-token."""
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