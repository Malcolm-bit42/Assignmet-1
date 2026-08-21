
import argparse
import random
import sys
from pathlib import Path
 
import matplotlib.pyplot as plt
 
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.Tokenizer import train_bpe
from src.data import load_corpus
 
 
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-path", type=str, required=True,
                         help="path to the raw training corpus (text file)")
    parser.add_argument("--vocab-sizes", type=int, nargs="+",
                         default=[1000, 2000, 4000, 6000, 8000, 10000, 12000, 14000, 16000])
    parser.add_argument("--special-token", type=str, default="<|endoftext|>")
    parser.add_argument("--sample-docs", type=int, default=15000,
                         help="number of documents to sample for this study")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=str, default="compression_ratio.png")
    args = parser.parse_args()
 
    special_token = args.special_token
 
    Dataset = load_corpus(args.data_path)
 
    docs = [d for d in Dataset.split(special_token) if d.strip()]
    random.seed(args.seed)
    sample = random.sample(docs, min(args.sample_docs, len(docs)))
    sample_text = special_token.join(sample)
 
    results = {}
    for vs in args.vocab_sizes:
        vocab, merges, ratio = train_bpe(sample_text, vs, (special_token,))
        results[vs] = ratio
        print(f"vocab_size={vs:>6}: {ratio:.3f} bytes/token")
 
    vocab_sizes_sorted = sorted(results.keys())
    ratios = [results[vs] for vs in vocab_sizes_sorted]
 
    plt.plot(vocab_sizes_sorted, ratios, marker='o')
    plt.xlabel("Vocabulary size")
    plt.ylabel("Compression ratio (bytes/token)")
    plt.title("BPE compression ratio vs. vocabulary size")
    plt.xscale("linear")
    plt.grid(True, alpha=0.3)
    plt.savefig(args.output, dpi=150)
    print(f"\nSaved plot to {args.output}")
 
 
if __name__ == "__main__":
    main()