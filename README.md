# Transformer Language Model — Assignment Submission

A from-scratch, decoder-only Transformer language model trained on TinyStories, including a
custom byte-level BPE tokenizer and a configurable training pipeline used to run architecture
and hyperparameter ablations (RMSNorm, RoPE vs. NoPE, SwiGLU vs. ReLU, learning rate, warmup).

## Project structure

| File | Contents |
|---|---|
| `tokenizer.py` | Byte-level BPE tokenizer: training (`train_bpe`), encoding/decoding (`ByteBPETokenizer`), and vocab/merges (de)serialization. |
| `dataset.py` | Data loading: `iter_documents` (memory-safe document streaming), `reservoir_sample` (Algorithm R), `MemmapDataset` (on-disk token array), `Prefetcher` (async batch loading on a CUDA stream). |
| `model.py` | Model architecture: `RMSNorm`, `SwiGLU`, `ReLUFFN`, `RotaryPositionalEmbedding`, `CausalSelfAttention`, `TransformerBlock`, `TransformerLM`, and `KVCache` for generation. |
| `config.py` | `TransformerConfig` and `TrainingConfig` dataclasses — all model/training hyperparameters and architecture switches. |
| `train.py` | Training loop: optimizer/scheduler setup, mixed-precision (bf16 autocast) context, evaluation, checkpointing/resume, divergence detection, and JSONL logging. |
| `utils.py` | `set_seed`, `parameter_breakdown` (embedding / lm_head / non-embedding parameter counts), `JSONLLogger`. |

## Setup

```bash
pip install torch numpy regex
```

Requires a CUDA-capable GPU for bf16 autocast and the CUDA-stream prefetcher; falls back to CPU
(fp32, synchronous data loading) otherwise.

## Data preparation

1. Train the tokenizer on your corpus:

   ```python
   from tokenizer import train_bpe, save_vocab, save_merges, END_OF_TEXT

   with open("train.txt", encoding="utf-8") as f:
       text = f.read()

   vocab, merges, compression_ratio = train_bpe(text, vocab_size=4000, special_tokens=[END_OF_TEXT])
   save_vocab(vocab, "vocab.json")
   save_merges(merges, "merges.json")
   ```

2. Encode your train/validation splits to `uint16` token arrays and save with `np.save` (or
   `.tofile`) — `MemmapDataset` expects a flat `uint16` array on disk.

## Training

```python
from config import TransformerConfig, TrainingConfig
from train import train

model_config = TransformerConfig(
    vocab_size=4000,
    context_length=256,
    n_layers=4,
    d_model=512,
    n_heads=8,
    d_ff=1344,
)

training_config = TrainingConfig(
    batch_size=32,
    max_steps=5000,
    warmup_steps=200,
    lr=3e-4,
    train_data_path="train_tokens.npy",
    val_data_path="validation_tokens.npy",
    checkpoint_dir="checkpoints",
    log_path="logs/training.json",
)

train(model_config, training_config)
```

Each run writes JSONL logs (step, wall-clock time, tokens processed, LR, train/val loss,
pre-clipping gradient norm) to `training_config.log_path`, and periodic checkpoints
(model/optimizer/scheduler state + all RNG states, for exact resume) to `training_config.checkpoint_dir`.

To resume from a checkpoint, set `training_config.resume = Path("checkpoints/step_1000.pt")`.

## Architecture ablations

All ablations are controlled by flags on `TransformerConfig` / `TrainingConfig` — no code
changes are needed to reproduce an experiment, only a different config:

| Flag | Effect |
|---|---|
| `use_rmsnorm: bool` | Toggles RMSNorm on/off (replaced with `nn.Identity()` when `False`) at every norm point: pre-attention, pre-FFN, and final. |
| `use_rope: bool` | Toggles rotary positional embeddings on/off (NoPE when `False`). |
| `use_qk_norm: bool` | Toggles RMSNorm applied to queries/keys before attention. |
| `ffn_type: "swiglu" \| "relu"` | Selects the feed-forward block. `d_ff` sizes the SwiGLU FFN; `relu_d_ff` separately sizes the ReLU FFN so the two can be parameter-matched. |
| `use_bf16: bool` (on `TrainingConfig`) | Toggles bf16 autocast for the forward pass; `False` runs the full step in fp32. |
| `lr`, `warmup_steps` (on `TrainingConfig`) | Learning-rate and warmup sweeps. |

To run an ablation, construct two `TransformerConfig`/`TrainingConfig` pairs that differ only in
the flag under test, and call `train(model_config, training_config)` once per configuration,
each with a **distinct `log_path` and `checkpoint_dir`**.

## Divergence handling

`train.py` monitors training stability at every logged step and halts early if either:
- the loss or gradient norm becomes non-finite (`nan`/`inf`), or
- the loss exceeds a multiple of the recent rolling-average loss (a proxy for a sudden blow-up).

A `"diverged"` event is written to the log at the step divergence is detected, which is useful
for identifying the exact point of failure in unstable configurations (e.g. an aggressive
learning rate with a component like RMSNorm removed).

## Parameter counting

```python
from utils import parameter_breakdown

breakdown = parameter_breakdown(model)
# {"embedding": ..., "lm_head": ..., "non_embedding": ..., "total": ...}
```

Useful for verifying parameter-matched comparisons (e.g. SwiGLU vs. ReLU FFN at equal total
parameter count via `d_ff` / `relu_d_ff`).
