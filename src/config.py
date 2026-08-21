# config.py
from dataclasses import dataclass
from pathlib import Path
@dataclass
class TransformerConfig:
    vocab_size: int = 4000
    context_length: int = 256 
    n_layers: int = 4
    d_model: int = 512
    n_heads: int = 8
    d_ff: int = 1344
    rope_theta: float = 10000.0
    use_qk_norm: bool = True
    use_rmsnorm: bool = True
    use_rope: bool = True
    ffn_type: str = "swiglu"
    relu_d_ff: int = 2048

@dataclass
class TrainingConfig:
    batch_size: int = 32
    max_steps: int = 5000
    warmup_steps: int = 200
    min_lr_ratio: float = 0.1
    grad_clip: float = 1.0
    weight_decay: float = 0.1
    beta1: float = 0.9
    beta2: float = 0.95
    eps: float = 1e-8
    use_bf16: bool = True
    
    
    lr: float = 3e-4
    seed: int = 42
    device: str = "cuda"
    eval_interval: int = 100
    eval_batches: int = 20
    checkpoint_interval: int = 500
    train_data_path: str = "tokenizer_1/train_tokens.npy"
    val_data_path: str = "tokenizer_1/validation_tokens.npy"
    checkpoint_dir: str = "checkpoints"
    log_path: str = "logs/training.json"
    resume: Path | None = None