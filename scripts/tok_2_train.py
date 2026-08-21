from config import TrainingConfig, TransformerConfig
from train import train
import sys


model_config = TransformerConfig(
        vocab_size=1000,
        context_length=256,
        n_layers=4,
        d_model=512,
        n_heads=8,
        d_ff=1344,
        use_qk_norm=True,
        use_rmsnorm=True,
        use_rope=True,
        ffn_type="swiglu",
    )
 
training_config = TrainingConfig(
        batch_size=32,
        max_steps=5000,
        warmup_steps=200,
        min_lr_ratio=0.1,
        grad_clip=1.0,
        weight_decay=0.1,
        beta1=0.9,
        beta2=0.95,
        eps=1e-8,
        lr=3e-3,
        seed=42,
        device="cuda",
        eval_interval=100,
        eval_batches=100,
        checkpoint_interval=200,
        train_data_path="train_token_1000.npy",
        val_data_path="val_tokens_1000_.npy",
        checkpoint_dir="vs_1000",
        log_path="vs_1000.json",
        resume=None,
        )
train(model_config, training_config)

