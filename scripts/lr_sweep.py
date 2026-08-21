import sys
from config import TransformerConfig, TrainingConfig
from train import train
 
learning_rates = [1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2]
 
for lr in learning_rates:
 
    model_config = TransformerConfig(
        vocab_size=4000,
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
        max_steps=1500,
        warmup_steps=500,
        min_lr_ratio=0.1,
        grad_clip=1.0,
        weight_decay=0.1,
        beta1=0.9,
        beta2=0.95,
        eps=1e-8,
        lr=lr,
        seed=42,
        device="cuda",
        eval_interval=100,
        eval_batches=100,
        checkpoint_interval=200,
        #tokens using tokenizer 1, vocab size = 4000
        train_data_path="/kaggle/input/datasets/zwivhuyaravhulahani/amathuba/train_tokens.npy",
        val_data_path="/kaggle/input/datasets/zwivhuyaravhulahani/amathuba/valid_tokens.npy",
        checkpoint_dir=f"/kaggle/working/lr_{lr}",
        log_path=f"/kaggle/working/lr_{lr}.json",
        resume=None,
        )
 
    print(f"Running lr={lr}")
    train(model_config, training_config)