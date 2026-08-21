import time
from copy import deepcopy
from config import TransformerConfig, TrainingConfig
from train import train

model_config = TransformerConfig()         
base_training_config = TrainingConfig(                                      
    max_steps=210,
    eval_interval=10_000,                       # effectively disable eval
    checkpoint_interval=10_000,                # effectively disable checkpointing
    train_data_path="/teamspace/lightning_storage/Mytokens/train_tokens.npy",
    val_data_path="/teamspace/lightning_storage/Mytokens/valid_tokens.npy",
    checkpoint_dir= "tmr",
    log_path="dtype_compr.josn",
)

for use_bf16 in (False, True):
    cfg = deepcopy(base_training_config)
    cfg.use_bf16 = use_bf16
    start = time.time()
    train(model_config, cfg)
    elapsed = time.time() - start
    label = "bf16" if use_bf16 else "fp32"
    print(f"[{label}] mean step time: {elapsed/cfg.max_steps*1000:.2f} ms")