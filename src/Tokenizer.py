import contextlib
from pathlib import Path
from dataclasses import asdict
import torch
import math
import torch.nn.functional as F
from config import TransformerConfig, TrainingConfig
from model import TransformerLM, KVCache
from dataset import MemmapDataset, Prefetcher
from utils import set_seed, JSONLLogger
import random
import numpy as np

def get_autocast_context(device_type, use_bf16=True):
    if device_type == "cuda" and torch.cuda.is_available() and use_bf16:
        return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
    else:
        return contextlib.nullcontext()

def build_optimizer(model, lr=3e-4, weight_decay=0.1, betas=(0.9, 0.95), eps=1e-8):
    decay_params = []
    no_decay_params = []
    
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if param.ndim >= 2:
            decay_params.append(param)
        else:
            no_decay_params.append(param)
    
    optimizer_groups = [
        {"params": decay_params, "weight_decay": weight_decay},
        {"params": no_decay_params, "weight_decay": 0.0},
    ]
    
    optimizer = torch.optim.AdamW(
        optimizer_groups,
        lr=lr,
        betas=betas,
        eps=eps,
    )
    
    n_decay = sum(p.numel() for p in decay_params)
    n_no_decay = sum(p.numel() for p in no_decay_params)
    print(f"Decayed parameters:     {len(decay_params):3d} tensors, {n_decay:,} elements")
    print(f"Non-decayed parameters: {len(no_decay_params):3d} tensors, {n_no_decay:,} elements")
    
    return optimizer

def build_scheduler(optimizer, warmup_steps: int, max_steps: int, min_lr_ratio: float = 0.1):
    base_lr = optimizer.param_groups[0]['lr']
    
    warmup_scheduler = torch.optim.lr_scheduler.LinearLR(
        optimizer, start_factor=1e-8, end_factor=1.0, total_iters=warmup_steps
    )
    cosine_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max_steps - warmup_steps, eta_min=base_lr * min_lr_ratio
    )
    
    scheduler = torch.optim.lr_scheduler.SequentialLR(
        optimizer,
        schedulers=[warmup_scheduler, cosine_scheduler],
        milestones=[warmup_steps]
    )
    return scheduler

def save_checkpoint(path: Path, model, optimizer, scheduler, step: int, cfg,
                    train_prefetcher, keep_last_n: int = 3):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "step": step,
        "config": asdict(cfg),
        "torch_rng_state": torch.get_rng_state(),
        "cuda_rng_state": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        "numpy_rng_state": np.random.get_state(),
        "python_rng_state": random.getstate(),
        "data_rng_state": train_prefetcher.state_dict(),
    }, path)
    
    ckpt_dir = path.parent
    ckpts = sorted(ckpt_dir.glob("step_*.pt"), key=lambda p: int(p.stem.split("_")[1]))
    for stale in ckpts[:-keep_last_n]:
        stale.unlink(missing_ok=True)

def load_checkpoint(path: Path, model, optimizer, scheduler, train_prefetcher):
    path = Path(path)
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    
    model.load_state_dict(ckpt["model"])
    optimizer.load_state_dict(ckpt["optimizer"])
    scheduler.load_state_dict(ckpt["scheduler"])
    
    torch.set_rng_state(ckpt["torch_rng_state"])
    if ckpt["cuda_rng_state"] is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(ckpt["cuda_rng_state"])
    np.random.set_state(ckpt["numpy_rng_state"])
    random.setstate(ckpt["python_rng_state"])
    
    train_prefetcher.load_state_dict(ckpt["data_rng_state"])
    
    return ckpt["step"]

@torch.no_grad()
def evaluate(model, val_prefetcher, n_batches, autocast_ctx):
    model.eval()
    total_loss = 0.0
    for _ in range(n_batches):
        x, y = val_prefetcher.next()
        with autocast_ctx:
            logits = model(x)
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), y.view(-1))
        total_loss += loss.item()
    model.train()
    return total_loss / n_batches

def train(model_config: TransformerConfig, training_config: TrainingConfig):
    set_seed(training_config.seed)
    device = "cuda" if (training_config.device == "cuda" and torch.cuda.is_available()) else "cpu"
    
    # Model
    model = TransformerLM(model_config).to(device)
    
    # Optimizer + scheduler
    optimizer = build_optimizer(model, lr=training_config.lr, 
                                weight_decay=training_config.weight_decay,
                                betas=(training_config.beta1, training_config.beta2), 
                                eps=training_config.eps)
    scheduler = build_scheduler(optimizer, training_config.warmup_steps, 
                               training_config.max_steps, training_config.min_lr_ratio)
    
    # Data
    train_dataset = MemmapDataset(training_config.train_data_path, model_config.context_length)
    val_dataset = MemmapDataset(training_config.val_data_path, model_config.context_length)
    
    train_prefetcher = Prefetcher(train_dataset, training_config.batch_size, device, seed=training_config.seed)
    val_prefetcher = Prefetcher(val_dataset, training_config.batch_size, device, seed=12345)
    
    # Logging + mixed precision
    logger = JSONLLogger(training_config.log_path)
    autocast_ctx = get_autocast_context(device, use_bf16=training_config.use_bf16)
    
    # Resume if requested
    start_step = 0
    if training_config.resume is not None:
        start_step = load_checkpoint(training_config.resume, model, optimizer, scheduler, train_prefetcher)
        print(f"Resumed from {training_config.resume} at step {start_step}")
    
    tokens_processed = start_step * training_config.batch_size * model_config.context_length
    ckpt_dir = Path(training_config.checkpoint_dir)
    loss_history = []
    divergence_window = 20
    divegence_multiplier =1
    
    def check_divegence(loss_val, grad_norm_val, history):
        if not (math.isfinite(loss_val) and math.isfinite(grad_norm_val)):
            return True
              
        if len(history) >= divergence_window:
              avg = sum(history[-divergence_window:]) / divergence_window
              if avg > 0 and (loss_val > divegence_multiplier * avg):
                return True
        return False
              
    
    # Main loop
    model.train()
    for step in range(start_step, training_config.max_steps):
        x, y = train_prefetcher.next()
        
        with autocast_ctx:
            logits = model(x)
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), y.view(-1))
        
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=training_config.grad_clip)

        if check_divegence(loss.item(), grad_norm.item(), loss_history):
            print(f"step {step:6d} Diverged: loss={loss.item()}, loss_history")
            logger.log(step=step, tokens_processed=tokens_processed, event="diverged", loss=loss.item(), grad_norm=grad_norm.item())
            break
        optimizer.step()
        scheduler.step()
        
        tokens_processed += training_config.batch_size * model_config.context_length
        
        # Evaluation + logging
        if step % training_config.eval_interval == 0 or step == 1:
            val_loss = evaluate(model, val_prefetcher, training_config.eval_batches, autocast_ctx)
            lr_now = scheduler.get_last_lr()[0]
            
            logger.log(
                step=step,
                tokens_processed=tokens_processed,
                lr=lr_now,
                train_loss=loss.item(),
                val_loss=val_loss,
                grad_norm=grad_norm.item(),
            )
            print(f"step {step:6d}  train_loss={loss.item():.4f}  val_loss={val_loss:.4f}  "
                  f"grad_norm={grad_norm.item():.4f}  lr={lr_now:.2e}")
        
        # Checkpointing
        if step % training_config.checkpoint_interval == 0 and step > 0:
            save_checkpoint(ckpt_dir / f"step_{step}.pt", model, optimizer, scheduler,
                           step, training_config, train_prefetcher)
    else:
        save_checkpoint(ckpt_dir / f"step_{training_config.max_steps}.pt", model, optimizer, scheduler,
                   training_config.max_steps, training_config, train_prefetcher)
        print("Training complete.")