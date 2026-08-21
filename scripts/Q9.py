import json
from config import TransformerConfig, TrainingConfig
from train import train
import matplotlib.pyplot as plt
'''
model_config = TransformerConfig()
 
training_config = TrainingConfig(
        batch_size=32,
        max_steps=201,
        warmup_steps=50,
        min_lr_ratio=0.1,
        grad_clip=1.0,
        weight_decay=0.1,
        beta1=0.9,
        beta2=0.95,
        eps=1e-8,
        lr=3e-3,
        seed=42,
        device="cuda",
        eval_interval=25,
        eval_batches=10,
        checkpoint_interval=2000,
        train_data_path="/teamspace/lightning_storage/Mytokens/train_tokens.npy",
        val_data_path="/teamspace/lightning_storage/Mytokens/valid_tokens.npy",
        checkpoint_dir="q9_1",
        log_path="q9_1.json",
        )
#train(model_config, training_config)
#Using the q9_1.json


training_config_ = TrainingConfig(
        batch_size=32,
        max_steps=201,
        warmup_steps=1,
        min_lr_ratio=0.1,
        grad_clip=1.0,
        weight_decay=0.1,
        beta1=0.9,
        beta2=0.95,
        eps=1e-8,
        lr=3e-3,
        seed=42,
        device="cuda",
        eval_interval=25,
        eval_batches=10,
        checkpoint_interval=2000,
        train_data_path="/teamspace/lightning_storage/Mytokens/train_tokens.npy",
        val_data_path="/teamspace/lightning_storage/Mytokens/valid_tokens.npy",
        checkpoint_dir="q9_nowarm",
        log_path="q9_nowarm.json",
        )
#train(model_config, training_config_)

'''
"""
results = {}
logs = [('tomy/q9_1.json', "warmup"), ('tomy/q9_nowarm.json', "no warmup")]
    
steps, val_losses = [], []
for lp, label in logs:
    with  open(lp) as f:
        for line in f:
            row = json.loads(line)
            if "val_loss" in row:
                steps.append(row["step"])
                val_losses.append(row["val_loss"])
    results[label] = {"steps":steps, "val_losses": val_losses}
"""


"""
fig, ax = plt.subplots(figsize=(10, 6))
for label, data in results.items():
    ax.plot(data["steps"], data["val_losses"], label=label, linewidth=2)

ax.set(xlabel="Steps", ylabel="Validation Loss", 
       title="Validation Loss: Warmup vs No Warmup")
ax.legend()
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("figure.png", dpi=300, bbox_inches = "tight")
plt.show()
"""
import json
import matplotlib.pyplot as plt

steps = []
val_losses = []

with open("tomy/q9_nowarm.json", "r") as f:
    
    for line in f:
        line = line.strip()

        # Skip empty lines
        if not line:
            continue

        data = json.loads(line)

        steps.append(data["step"])
        val_losses.append(data["val_loss"])

# Plot
plt.plot(steps, val_losses, marker="o")

plt.xlabel("Step")
plt.ylabel("Validation Loss")
plt.title("Validation Loss vs Training Step")

plt.grid(True)
plt.savefig("plotty.png")