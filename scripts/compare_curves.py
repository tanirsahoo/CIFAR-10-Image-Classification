import json
import matplotlib.pyplot as plt

with open("experiments/mlp_baseline.json") as f:
    mlp = json.load(f)
with open("experiments/cnn_baseline.json") as f:
    cnn = json.load(f)

epochs = range(1, len(cnn["val_loss"]) + 1)

fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

for ax, key, title in [(axes[0], "loss", "Loss"), (axes[1], "acc", "Accuracy")]:
    ax.plot(epochs, mlp[f"train_{key}"], "--", color="tab:blue", label="MLP train")
    ax.plot(epochs, mlp[f"val_{key}"], "-", color="tab:blue", label="MLP val")
    ax.plot(epochs, cnn[f"train_{key}"], "--", color="tab:orange", label="CNN train")
    ax.plot(epochs, cnn[f"val_{key}"], "-", color="tab:orange", label="CNN val")
    ax.set_xlabel("epoch")
    ax.set_title(title)
    ax.grid(alpha=0.3)
    ax.legend()

plt.tight_layout()
plt.savefig("experiments/mlp_vs_cnn.png", dpi=150)
print("saved experiments/mlp_vs_cnn.png")