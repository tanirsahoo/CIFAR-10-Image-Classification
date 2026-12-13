import json
import matplotlib.pyplot as plt

RUNS = [
    ("baseline", "experiments/cnn_baseline_fit.json", "tab:blue"),
    ("augmentation", "experiments/cnn_aug.json", "tab:orange"),
]

fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
for name, path, color in RUNS:
    with open(path) as f:
        h = json.load(f)
    epochs = range(1, len(h["val_loss"]) + 1)
    axes[0].plot(epochs, h["train_loss"], "--", color=color, label=f"{name} train")
    axes[0].plot(epochs, h["val_loss"], "-", color=color, label=f"{name} val")
    axes[1].plot(epochs, h["train_acc"], "--", color=color, label=f"{name} train")
    axes[1].plot(epochs, h["val_acc"], "-", color=color, label=f"{name} val")
    for ax in axes:
        ax.axvline(h["best_epoch"], color=color, alpha=0.3)

axes[0].set_title("Loss")
axes[1].set_title("Accuracy")
for ax in axes:
    ax.set_xlabel("epoch")
    ax.grid(alpha=0.3)
    ax.legend()

plt.tight_layout()
plt.savefig("experiments/compare_runs.png", dpi=150)
print("saved experiments/compare_runs.png")