import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


import time
import json
import torch
import torch.nn as nn

from src.data import get_dataloaders
from src.models import MLP
from src.train import train_one_epoch, evaluate
from src.utils import get_device, set_seed

set_seed(42)
device = get_device()
print("device:", device)

train_loader, val_loader, _ = get_dataloaders(batch_size=128)

model = MLP().to(device)
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.SGD(model.parameters(), lr=0.05)

history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}

for epoch in range(1, 21):
    start = time.time()
    train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, device)
    val_loss, val_acc = evaluate(model, val_loader, criterion, device)

    history["train_loss"].append(train_loss)
    history["train_acc"].append(train_acc)
    history["val_loss"].append(val_loss)
    history["val_acc"].append(val_acc)

    print(
        f"epoch {epoch:2d} | train loss {train_loss:.4f} acc {train_acc:.4f} | "
        f"val loss {val_loss:.4f} acc {val_acc:.4f} | {time.time() - start:.1f}s"
    )

with open("experiments/mlp_baseline.json", "w") as f:
    json.dump(history, f)