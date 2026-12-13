import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import json

from torch import nn, optim

from src.utils import get_device, set_seed
from src.data import get_dataloaders
from src.models import SimpleCNN
from src.train import fit, evaluate

set_seed(42)
device = get_device()
train_loader, val_loader, test_loader = get_dataloaders(batch_size=128, augment=False)

model = SimpleCNN().to(device)
criterion = nn.CrossEntropyLoss()
optimizer = optim.SGD(model.parameters(), lr=0.05)

history = fit(model, train_loader, val_loader, criterion, optimizer, device,
              epochs=20, patience=None, ckpt_path="checkpoints/cnn_baseline_best.pt")

val_loss, val_acc = evaluate(model, val_loader, criterion, device)
print(f"loaded best model (epoch {history['best_epoch']}): val loss {val_loss:.4f} acc {val_acc:.4f}")

with open("experiments/cnn_baseline_fit.json", "w") as f:
    json.dump(history, f)