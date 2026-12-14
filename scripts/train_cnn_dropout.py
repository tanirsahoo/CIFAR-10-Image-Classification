import sys
import os

import torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import json

from torch import nn, optim

from src.utils import get_device, set_seed
from src.data import get_dataloaders
from src.models import SimpleCNN
from src.train import fit, evaluate

SEED = int(sys.argv[1]) if len(sys.argv) > 1 else 42
set_seed(SEED)
device = get_device()
train_loader, val_loader, test_loader = get_dataloaders(batch_size=128, augment=True)

model = SimpleCNN(use_bn=True, dropout=0.5).to(device)
criterion = nn.CrossEntropyLoss()
optimizer = optim.SGD(model.parameters(), lr=0.05, weight_decay=5e-4)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=40)

history = fit(model, train_loader, val_loader, criterion, optimizer, device,
              epochs=40, patience=7,
              ckpt_path=f"checkpoints/cnn_aug_bn_cos_wd_do5_s{SEED}_best.pt",
              scheduler=scheduler)

val_loss, val_acc = evaluate(model, val_loader, criterion, device)
print(f"seed {SEED} | loaded best model (epoch {history['best_epoch']}): val loss {val_loss:.4f} acc {val_acc:.4f}")

with open(f"experiments/cnn_aug_bn_cos_wd_do5_s{SEED}.json", "w") as f:
    json.dump(history, f)