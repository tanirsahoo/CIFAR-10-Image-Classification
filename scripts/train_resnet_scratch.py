import sys
import os

import torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import json

from torch import nn, optim

from src.utils import get_device, set_seed
from src.data import get_dataloaders
from src.models import build_resnet18
from src.train import fit, evaluate

SIZE = int(sys.argv[1])
LR = float(sys.argv[2])
EPOCHS = 15
TAG = f"resnet18_scratch_{SIZE}_lr{LR}"

set_seed(42)
device = get_device()
train_loader, val_loader, test_loader = get_dataloaders(
    batch_size=128, augment=True, image_size=SIZE, imagenet_norm=True)

model = build_resnet18(pretrained=False, freeze_backbone=False).to(device)
print("trainable parameters:", sum(p.numel() for p in model.parameters() if p.requires_grad))

criterion = nn.CrossEntropyLoss()
optimizer = optim.SGD(model.parameters(), lr=LR, weight_decay=5e-4)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)

history = fit(model, train_loader, val_loader, criterion, optimizer, device,
              epochs=EPOCHS, patience=5,
              ckpt_path=f"checkpoints/{TAG}_best.pt",
              scheduler=scheduler)

val_loss, val_acc = evaluate(model, val_loader, criterion, device)
print(f"{TAG} | loaded best model (epoch {history['best_epoch']}): val loss {val_loss:.4f} acc {val_acc:.4f}")

with open(f"experiments/{TAG}.json", "w") as f:
    json.dump(history, f)