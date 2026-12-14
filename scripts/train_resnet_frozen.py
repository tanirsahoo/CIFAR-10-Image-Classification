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

SIZE = int(sys.argv[1]) if len(sys.argv) > 1 else 64
EPOCHS = 15

set_seed(42)
device = get_device()
train_loader, val_loader, test_loader = get_dataloaders(
    batch_size=128, augment=True, image_size=SIZE, imagenet_norm=True)

model = build_resnet18(pretrained=True, freeze_backbone=True).to(device)
trainable = [p for p in model.parameters() if p.requires_grad]
print("trainable parameters:", sum(p.numel() for p in trainable))

criterion = nn.CrossEntropyLoss()
optimizer = optim.SGD(trainable, lr=0.05, weight_decay=5e-4)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)

history = fit(model, train_loader, val_loader, criterion, optimizer, device,
              epochs=EPOCHS, patience=5,
              ckpt_path=f"checkpoints/resnet18_frozen_{SIZE}_best.pt",
              scheduler=scheduler)

val_loss, val_acc = evaluate(model, val_loader, criterion, device)
print(f"size {SIZE} | loaded best model (epoch {history['best_epoch']}): val loss {val_loss:.4f} acc {val_acc:.4f}")

with open(f"experiments/resnet18_frozen_{SIZE}.json", "w") as f:
    json.dump(history, f)