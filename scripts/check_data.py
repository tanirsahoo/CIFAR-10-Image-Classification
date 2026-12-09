import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.data import get_dataloaders

train_loader, val_loader, test_loader = get_dataloaders()
print("batches:", len(train_loader), len(val_loader), len(test_loader))

images, labels = next(iter(train_loader))
print("images:", images.shape, "labels:", labels.shape)
print("batch mean per channel:", images.mean(dim=(0, 2, 3)))
print("batch std per channel:", images.std(dim=(0, 2, 3)))