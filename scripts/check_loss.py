import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from src.models import MLP

torch.manual_seed(0)

train_set = datasets.CIFAR10(
    root="data", 
    train=True,
    download=True, 
    transform=transforms.ToTensor()
)
loader = DataLoader(train_set, batch_size=64, shuffle=True)
images, labels = next(iter(loader))

model = MLP()
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.SGD(model.parameters(), lr=0.01)

# forward pass and loss, before any update
logits = model(images)
loss = criterion(logits, labels)
print("loss before step:", loss.item())

# one update step
optimizer.zero_grad()
loss.backward()
optimizer.step()

# same batch again
loss_after = criterion(model(images), labels)
print("loss after one step:", loss_after.item())