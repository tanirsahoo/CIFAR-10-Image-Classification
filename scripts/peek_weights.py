import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.nn as nn

from src.data import get_dataloaders
from src.models import MLP
from src.utils import get_device, set_seed

set_seed(42)
device = get_device()
train_loader, _, _ = get_dataloaders(batch_size=128)

model = MLP().to(device)
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.SGD(model.parameters(), lr=0.05)

layer = model.net[1]                       # the first Linear layer
print("weights before:", layer.weight[0, :3].detach().cpu().clone())

images, labels = next(iter(train_loader))
images, labels = images.to(device), labels.to(device)

optimizer.zero_grad()
loss = criterion(model(images), labels)
loss.backward()
print("gradient:      ", layer.weight.grad[0, :3].cpu().clone())
optimizer.step()

print("weights after: ", layer.weight[0, :3].detach().cpu().clone())