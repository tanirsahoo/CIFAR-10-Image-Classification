import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
from src.models import SimpleCNN

model = SimpleCNN()
x = torch.randn(4, 3, 32, 32)          # a fake batch of 4 images
print("input:", tuple(x.shape))

for layer in model.features:
    x = layer(x)
    print(f"{layer.__class__.__name__:10s} -> {tuple(x.shape)}")

for layer in model.classifier:
    x = layer(x)
    print(f"{layer.__class__.__name__:10s} -> {tuple(x.shape)}")

print()
for name, p in model.named_parameters():
    print(f"{name:22s} {str(tuple(p.shape)):18s} {p.numel():>9,}")
print("total parameters:", f"{sum(p.numel() for p in model.parameters()):,}")