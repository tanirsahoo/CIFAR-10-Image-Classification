import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
from src.models import MLP

model = MLP()
print(model)

x = torch.randn(64, 3, 32, 32)      # a fake batch of 64 "images" of random numbers
out = model(x)
print("output shape:", out.shape)

n_params = sum(p.numel() for p in model.parameters())
print("total parameters:", n_params)