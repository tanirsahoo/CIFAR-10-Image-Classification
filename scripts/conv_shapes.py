import torch
import torch.nn as nn

x = torch.randn(1, 3, 32, 32)          # one fake image

conv = nn.Conv2d(in_channels=3, out_channels=16, kernel_size=3, padding=1)
pool = nn.MaxPool2d(kernel_size=2)

print("input:", x.shape)
h = conv(x)
print("after conv:", h.shape)
h = torch.relu(h)
h = pool(h)
print("after pool:", h.shape)

print("conv weight shape:", conv.weight.shape)
print("conv bias shape:", conv.bias.shape)
print("conv parameters:", sum(p.numel() for p in conv.parameters()))