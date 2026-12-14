import sys, os, time
import torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from torchvision import models

from src.utils import get_device

device = get_device()
model = models.resnet18(weights=None, num_classes=10).to(device)
criterion = torch.nn.CrossEntropyLoss()
opt = torch.optim.SGD(model.parameters(), lr=0.01)


def sync():
    if str(device).startswith("mps"):
        torch.mps.synchronize()


for size in [32, 64, 128, 224]:
    x = torch.randn(64, 3, size, size, device=device)
    y = torch.randint(0, 10, (64,), device=device)
    for step in range(4):
        if step == 1:                 # step 0 is warm-up, not timed
            sync()
            t0 = time.time()
        opt.zero_grad()
        loss = criterion(model(x), y)
        loss.backward()
        opt.step()
    sync()
    per_batch = (time.time() - t0) / 3
    print(f"{size}x{size}: {per_batch:.3f} s/batch -> about {per_batch * 704:.0f} s per epoch")