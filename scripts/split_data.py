from collections import Counter

import torch
from torch.utils.data import random_split
from torchvision import datasets, transforms

full_train = datasets.CIFAR10(
    root="data", train=True, download=True, transform=transforms.ToTensor()
)

generator = torch.Generator().manual_seed(42)
train_set, val_set = random_split(full_train, [45000, 5000], generator=generator)

print("train size:", len(train_set))
print("val size:", len(val_set))
print("type:", type(train_set))
print("first 5 val indices:", val_set.indices[:5])

val_labels = [full_train.targets[i] for i in val_set.indices]
print("val class counts:", sorted(Counter(val_labels).items()))