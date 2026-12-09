import torch
from torchvision import datasets, transforms

train_set = datasets.CIFAR10(
    root="data", train=True, download=True, transform=transforms.ToTensor()
)

# Stack all 50,000 images into one big tensor
all_images = torch.stack([img for img, _ in train_set])
print("all_images shape:", all_images.shape)

mean = all_images.mean(dim=(0, 2, 3)) #dim=(0, 2, 3) tells mean and std to average over dimensions 0, 2 and 3 (images, rows, columns) and keep dimension 1 (the channels)
std = all_images.std(dim=(0, 2, 3))
print("mean:", mean)
print("std:", std)