from torch.utils.data import DataLoader
from torchvision import datasets, transforms

train_set = datasets.CIFAR10(
    root="data", 
    train=True, 
    download=True, 
    transform=transforms.ToTensor()
)
train_loader = DataLoader(train_set, batch_size=64, shuffle=True)

print("number of batches:", len(train_loader))

images, labels = next(iter(train_loader))   # grab just the first batch
print("images shape:", images.shape)
print("labels shape:", labels.shape)
print("labels dtype:", labels.dtype)
print("first 10 labels:", labels[:10])