from torchvision import datasets, transforms

train_set = datasets.CIFAR10(
    root="data",              # download into a folder called data/
    train=True,               # True = the training part of CIFAR-10
    download=True,
    transform=transforms.ToTensor(),
)

print("number of samples:", len(train_set))

img, label = train_set[0]
print("image type:", type(img))
print("image shape:", img.shape)
print("image dtype:", img.dtype)
print("min / max pixel value:", img.min().item(), img.max().item())
print("label:", label)
print("class names:", train_set.classes)