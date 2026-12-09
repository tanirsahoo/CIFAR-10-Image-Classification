import matplotlib.pyplot as plt
from torchvision import datasets, transforms

train_set = datasets.CIFAR10(
    root="data", 
    train=True, 
    download=True, 
    transform=transforms.ToTensor()
)

img, label = train_set[0]
print("original shape:", img.shape)
print("after permute:", img.permute(1, 2, 0).shape)

plt.imshow(img.permute(1, 2, 0))
plt.title(train_set.classes[label])
plt.axis("off")
plt.savefig("experiments/sample_0.png")