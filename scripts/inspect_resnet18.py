from torchvision import models

model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
print(model)
print("total params:", sum(p.numel() for p in model.parameters()))
print("fc:", model.fc)