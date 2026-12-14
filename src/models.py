import torch.nn as nn
from torchvision import models as tv_models

class MLP(nn.Module):
    def __init__(self, hidden1=512, hidden2=256, num_classes=10):
        super().__init__()
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(3 * 32 * 32, hidden1),
            nn.ReLU(),
            nn.Linear(hidden1, hidden2),
            nn.ReLU(),
            nn.Linear(hidden2, num_classes),
        )

    def forward(self, x):
        return self.net(x)

class SimpleCNN(nn.Module):
    def __init__(self, num_classes=10, use_bn=False, dropout=0.0):
        super().__init__()

        def block(c_in, c_out):
            layers = [nn.Conv2d(c_in, c_out, kernel_size=3, padding=1)]
            if use_bn:
                layers.append(nn.BatchNorm2d(c_out))
            layers += [nn.ReLU(), nn.MaxPool2d(2)]
            return layers

        self.features = nn.Sequential(*block(3, 32), *block(32, 64))

        head = [nn.Flatten(), nn.Linear(4096, 128), nn.ReLU()]
        if dropout > 0:
            head.append(nn.Dropout(dropout))
        head.append(nn.Linear(128, num_classes))
        self.classifier = nn.Sequential(*head)

    def forward(self, x):
        x = self.features(x)
        return self.classifier(x)


def build_resnet18(pretrained=True, freeze_backbone=False, num_classes=10):
    weights = tv_models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
    model = tv_models.resnet18(weights=weights)
    if freeze_backbone:
        for p in model.parameters():
            p.requires_grad = False          # lock every pretrained number
    model.fc = nn.Linear(model.fc.in_features, num_classes)   # new 10-class head
    return model