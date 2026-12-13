import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

CIFAR10_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR10_STD = (0.2470, 0.2435, 0.2616)


def get_dataloaders(batch_size=128, val_size=5000, seed=42, root="data", augment=False):
    normalize = transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD)
    eval_tf = transforms.Compose([transforms.ToTensor(), normalize])
    if augment:
        train_tf = transforms.Compose([
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            normalize,
        ])
    else:
        train_tf = eval_tf

    train_full = datasets.CIFAR10(root, train=True, download=True, transform=train_tf)
    val_full = datasets.CIFAR10(root, train=True, download=True, transform=eval_tf)
    test_set = datasets.CIFAR10(root, train=False, download=True, transform=eval_tf)

    n_train = len(train_full) - val_size
    split_gen = torch.Generator().manual_seed(seed)
    perm = torch.randperm(len(train_full), generator=split_gen).tolist()
    train_idx, val_idx = perm[:n_train], perm[n_train:]

    train_set = Subset(train_full, train_idx)
    val_set = Subset(val_full, val_idx)

    shuffle_gen = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True, generator=shuffle_gen)
    val_loader = DataLoader(val_set, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_set, batch_size=batch_size, shuffle=False)
    return train_loader, val_loader, test_loader