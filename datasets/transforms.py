from __future__ import annotations

from typing import Dict

from torchvision import transforms as T


def build_transforms(image_size: int = 224) -> Dict[str, T.Compose]:
    """Create train/validation/test transform pipelines."""
    mean = [0.485, 0.456, 0.406]
    std = [0.229, 0.224, 0.225]

    train_transform = T.Compose(
        [
            T.RandomResizedCrop(image_size),
            T.RandomHorizontalFlip(),
            T.RandomRotation(degrees=10),
            T.RandomAffine(degrees=0, translate=(0.1, 0.1)),
            T.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1, hue=0.05),
            T.ToTensor(),
            T.Normalize(mean=mean, std=std),
        ]
    )

    val_transform = T.Compose(
        [
            T.Resize(int(image_size * 1.1)),
            T.CenterCrop(image_size),
            T.ToTensor(),
            T.Normalize(mean=mean, std=std),
        ]
    )

    test_transform = val_transform

    return {
        "train": train_transform,
        "val": val_transform,
        "test": test_transform,
    }
