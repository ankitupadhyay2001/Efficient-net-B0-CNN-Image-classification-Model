from __future__ import annotations

import random
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from PIL import Image, ImageFile, UnidentifiedImageError
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset, Subset, WeightedRandomSampler
from torchvision import transforms as T

ImageFile.LOAD_TRUNCATED_IMAGES = True

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tif", ".tiff"}
CORRUPT_IMAGES_CACHE = Path(__file__).resolve().parent.parent / ".cache" / "corrupt_images.txt"


def _load_corrupt_image_paths() -> set[Path]:
    if not CORRUPT_IMAGES_CACHE.exists():
        return set()
    corrupt_paths = set()
    for line in CORRUPT_IMAGES_CACHE.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if stripped:
            corrupt_paths.add(Path(stripped))
    return corrupt_paths


def _is_valid_image(image_path: Path) -> bool:
    try:
        with Image.open(image_path) as image:
            image.load()
            image.convert("RGB")
        return True
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError):
        return False


class SlotScreenshotDataset(Dataset):
    """Dataset that scans the slot screenshot tree and maps labels to indices."""

    def __init__(
        self,
        root: str | Path,
        classes: Sequence[str],
        transform: Optional[T.Compose] = None,
        validate_images: bool = False,
    ) -> None:
        self.root = Path(root)
        self.classes = list(classes)
        self.class_to_idx = {name: idx for idx, name in enumerate(self.classes)}
        self.transform = transform or T.Compose([])
        self.samples, self.skipped_files = self._discover_samples(validate_images=validate_images)
        if self.skipped_files:
            print(f"Skipped {len(self.skipped_files)} corrupt image(s) listed in {CORRUPT_IMAGES_CACHE.name}.")

    def _discover_samples(self, validate_images: bool) -> Tuple[List[Tuple[Path, int]], List[Path]]:
        if not self.root.exists():
            raise FileNotFoundError(f"Dataset root does not exist: {self.root}")

        corrupt_paths = _load_corrupt_image_paths()
        samples: List[Tuple[Path, int]] = []
        skipped: List[Path] = []
        for mode_dir in self.root.rglob("*"):
            if not mode_dir.is_dir() or mode_dir.name not in {"normal", "free_spins"}:
                continue
            for class_dir in mode_dir.iterdir():
                if not class_dir.is_dir() or class_dir.name not in self.class_to_idx:
                    continue
                label_idx = self.class_to_idx[class_dir.name]
                for image_path in class_dir.rglob("*"):
                    if not image_path.is_file() or image_path.suffix.lower() not in IMAGE_EXTENSIONS:
                        continue
                    if image_path in corrupt_paths:
                        skipped.append(image_path)
                        continue
                    if validate_images and not _is_valid_image(image_path):
                        skipped.append(image_path)
                        continue
                    samples.append((image_path, label_idx))

        if not samples:
            raise ValueError(
                f"No image files were found under {self.root}. "
                "Ensure the dataset structure uses normal/free_spins and blocked/settled/spinning folders."
            )

        return samples, skipped

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        label = self.samples[idx][1]
        candidate_indices = [sample_idx for sample_idx, (_, sample_label) in enumerate(self.samples) if sample_label == label]
        if idx in candidate_indices:
            candidate_indices.remove(idx)
            candidate_indices.insert(0, idx)
        else:
            candidate_indices.insert(0, idx)

        max_attempts = min(32, len(candidate_indices))
        for sample_idx in candidate_indices[:max_attempts]:
            image_path, sample_label = self.samples[sample_idx]
            try:
                return self._load_sample(image_path, sample_label)
            except (UnidentifiedImageError, OSError, SyntaxError, ValueError):
                continue

        for _ in range(max_attempts):
            sample_idx = random.choice(candidate_indices)
            image_path, sample_label = self.samples[sample_idx]
            try:
                return self._load_sample(image_path, sample_label)
            except (UnidentifiedImageError, OSError, SyntaxError, ValueError):
                continue

        raise RuntimeError(f"Could not load a readable image for class index {label}.")

    def _load_sample(self, image_path: Path, label: int) -> Tuple[torch.Tensor, int]:
        with Image.open(image_path) as image:
            image = image.convert("RGB")
        if self.transform is not None:
            image = self.transform(image)
        return image, label


def build_splits(
    dataset_root: str | Path,
    classes: Sequence[str],
    val_split: float = 0.1,
    test_split: float = 0.1,
    seed: int = 42,
) -> Tuple[Subset, Subset, Subset]:
    """Split the discovered dataset into train/validation/test subsets stratified by label."""
    dataset = SlotScreenshotDataset(root=dataset_root, classes=classes)
    labels = [label for _, label in dataset.samples]

    if len(np.unique(labels)) < 2:
        raise ValueError("At least two classes are required for stratified splitting.")

    if val_split + test_split >= 1.0:
        raise ValueError("Validation and test split combined must be less than 1.0.")

    class_counts = np.bincount(labels)
    if np.min(class_counts) < 3:
        raise ValueError(
            "Each class must contain at least three samples to create stratified train/validation/test splits."
        )

    train_idx, temp_idx = train_test_split(
        np.arange(len(dataset)),
        test_size=(val_split + test_split),
        stratify=labels,
        random_state=seed,
    )

    remaining_labels = [labels[idx] for idx in temp_idx]
    val_size = val_split / (val_split + test_split)
    val_idx, test_idx = train_test_split(
        temp_idx,
        test_size=1.0 - val_size,
        stratify=remaining_labels,
        random_state=seed,
    )

    return (
        Subset(dataset, train_idx),
        Subset(dataset, val_idx),
        Subset(dataset, test_idx),
    )


def build_dataloaders(
    dataset_root: str | Path,
    classes: Sequence[str],
    batch_size: int,
    num_workers: int,
    image_size: int,
    val_split: float,
    test_split: float,
    seed: int,
    use_weighted_sampler: bool = False,
) -> Tuple[DataLoader, DataLoader, DataLoader, Optional[WeightedRandomSampler], Dict[str, T.Compose]]:
    """Create train, validation, and test dataloaders."""
    from datasets.transforms import build_transforms

    transforms = build_transforms(image_size=image_size)
    train_dataset, val_dataset, test_dataset = build_splits(
        dataset_root=dataset_root,
        classes=classes,
        val_split=val_split,
        test_split=test_split,
        seed=seed,
    )

    train_dataset.dataset.transform = transforms["train"]
    val_dataset.dataset.transform = transforms["val"]
    test_dataset.dataset.transform = transforms["test"]

    sampler: Optional[WeightedRandomSampler] = None
    if use_weighted_sampler:
        labels = [train_dataset.dataset.samples[idx][1] for idx in train_dataset.indices]
        class_counts = np.bincount(labels, minlength=len(classes))
        class_weights = 1.0 / np.maximum(class_counts, 1)
        sample_weights = np.array([class_weights[label] for label in labels], dtype=np.float32)
        sampler = WeightedRandomSampler(sample_weights, num_samples=len(sample_weights), replacement=True)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=sampler is None,
        sampler=sampler,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=num_workers > 0,
        drop_last=True,
        prefetch_factor=2 if num_workers > 0 else None,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=num_workers > 0,
        prefetch_factor=2 if num_workers > 0 else None,
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=num_workers > 0,
        prefetch_factor=2 if num_workers > 0 else None,
    )

    return train_loader, val_loader, test_loader, sampler, transforms
