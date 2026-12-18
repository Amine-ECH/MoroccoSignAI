"""PyTorch Dataset and DataLoader utilities for MoroccoSign AI."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Callable

import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_IMG_SIZE = 96


def build_transforms(
    img_size: int = DEFAULT_IMG_SIZE,
    mean: tuple[float, float, float] = (0.485, 0.456, 0.406),
    std: tuple[float, float, float] = (0.229, 0.224, 0.225),
    train: bool = False,
) -> transforms.Compose:
    """Create deterministic eval transforms or domain-safe training augmentations.

    Horizontal flipping is intentionally omitted because directional and curve
    signs (e.g., curve-left vs curve-right, one-way-left vs one-way-right)
    change legal meaning when mirrored.
    """
    if train:
        return transforms.Compose(
            [
                transforms.Resize((img_size, img_size)),
                transforms.RandomAffine(
                    degrees=12,
                    translate=(0.06, 0.06),
                    scale=(0.90, 1.10),
                    shear=4,
                ),
                transforms.RandomPerspective(distortion_scale=0.10, p=0.20),
                transforms.ColorJitter(
                    brightness=0.25,
                    contrast=0.25,
                    saturation=0.20,
                    hue=0.03,
                ),
                transforms.ToTensor(),
                transforms.Normalize(mean=mean, std=std),
            ]
        )
    return transforms.Compose(
        [
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ]
    )


class TrafficSignDataset(Dataset):
    """Dataset backed by preprocessed metadata CSV and cropped sign images."""

    def __init__(
        self,
        df: pd.DataFrame,
        images_root: Path,
        transform: Callable | None = None,
        preload_size: int | None = None,
    ) -> None:
        self.df = df.reset_index(drop=True)
        self.images_root = Path(images_root)
        self.transform = transform
        self.labels = self.df["label_id"].astype(int).tolist()
        self.preloaded_images: list[Image.Image] | None = None
        if preload_size is not None:
            imgs: list[Image.Image] = []
            for rel in self.df["processed_relpath"]:
                with Image.open(self.images_root / str(rel)) as im:
                    rgb = im.convert("RGB")
                    if rgb.size != (preload_size, preload_size):
                        rgb = rgb.resize((preload_size, preload_size), Image.Resampling.BILINEAR)
                    imgs.append(rgb.copy())
            self.preloaded_images = imgs

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        if self.preloaded_images is not None:
            img = self.preloaded_images[idx]
        else:
            img_path = self.images_root / str(self.df.iloc[idx]["processed_relpath"])
            with Image.open(img_path) as im:
                img = im.convert("RGB")
        if self.transform is not None:
            img = self.transform(img)
        return img, self.labels[idx]


def load_normalization_stats(stats_path: Path) -> tuple[tuple[float, ...], tuple[float, ...], int]:
    """Load training-split normalization mean/std and image size."""
    payload = json.loads(Path(stats_path).read_text(encoding="utf-8"))
    mean = tuple(float(v) for v in payload["channel_mean"])
    std = tuple(float(v) for v in payload["channel_std"])
    img_size = int(payload.get("img_size", DEFAULT_IMG_SIZE))
    return mean, std, img_size


def create_dataloaders(
    metadata_csv: Path,
    processed_root: Path,
    stats_path: Path,
    batch_size: int = 64,
    num_workers: int = 0,
    img_size_override: int | None = None,
    preload: bool = True,
) -> tuple[DataLoader, DataLoader, DataLoader, pd.DataFrame]:
    """Build train, validation, and test DataLoaders from processed splits."""
    df = pd.read_csv(metadata_csv)
    mean, std, img_size = load_normalization_stats(stats_path)
    if img_size_override is not None:
        img_size = int(img_size_override)

    train_df = df[df["split"] == "train"].copy()
    val_df = df[df["split"] == "val"].copy()
    test_df = df[df["split"] == "test"].copy()

    preload_sz = img_size if preload else None
    train_ds = TrafficSignDataset(
        train_df,
        processed_root,
        transform=build_transforms(img_size=img_size, mean=mean, std=std, train=True),
        preload_size=preload_sz,
    )
    val_ds = TrafficSignDataset(
        val_df,
        processed_root,
        transform=build_transforms(img_size=img_size, mean=mean, std=std, train=False),
        preload_size=preload_sz,
    )
    test_ds = TrafficSignDataset(
        test_df,
        processed_root,
        transform=build_transforms(img_size=img_size, mean=mean, std=std, train=False),
        preload_size=preload_sz,
    )

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    return train_loader, val_loader, test_loader, df
