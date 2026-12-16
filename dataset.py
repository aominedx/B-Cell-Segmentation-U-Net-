import os
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
import albumentations as A
from albumentations.pytorch import ToTensorV2

from config import TRAIN_IMG, TRAIN_MSK, TEST_IMG, TEST_MSK, IMG_SIZE


def get_train_transform():
    return A.Compose([
        A.Resize(*IMG_SIZE),
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.5),
        A.Rotate(limit=15, p=0.3),
        A.RandomBrightnessContrast(p=0.5),
        A.GaussNoise(p=0.3),
        A.Normalize(mean=[0.485, 0.456, 0.406],
                    std=[0.229, 0.224, 0.225]),
        ToTensorV2(),
    ])


def get_val_transform():
    return A.Compose([
        A.Resize(*IMG_SIZE),
        A.Normalize(mean=[0.485, 0.456, 0.406],
                    std=[0.229, 0.224, 0.225]),
        ToTensorV2(),
    ])


class BCellDataset(Dataset):
    def __init__(self, img_dir, mask_dir, transform=None):
        self.img_dir = Path(img_dir)
        self.mask_dir = Path(mask_dir)
        self.transform = transform

        self.images = sorted([
            p for p in self.img_dir.iterdir()
            if p.suffix.lower() in (".jpg", ".jpeg", ".png")
        ])

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        img_path = self.images[idx]
        img = np.array(Image.open(img_path).convert("RGB"))

        mask_path = None
        for ext in (".png", ".jpg", ".jpeg", ".PNG", ".JPG"):
            candidate = self.mask_dir / f"{img_path.stem}{ext}"
            if candidate.exists():
                mask_path = candidate
                break

        if mask_path is None:
            mask = np.zeros((img.shape[0], img.shape[1]), dtype=np.uint8)
        else:
            mask = np.array(Image.open(mask_path).convert("L"))
            mask = (mask > 127).astype(np.uint8)

        if self.transform:
            transformed = self.transform(image=img, mask=mask)
            img = transformed["image"]
            mask = transformed["mask"].unsqueeze(0).float()

        return img, mask


def get_train_dataset():
    return BCellDataset(TRAIN_IMG, TRAIN_MSK, transform=get_train_transform())


def get_val_dataset():
    return BCellDataset(TEST_IMG, TEST_MSK, transform=get_val_transform())