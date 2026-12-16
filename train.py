import random
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from config import (EPOCHS, BATCH_SIZE, LR, DEVICE, SEED, BEST_CKPT)
from dataset import get_train_dataset, get_val_dataset
from model import build_model


def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def dice_loss(pred, target, eps=1e-6):
    pred = torch.sigmoid(pred)
    intersection = (pred * target).sum(dim=(2, 3))
    union = pred.sum(dim=(2, 3)) + target.sum(dim=(2, 3))
    dice = (2 * intersection + eps) / (union + eps)
    return 1 - dice.mean()


def train_one_epoch(model, loader, optimizer, bce, device):
    model.train()
    total_loss = 0
    for imgs, masks in tqdm(loader, desc="Train", leave=False):
        imgs, masks = imgs.to(device), masks.to(device)
        optimizer.zero_grad()
        logits = model(imgs)
        loss = bce(logits, masks) + dice_loss(logits, masks)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    return total_loss / len(loader)


@torch.no_grad()
def validate(model, loader, bce, device):
    model.eval()
    total_loss = 0
    for imgs, masks in tqdm(loader, desc="Val", leave=False):
        imgs, masks = imgs.to(device), masks.to(device)
        logits = model(imgs)
        loss = bce(logits, masks) + dice_loss(logits, masks)
        total_loss += loss.item()
    return total_loss / len(loader)


def main():
    set_seed()
    device = torch.device(DEVICE)
    print(f"Устройство: {device}")

    train_ds = get_train_dataset()
    val_ds = get_val_dataset()
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=2)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=2)

    model = build_model().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    bce = nn.BCEWithLogitsLoss()

    best_val = float("inf")
    for epoch in range(1, EPOCHS + 1):
        train_loss = train_one_epoch(model, train_loader, optimizer, bce, device)
        val_loss = validate(model, val_loader, bce, device)
        print(f"Epoch {epoch}: train={train_loss:.4f}, val={val_loss:.4f}")
        if val_loss < best_val:
            best_val = val_loss
            torch.save(model.state_dict(), BEST_CKPT)
            print(f"  [+] Best сохранён (val={val_loss:.4f})")

    print("Обучение завершено.")


if __name__ == "__main__":
    main()