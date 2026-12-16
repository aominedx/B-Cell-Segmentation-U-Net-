import torch
import numpy as np
from torch.utils.data import DataLoader
from tqdm import tqdm
import torch.nn as nn

from config import DEVICE, BEST_CKPT
from dataset import get_val_dataset
from model import build_model


def compute_iou(pred, target, eps=1e-6):
    pred = (torch.sigmoid(pred) > 0.5).float()
    inter = (pred * target).sum(dim=(2, 3))
    union = pred.sum(dim=(2, 3)) + target.sum(dim=(2, 3)) - inter
    return ((inter + eps) / (union + eps)).mean().item()


def compute_dice(pred, target, eps=1e-6):
    pred = (torch.sigmoid(pred) > 0.5).float()
    inter = (pred * target).sum(dim=(2, 3))
    return ((2 * inter + eps) / (pred.sum(dim=(2, 3)) + target.sum(dim=(2, 3)) + eps)).mean().item()


def main():
    device = torch.device(DEVICE)
    val_ds = get_val_dataset()
    loader = DataLoader(val_ds, batch_size=8, shuffle=False, num_workers=2)

    model = build_model().to(device)
    model.load_state_dict(torch.load(BEST_CKPT, map_location=device))
    model.eval()

    ious, dices = [], []
    bce = nn.BCEWithLogitsLoss()
    total_loss = 0

    with torch.no_grad():
        for imgs, masks in tqdm(loader, desc="Eval"):
            imgs, masks = imgs.to(device), masks.to(device)
            logits = model(imgs)
            total_loss += bce(logits, masks).item()
            ious.append(compute_iou(logits, masks))
            dices.append(compute_dice(logits, masks))

    print(f"BCE loss: {total_loss / len(loader):.4f}")
    print(f"IoU     : {np.mean(ious):.4f}")
    print(f"Dice    : {np.mean(dices):.4f}")


if __name__ == "__main__":
    main()