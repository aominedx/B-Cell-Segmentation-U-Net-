import sys
from pathlib import Path

import UNet
import cv2
import numpy as np
import torch
from PIL import Image
from torch import device

from config import DEVICE, BEST_CKPT, PREDICT_DIR, IMG_SIZE
from model import build_model


def load_model():
    model = UNet().to(DEVICE)
    model.load_state_dict(torch.load(BEST_CKPT, map_location=DEVICE))
    model.eval()
    return model


def preprocess(img_path):
    img = np.array(Image.open(img_path).convert("RGB"))
    img_resized = cv2.resize(img, IMG_SIZE)
    img_norm = img_resized.astype(np.float32) / 255.0
    img_norm = (img_norm - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225]
    tensor = torch.from_numpy(img_norm).permute(2, 0, 1).float().unsqueeze(0)
    return tensor, img, img_resized


def predict(model, img_path):
    tensor, img_orig, img_resized = preprocess(img_path)
    tensor = tensor.to(DEVICE)

    with torch.no_grad():
        logits = model(tensor)
        prob = torch.sigmoid(logits)[0, 0].cpu().numpy()

    # Приводим маску к размеру исходного изображения
    mask = (prob > 0.5).astype(np.uint8) * 255
    mask = cv2.resize(mask, (img_orig.shape[1], img_orig.shape[0]), interpolation=cv2.INTER_NEAREST)

    # Наложение маски на изображение
    overlay = img_orig.copy()
    overlay[mask > 0] = (0.5 * overlay[mask > 0] + 0.5 * np.array([0, 0, 255])).astype(np.uint8)

    stem = Path(img_path).stem
    cv2.imwrite(str(PREDICT_DIR / f"{stem}_mask.png"), mask)
    cv2.imwrite(str(PREDICT_DIR / f"{stem}_overlay.png"), cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR))
    print(f"[+] {stem}: маска сохранена")


def main():
    if len(sys.argv) < 2:
        print("Использование: python predict.py <image_or_folder>")
        return
    src = Path(sys.argv[1])
    model = build_model().to(device)
    PREDICT_DIR.mkdir(parents=True, exist_ok=True)

    if src.is_dir():
        for p in sorted(src.glob("*")):
            if p.suffix.lower() in (".jpg", ".jpeg", ".png"):
                predict(model, p)
    else:
        predict(model, src)


if __name__ == "__main__":
    main()