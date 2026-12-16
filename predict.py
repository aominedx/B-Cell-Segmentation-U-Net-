import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

from config import DEVICE, BEST_CKPT, PREDICT_DIR, IMG_SIZE, TEST_MSK
from model import build_model


def load_model():
    model = build_model().to(DEVICE)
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


def find_gt_mask(img_path):
    """Ищем истинную маску по stem в TEST_MSK."""
    for ext in (".png", ".jpg", ".jpeg", ".PNG", ".JPG"):
        p = TEST_MSK / f"{Path(img_path).stem}{ext}"
        if p.exists():
            return p
    return None


def make_diff_map(gt, pred):
    gt_b = (gt > 127).astype(np.uint8)
    pr_b = (pred > 127).astype(np.uint8)

    diff = np.full((*gt_b.shape, 3), 255, dtype=np.uint8)

    diff[(gt_b == 0) & (pr_b == 1)] = (0, 0, 255)

    diff[(gt_b == 1) & (pr_b == 0)] = (255, 0, 0)

    return diff


def predict(model, img_path):
    tensor, img_orig, _ = preprocess(img_path)
    tensor = tensor.to(DEVICE)

    with torch.no_grad():
        prob = torch.sigmoid(model(tensor))[0, 0].cpu().numpy()

    h, w = img_orig.shape[:2]
    pred = (prob > 0.5).astype(np.uint8) * 255
    pred = cv2.resize(pred, (w, h), interpolation=cv2.INTER_NEAREST)

    stem = Path(img_path).stem

    gt_path = find_gt_mask(img_path)
    if gt_path is None:
        print(f"[!] {stem}: истинная маска не найдена")
        return

    gt = np.array(Image.open(gt_path).convert("L"))
    gt = cv2.resize(gt, (w, h), interpolation=cv2.INTER_NEAREST)
    gt = (gt > 127).astype(np.uint8) * 255

    diff = make_diff_map(gt, pred)

    cv2.imwrite(str(PREDICT_DIR / f"{stem}_gt.png"), gt)
    cv2.imwrite(str(PREDICT_DIR / f"{stem}_pred.png"), pred)
    cv2.imwrite(str(PREDICT_DIR / f"{stem}_diff.png"), diff)

    gt_bgr = cv2.cvtColor(gt, cv2.COLOR_GRAY2BGR)
    pred_bgr = cv2.cvtColor(pred, cv2.COLOR_GRAY2BGR)

    gap = np.full((h, 8, 3), 255, dtype=np.uint8)

    combined = np.hstack([gt_bgr, gap, pred_bgr, gap, diff])

    cv2.imwrite(str(PREDICT_DIR / f"{stem}_combined.png"), combined)

    print(f"[+] {stem}: отдельные маски и объединенное изображение сохранены")


def main():
    if len(sys.argv) < 2:
        print("Использование: python predict.py <image_or_folder>")
        return
    src = Path(sys.argv[1])
    model = load_model()
    PREDICT_DIR.mkdir(parents=True, exist_ok=True)

    if src.is_dir():
        for p in sorted(src.glob("*")):
            if p.suffix.lower() in (".jpg", ".jpeg", ".png"):
                predict(model, p)
    else:
        predict(model, src)


if __name__ == "__main__":
    main()