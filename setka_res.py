import cv2
import numpy as np
from pathlib import Path
from config import PREDICT_DIR

stems = sorted([p.stem[:-3] for p in PREDICT_DIR.glob("*_gt.png")])
if not stems:
    raise SystemExit("В runs/predict нет файлов *_gt.png — сначала запустите predict.py")
stems = stems[:4]

cols = ["_gt", "_pred", "_diff"]
TILE = 256
GAP = 8
BORDER = 8

tiles = []
for s in stems:
    row = []
    for c in cols:
        path = PREDICT_DIR / f"{s}{c}.png"
        im = cv2.imread(str(path))
        if im is None:
            raise SystemExit(f"Не удалось прочитать {path}")
        im = cv2.resize(im, (TILE, TILE), interpolation=cv2.INTER_NEAREST)
        if im.ndim == 2:
            im = cv2.cvtColor(im, cv2.COLOR_GRAY2BGR)
        row.append(im)
    tiles.append(row)

rows_with_gap = []
for i, row in enumerate(tiles):
    parts = []
    for j, im in enumerate(row):
        parts.append(im)
        if j < len(row) - 1:
            parts.append(np.full((TILE, GAP, 3), 255, dtype=np.uint8))
    rows_with_gap.append(np.hstack(parts))

row_width = rows_with_gap[0].shape[1]
h_gap = np.full((GAP, row_width, 3), 255, dtype=np.uint8)

final_parts = []
for i, r in enumerate(rows_with_gap):
    final_parts.append(r)
    if i < len(rows_with_gap) - 1:
        final_parts.append(h_gap)

grid = np.vstack(final_parts)

if BORDER > 0:
    grid = cv2.copyMakeBorder(
        grid, BORDER, BORDER, BORDER, BORDER,
        cv2.BORDER_CONSTANT, value=(255, 255, 255)
    )

out = PREDICT_DIR / "figure_14_grid.png"
cv2.imwrite(str(out), grid)
print(f"[+] сохранено: {out}  ({grid.shape[1]}x{grid.shape[0]})")