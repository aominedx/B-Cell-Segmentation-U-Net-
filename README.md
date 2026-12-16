## Задача

По исходному изображению клетки построить бинарную маску области сегментации (1 - целевая область, 0 - фон).

Данные:
- `train/original` - изображения
- `train/masks` - соответствующие маски
- `test/original`, `test/masks` - тестовая выборка

---

## Возможности

- **Обучение** (`train.py`): U-Net (ResNet34, ImageNet weights), loss = BCEWithLogits + Dice, Adam, сохранение лучшей модели по `val_loss`.
- **Оценка** (`evaluate.py`): BCE loss, IoU, Dice на тестовой выборке.
- **Предсказание** (`predict.py` или `predict2.py`): генерация предсказанной маски, сравнение с GT, карта различий (FP/FN), сохранение отдельных PNG и объединённого изображения. В зависимости от файла будут разные варианты предсказаний (разница в конечном отображении, не более) 
- **Сборка сетки** (`setka_res.py`): формирование итоговой фигуры (до 4 примеров × 3 колонки: GT, Pred, Diff) в `figure_14_grid.png`.
- **Аугментации** (`dataset.py`): Albumentations (resize, flips, rotate, brightness/contrast, noise), нормализация ImageNet.

---

## Структура проекта

```text
.
├── config.py            # пути, гиперпараметры, устройство, SEED
├── dataset.py           # BCellDataset, train/val трансформации (Albumentations)
├── model.py             # build_model(): U-Net + ResNet34
├── train.py             # обучение, валидация, сохранение best_unet.pth
├── evaluate.py          # метрики: BCE, IoU, Dice
├── predict.py           # предсказание масок + GT/Pred/Diff
├── setka_res.py         # сборка итоговой сетки (figure_14_grid.png)
├── checkpoints/         # веса моделей (best_unet.pth)
├── images/              # датасет (original/mask) — не в Git
│   ├── original/
│   └── mask/
├── runs/
│   └── predict/         # результаты предсказаний (*_gt.png, *_pred.png, *_diff.png, *_combined.png)
├── requirements.txt
└── README.md
```

## Установка

```bash
git clone <repo-url>
cd <repo>
python -m venv .venv
# Windows:
.venv\Scripts\activate
# Linux/macOS:
source .venv/bin/activate

pip install -r requirements.txt
```

В config.py путь к датасету задаётся через DATA_DIR (сейчас D:\data\raw). Структура:

```text
data/raw/
├── train/
│   ├── original/
│   └── masks/
└── test/
    ├── original/
    └── masks/
```

Ссылка на датасет - https://www.kaggle.com/datasets/jeetblahiri/bccd-dataset-with-mask

## Запуск

python train.py - обучение

python evaluate.py - оценка

python predict.py <путь_к_изображению_или_папке> - предсказание

python setka_res.py - сборка сетки 

Примеры можно посмотреть в в файлах img.png и figure_14_grid.png
