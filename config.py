from pathlib import Path

ROOT = Path(__file__).parent

DATA_DIR = Path(r"D:\data\raw") #путь к датасету
TRAIN_IMG = DATA_DIR / "train" / "original"
TRAIN_MSK = DATA_DIR / "train" / "masks"
TEST_IMG  = DATA_DIR / "test"  / "original"
TEST_MSK  = DATA_DIR / "test"  / "masks"

IMG_SIZE = (256, 256)
BATCH_SIZE = 8
EPOCHS = 20
LR = 1e-4
DEVICE = "cuda" if __import__("torch").cuda.is_available() else "cpu"
SEED = 42

CKPT_DIR = ROOT / "checkpoints"
CKPT_DIR.mkdir(exist_ok=True)
BEST_CKPT = CKPT_DIR / "best_unet.pth"

PREDICT_DIR = ROOT / "runs" / "predict"
PREDICT_DIR.mkdir(parents=True, exist_ok=True)