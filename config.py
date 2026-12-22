"""All settings in one place. Edit here only."""
from pathlib import Path

# ---------- data ----------
DATA_ROOT = Path("data")
DB = "mis500.db"
OUT_DIR = Path("out")

SOURCES = {                      # folder under data/  ->  split label
    "TrainValSample_400": "train_pool",
    "datatestSample1": "test_familiar",     # familiar signers (held-out images)
    "datatestSample2": "test_unseen",       # unseen signer
}
# the 3 classes used in this study (exact folder names)
CLASSES = ["9_phone", "20_water", "3_father"]
DUP_DIST = -1                     # perceptual-hash distance counted as near-duplicate

# ---------- experiment ----------
SIZES = [10, 25, 50, 100, 200]   # images per class (sizes above the available count are skipped)
SEEDS = [0, 1, 2, 3, 4]
MODELS = ["mobilenetv2", "yolov8"]

# ---------- training ----------
EPOCHS = 20
BATCH = 16
IMG = 224
LR = 3e-4
NUM_WORKERS = 4                  # data-loading processes; set 0 if you get worker errors on Windows
YOLO_WEIGHTS = "yolov8n-cls.pt"
