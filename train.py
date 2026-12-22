"""Learning-curve experiment: sizes x models x seeds.

Each run trains from scratch on a random n-per-class subsample of the training pool
and is tested on BOTH the familiar-signer and unseen-signer test sets.
Results are stored in SQLite (runs, predictions). Finished runs are skipped,
so you can stop and restart safely.

Run:  python train.py
"""
import shutil
import sqlite3
import tempfile
import time
from pathlib import Path

import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from config import (BATCH, DB, EPOCHS, IMG, LR, MODELS, NUM_WORKERS, SEEDS, SIZES,
                    YOLO_WEIGHTS)
from data_generator import TF_EVAL, TF_TRAIN, SignDataset, set_seed
from metrics import accuracy
from network import build_mobilenet, build_yolo

DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ---------------- MobileNetV2 ----------------
def run_mobilenet(train_df, classes, tests, seed):
    set_seed(seed)
    c2i = {c: i for i, c in enumerate(classes)}
    loader = DataLoader(SignDataset(train_df.path, train_df.cls.map(c2i), TF_TRAIN),
                        batch_size=BATCH, shuffle=True, num_workers=NUM_WORKERS,
                        generator=torch.Generator().manual_seed(seed))
    model = build_mobilenet(len(classes)).to(DEV)
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    loss_fn = nn.CrossEntropyLoss()
    for _ in range(EPOCHS):                      # fixed epochs: the test sets are never used to pick a model
        model.train()
        for x, y in loader:
            x, y = x.to(DEV), y.to(DEV)
            opt.zero_grad()
            loss_fn(model(x), y).backward()
            opt.step()
    model.eval()
    out = {}
    for name, df in tests.items():
        dl = DataLoader(SignDataset(df.path, df.cls.map(c2i), TF_EVAL),
                        batch_size=32, num_workers=NUM_WORKERS)
        preds = []
        with torch.no_grad():
            for x, _ in dl:
                preds += model(x.to(DEV)).argmax(1).cpu().tolist()
        out[name] = [classes[p] for p in preds]
    return out


# ---------------- YOLOv8-cls ----------------
def run_yolo(train_df, classes, tests, seed):
    set_seed(seed)
    tmp = Path(tempfile.mkdtemp(prefix="yolo_"))
    try:
        for split in ("train", "val"):           # val = copy of train; we use last.pt, never best.pt
            for c in classes:
                (tmp / "data" / split / c).mkdir(parents=True)
            for r in train_df.itertuples():
                shutil.copy(r.path, tmp / "data" / split / r.cls / Path(r.path).name)
        model = build_yolo(YOLO_WEIGHTS)
        model.train(data=str(tmp / "data"), epochs=EPOCHS, imgsz=IMG, batch=BATCH, seed=seed,
                    deterministic=True, fliplr=0.0, workers=NUM_WORKERS, plots=False,
                    verbose=False, project=str(tmp / "runs"), name="r", exist_ok=True,
                    device=0 if torch.cuda.is_available() else "cpu")
        trained = build_yolo(str(tmp / "runs" / "r" / "weights" / "last.pt"))
        out = {}
        for name, df in tests.items():
            paths, preds = list(df.path), []
            for i in range(0, len(paths), 32):
                for r in trained.predict(paths[i:i + 32], imgsz=IMG, verbose=False):
                    preds.append(r.names[int(r.probs.top1)])
            out[name] = preds
        return out
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


RUNNERS = {"mobilenetv2": run_mobilenet, "yolov8": run_yolo}


def main():
    con = sqlite3.connect(DB)
    img = pd.read_sql("SELECT * FROM images", con)
    classes = sorted(img.cls.unique())
    pool = img[img.split == "train_pool"]
    tests = {"familiar": img[img.split == "test_familiar"].reset_index(drop=True),
             "unseen": img[img.split == "test_unseen"].reset_index(drop=True)}

    avail = int(pool.groupby("cls").size().min())
    sizes = [n for n in SIZES if n <= avail]
    print(f"Device: {DEV}")
    print(f"Min training images per class: {avail} -> sizes used: {sizes}")
    print(f"Test images: familiar={len(tests['familiar'])}, unseen={len(tests['unseen'])}")
    if len(sizes) < len(SIZES):
        print("WARNING: some sizes skipped (not enough images). Edit SIZES in config.py.")

    done = set(con.execute("SELECT model, n_per_class, seed FROM runs"))
    for n in sizes:
        for model_name in MODELS:
            for seed in SEEDS:
                if (model_name, n, seed) in done:
                    continue
                sub = pool.groupby("cls", group_keys=False).sample(n=n, random_state=seed)
                sub = sub.reset_index(drop=True)
                t0 = time.time()
                preds = RUNNERS[model_name](sub, classes, tests, seed)
                sec = time.time() - t0
                acc = {k: accuracy(tests[k].cls.values, preds[k]) for k in tests}
                rid = con.execute(
                    "INSERT INTO runs(model,n_per_class,seed,acc_familiar,acc_unseen,train_sec) "
                    "VALUES(?,?,?,?,?,?)",
                    (model_name, n, seed, acc["familiar"], acc["unseen"], sec)).lastrowid
                con.executemany(
                    "INSERT INTO predictions VALUES(?,?,?,?,?)",
                    [(rid, int(r.image_id), k, r.cls, p)
                     for k in tests for r, p in zip(tests[k].itertuples(), preds[k])])
                con.commit()
                print(f"{model_name:12s} n={n:<4d} seed={seed}  familiar={acc['familiar']:.3f} "
                      f"unseen={acc['unseen']:.3f}  ({sec:.0f}s)")
    con.close()


if __name__ == "__main__":
    main()
