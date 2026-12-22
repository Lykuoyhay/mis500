"""Step 1: scan the dataset, run quality checks, compute image properties,
build the train/test splits and store everything in SQLite (table: images).

Expected layout:  data/<folder>/<class>/<image>.jpg  (+ same-name .json, LabelMe)
Run:  python prepare_data.py
"""
import json
import sqlite3

import cv2
import imagehash
import numpy as np
from PIL import Image

from config import CLASSES, DATA_ROOT, DB, DUP_DIST, SOURCES

EXT = {".jpg", ".jpeg", ".png"}


def box_area(img_path, w, h):
    js = img_path.with_suffix(".json")
    if not js.exists():
        return np.nan
    try:
        shapes = json.loads(js.read_text(encoding="utf-8")).get("shapes", [])
        pts = np.array(shapes[0]["points"], dtype=float)
        bw = pts[:, 0].max() - pts[:, 0].min()
        bh = pts[:, 1].max() - pts[:, 1].min()
        return float(bw * bh / (w * h))
    except Exception:
        return np.nan


def scan():
    rows = []
    for signer, split in SOURCES.items():       # 'signer' column = source folder
        for cls in CLASSES:
            folder = DATA_ROOT / signer / cls
            if not folder.exists():
                print(f"WARNING: missing folder {folder}")
            for p in sorted(folder.glob("*")):
                if p.suffix.lower() not in EXT:
                    continue
                try:
                    with Image.open(p) as im:
                        im.verify()
                    with Image.open(p) as im:
                        im = im.convert("RGB")
                        w, h = im.size
                        ph = imagehash.phash(im)
                        gray = cv2.cvtColor(np.array(im), cv2.COLOR_RGB2GRAY)
                except Exception as e:
                    print(f"CORRUPT, skipped: {p} ({e})")
                    continue
                rows.append(dict(
                    path=str(p), cls=cls, signer=signer, split=split, phash=ph,
                    brightness=float(gray.mean()),
                    blur=float(cv2.Laplacian(gray, cv2.CV_64F).var()),
                    box_area=box_area(p, w, h)))
    return rows


def assign_dup_groups(rows):
    """Greedy near-duplicate grouping per class, across ALL folders."""
    gid = 0
    for cls in CLASSES:
        reps = []  # (hash, group id)
        for r in (r for r in rows if r["cls"] == cls):
            for h, g in reps:
                if r["phash"] - h <= DUP_DIST:
                    r["dup_group"] = g
                    break
            else:
                r["dup_group"] = gid
                reps.append((r["phash"], gid))
                gid += 1


def drop_leakage(rows):
    """Splits are fixed by folder. Exclude training images that near-duplicate a test image."""
    test_groups = {r["dup_group"] for r in rows if r["split"] != "train_pool"}
    n = 0
    for r in rows:
        if r["split"] == "train_pool" and r["dup_group"] in test_groups:
            r["split"] = "excluded_leak"
            n += 1
    print(f"Training images excluded for near-duplicating a test image: {n}")


def main():
    rows = scan()
    assign_dup_groups(rows)
    drop_leakage(rows)
    con = sqlite3.connect(DB)
    con.executescript("""
        DROP TABLE IF EXISTS images;
        CREATE TABLE images(
            image_id INTEGER PRIMARY KEY, path TEXT, cls TEXT, signer TEXT, split TEXT,
            brightness REAL, blur REAL, box_area REAL, phash TEXT, dup_group INTEGER);
        CREATE TABLE IF NOT EXISTS runs(
            run_id INTEGER PRIMARY KEY, model TEXT, n_per_class INTEGER, seed INTEGER,
            acc_familiar REAL, acc_unseen REAL, train_sec REAL,
            UNIQUE(model, n_per_class, seed));
        CREATE TABLE IF NOT EXISTS predictions(
            run_id INTEGER, image_id INTEGER, split TEXT, true_cls TEXT, pred_cls TEXT);
    """)
    con.executemany(
        "INSERT INTO images(path,cls,signer,split,brightness,blur,box_area,phash,dup_group) "
        "VALUES(?,?,?,?,?,?,?,?,?)",
        [(r["path"], r["cls"], r["signer"], r["split"], r["brightness"], r["blur"],
          r["box_area"], str(r["phash"]), r["dup_group"]) for r in rows])
    con.commit()
    print("\nImages by split / class:")
    for row in con.execute(
            "SELECT split, cls, COUNT(*) FROM images GROUP BY split, cls ORDER BY split, cls"):
        print(" ", row)
    con.close()


if __name__ == "__main__":
    main()
