"""Merge older dataset (mobile_yolo_v3_dataset) and new samples (backend/samples)
into a unified 5-class YOLO training dataset ready for Google Colab.
"""

import json
import logging
import os
import random
import shutil
import zipfile
from pathlib import Path
from collections import Counter

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("prepare_training")

OLD_DATASET_DIR = Path(r"C:\Users\Dell\Downloads\mobile_yolo_v3_dataset")
NEW_SAMPLES_DIR = Path(r"C:\Users\Dell\Desktop\bw_repo\medanta-hospital-counter-monitor\backend\samples")
OUTPUT_DATASET_DIR = Path(r"C:\Users\Dell\Desktop\bw_repo\medanta-hospital-counter-monitor\dataset")
OUTPUT_ZIP_FILE = Path(r"C:\Users\Dell\Desktop\bw_repo\medanta-hospital-counter-monitor\dataset_for_colab.zip")
EXISTING_BEST_PT = Path(r"C:\Users\Dell\Desktop\bw_repo\medanta-hospital-counter-monitor\backend\models\best.pt")

CLASS_MAP = {
    "using_phone": 0,
    "not_using_phone": 1,
    "mobile": 2,
    "table_phone": 3,
    "cash_machine": 4,
}

LABEL_ALIASES = {
    "using_phone": "using_phone",
    "Using_phone": "using_phone",
    "not_using_phone": "not_using_phone",
    "Not_using_phone": "not_using_phone",
    "mobile": "mobile",
    "Mobile": "mobile",
    "table_phone": "table_phone",
    "Table_phone": "table_phone",
    "cash_machine": "cash_machine",
    "Cash_machine": "cash_machine",
}

def convert_box_to_yolo(points, img_w, img_h):
    (x1, y1), (x2, y2) = points[0], points[1]
    xmin, xmax = min(x1, x2), max(x1, x2)
    ymin, ymax = min(y1, y2), max(y1, y2)

    xmin = max(0.0, min(float(img_w), xmin))
    xmax = max(0.0, min(float(img_w), xmax))
    ymin = max(0.0, min(float(img_h), ymin))
    ymax = max(0.0, min(float(img_h), ymax))

    w = xmax - xmin
    h = ymax - ymin
    xc = xmin + w / 2.0
    yc = ymin + h / 2.0

    return (xc / img_w, yc / img_h, w / img_w, h / img_h)

def main():
    logger.info("Initializing 5-class dataset preparation...")
    
    # 1. Clean / create dataset folders
    if OUTPUT_DATASET_DIR.exists():
        shutil.rmtree(OUTPUT_DATASET_DIR)
    
    for split in ["train", "val"]:
        (OUTPUT_DATASET_DIR / "images" / split).mkdir(parents=True, exist_ok=True)
        (OUTPUT_DATASET_DIR / "labels" / split).mkdir(parents=True, exist_ok=True)

    stats = {
        "old_train": 0, "old_val": 0,
        "new_train": 0, "new_val": 0,
        "class_counts": Counter()
    }

    # 2. Copy older dataset (classes 0 and 1)
    logger.info(f"Copying older dataset from {OLD_DATASET_DIR}...")
    for split in ["train", "val"]:
        old_img_dir = OLD_DATASET_DIR / "images" / split
        old_lbl_dir = OLD_DATASET_DIR / "labels" / split

        for img_p in old_img_dir.glob("*.*"):
            if img_p.suffix.lower() not in [".jpg", ".jpeg", ".png"]:
                continue
            lbl_p = old_lbl_dir / f"{img_p.stem}.txt"
            if not lbl_p.exists():
                continue

            dst_img = OUTPUT_DATASET_DIR / "images" / split / img_p.name
            dst_lbl = OUTPUT_DATASET_DIR / "labels" / split / lbl_p.name
            shutil.copy2(img_p, dst_img)
            shutil.copy2(lbl_p, dst_lbl)

            if split == "train":
                stats["old_train"] += 1
            else:
                stats["old_val"] += 1

            # Count classes
            with open(lbl_p, encoding="utf-8") as f:
                for line in f:
                    parts = line.strip().split()
                    if parts:
                        stats["class_counts"][int(parts[0])] += 1

    logger.info(f"Older dataset copied: {stats['old_train']} train, {stats['old_val']} val.")

    # 3. Convert & split new samples (all 5 classes)
    logger.info(f"Processing new samples from {NEW_SAMPLES_DIR}...")
    new_json_files = sorted(NEW_SAMPLES_DIR.glob("*.json"))
    valid_new_pairs = []

    for jf in new_json_files:
        stem = jf.stem
        img_candidates = list(NEW_SAMPLES_DIR.glob(f"{stem}.*"))
        img_p = next((p for p in img_candidates if p.suffix.lower() in [".jpg", ".jpeg", ".png"]), None)
        if img_p and img_p.exists():
            valid_new_pairs.append((img_p, jf))

    logger.info(f"Found {len(valid_new_pairs)} valid new image+json pairs.")

    # Shuffle with fixed seed for reproducibility
    random.seed(42)
    shuffled_pairs = valid_new_pairs.copy()
    random.shuffle(shuffled_pairs)

    val_count = max(1, int(len(valid_new_pairs) * 0.15))
    val_set = set(shuffled_pairs[:val_count])

    for img_p, jf in valid_new_pairs:
        split = "val" if (img_p, jf) in val_set else "train"
        if split == "train":
            stats["new_train"] += 1
        else:
            stats["new_val"] += 1

        with open(jf, "r", encoding="utf-8") as f:
            data = json.load(f)

        img_w = data.get("imageWidth") or 2560
        img_h = data.get("imageHeight") or 1440

        yolo_lines = []
        for s in data.get("shapes", []):
            raw_label = s.get("label", "")
            norm_label = LABEL_ALIASES.get(raw_label, raw_label)
            if norm_label not in CLASS_MAP:
                continue

            cls_id = CLASS_MAP[norm_label]
            pts = s.get("points", [])
            if len(pts) >= 2:
                xc, yc, w, h = convert_box_to_yolo(pts, img_w, img_h)
                yolo_lines.append(f"{cls_id} {xc:.6f} {yc:.6f} {w:.6f} {h:.6f}")
                stats["class_counts"][cls_id] += 1

        dst_img = OUTPUT_DATASET_DIR / "images" / split / img_p.name
        dst_lbl = OUTPUT_DATASET_DIR / "labels" / split / f"{img_p.stem}.txt"

        shutil.copy2(img_p, dst_img)
        with open(dst_lbl, "w", encoding="utf-8") as f:
            f.write("\n".join(yolo_lines) + "\n")

    logger.info(f"New samples added: {stats['new_train']} train, {stats['new_val']} val.")

    # 4. Generate 5-class data.yaml
    data_yaml_content = """# Unified Medanta Hospital 5-Class Detection Dataset
path: /content/dataset
train: images/train
val: images/val

names:
  0: using_phone
  1: not_using_phone
  2: mobile
  3: table_phone
  4: cash_machine
"""
    with open(OUTPUT_DATASET_DIR / "data.yaml", "w", encoding="utf-8") as f:
        f.write(data_yaml_content)

    # 5. Copy best.pt into dataset directory
    if EXISTING_BEST_PT.exists():
        shutil.copy2(EXISTING_BEST_PT, OUTPUT_DATASET_DIR / "best.pt")
        logger.info(f"Copied existing {EXISTING_BEST_PT.name} into dataset directory.")

    # 6. Create dataset zip
    logger.info(f"Creating zip archive at {OUTPUT_ZIP_FILE}...")
    if OUTPUT_ZIP_FILE.exists():
        OUTPUT_ZIP_FILE.unlink()

    with zipfile.ZipFile(OUTPUT_ZIP_FILE, "w", zipfile.ZIP_DEFLATED) as zf:
        for root, _, files in os.walk(OUTPUT_DATASET_DIR):
            for file in files:
                full_path = Path(root) / file
                rel_path = full_path.relative_to(OUTPUT_DATASET_DIR)
                zf.write(full_path, f"dataset/{rel_path.as_posix()}")

        if EXISTING_BEST_PT.exists():
            zf.write(EXISTING_BEST_PT, "best.pt")

    zip_size_mb = OUTPUT_ZIP_FILE.stat().st_size / (1024 ** 2)
    logger.info(f"Zip creation complete! File size: {zip_size_mb:.2f} MB")

    total_train = stats["old_train"] + stats["new_train"]
    total_val = stats["old_val"] + stats["new_val"]
    total_images = total_train + total_val

    class_names = {v: k for k, v in CLASS_MAP.items()}

    print("\n" + "=" * 55)
    print("      5-CLASS DATASET PREPARATION SUMMARY")
    print("=" * 55)
    print(f"Total Combined Images: {total_images}")
    print(f"  - Training Set:      {total_train} images ({stats['old_train']} old + {stats['new_train']} new)")
    print(f"  - Validation Set:    {total_val} images ({stats['old_val']} old + {stats['new_val']} new)")
    print(f"\nClass Distribution across all annotations:")
    for cid in range(5):
        cname = class_names[cid]
        print(f"  - Class {cid} ({cname}): {stats['class_counts'][cid]} instances")
    print(f"\nOutputs Generated:")
    print(f"  - Dataset Folder: {OUTPUT_DATASET_DIR}")
    print(f"  - Zip File:       {OUTPUT_ZIP_FILE} ({zip_size_mb:.1f} MB)")
    print("=" * 55)

if __name__ == "__main__":
    main()
