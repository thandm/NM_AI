"""
Convert COCO-format annotations to YOLO label format and generate dataset.yaml.

Run from the project root (nm_ai/):
    python training/convert_coco_to_yolo.py

Reads:
    train/annotations.json
    train/images/img_XXXXX.{jpg,jpeg}

Writes:
    train/labels/img_XXXXX.txt     YOLO format per image: "class cx cy w h" (normalised)
    training/train_split.txt       absolute paths to training images
    training/val_split.txt         absolute paths to validation images
    training/dataset.yaml          ultralytics dataset config
"""

import json
import random
from collections import defaultdict
from pathlib import Path

# ── Config ─────────────────────────────────────────────────────────────────────
ANNOTATIONS  = Path("train/annotations.json")
IMAGES_DIR   = Path("train/images")
LABELS_DIR   = Path("train/labels")
TRAINING_DIR = Path("training")

VAL_FRACTION = 0.15   # ~15 % held out as validation (~37 images out of 248)
RANDOM_SEED  = 42


def main() -> None:
    LABELS_DIR.mkdir(parents=True, exist_ok=True)

    with open(ANNOTATIONS, encoding="utf-8") as f:
        data = json.load(f)

    categories: dict[int, str] = {c["id"]: c["name"] for c in data["categories"]}
    # The competition uses category ids 0-355 + 356 = "unknown_product" → nc = 357
    num_classes = max(categories) + 1

    # image_id → {file_name, width, height}
    images: dict[int, dict] = {img["id"]: img for img in data["images"]}

    # group annotations by image
    anns_by_image: dict[int, list] = defaultdict(list)
    for ann in data["annotations"]:
        anns_by_image[ann["image_id"]].append(ann)

    # ── Write YOLO label .txt files ────────────────────────────────────────────
    for img_id, img_info in images.items():
        W, H = img_info["width"], img_info["height"]
        stem = Path(img_info["file_name"]).stem

        lines: list[str] = []
        for ann in anns_by_image[img_id]:
            x, y, bw, bh = ann["bbox"]   # COCO: top-left origin, pixels
            cx = (x + bw / 2) / W
            cy = (y + bh / 2) / H
            nw = bw / W
            nh = bh / H
            # Clamp to [0, 1] to guard against rare out-of-bounds annotations
            cx = max(0.0, min(1.0, cx))
            cy = max(0.0, min(1.0, cy))
            nw = max(0.0, min(1.0, nw))
            nh = max(0.0, min(1.0, nh))
            lines.append(
                f"{ann['category_id']} {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}"
            )

        (LABELS_DIR / f"{stem}.txt").write_text("\n".join(lines), encoding="utf-8")

    print(f"[convert] Wrote {len(images)} label files → {LABELS_DIR}/")

    # ── Train / val split ──────────────────────────────────────────────────────
    all_images = sorted(
        list(IMAGES_DIR.glob("img_*.jpg")) + list(IMAGES_DIR.glob("img_*.jpeg"))
    )
    random.seed(RANDOM_SEED)
    random.shuffle(all_images)

    n_val = max(1, round(len(all_images) * VAL_FRACTION))
    val_images   = all_images[:n_val]
    train_images = all_images[n_val:]

    # Use absolute paths so the yaml works regardless of CWD on the VM
    root = Path(".").resolve()

    (TRAINING_DIR / "train_split.txt").write_text(
        "\n".join(str((root / p).resolve()) for p in train_images),
        encoding="utf-8",
    )
    (TRAINING_DIR / "val_split.txt").write_text(
        "\n".join(str((root / p).resolve()) for p in val_images),
        encoding="utf-8",
    )
    print(
        f"[convert] Split: {len(train_images)} train / {len(val_images)} val"
        f"  (seed={RANDOM_SEED}, val_frac={VAL_FRACTION})"
    )

    # ── Write dataset.yaml ─────────────────────────────────────────────────────
    # Build name mapping as a YAML dict (int key: quoted string value).
    # Dict format is safer than list format for names containing special chars (ø, å, æ).
    names_lines: list[str] = []
    for i in range(num_classes):
        name = categories.get(i, f"unknown_{i}")
        # In YAML single-quoted strings, a literal ' is escaped by doubling it
        safe_name = name.replace("'", "''")
        names_lines.append(f"  {i}: '{safe_name}'")

    yaml_content = "\n".join(
        [
            f"path: {root}",
            f"train: {(root / TRAINING_DIR / 'train_split.txt')}",
            f"val:   {(root / TRAINING_DIR / 'val_split.txt')}",
            f"nc: {num_classes}",
            "names:",
        ]
        + names_lines
        + [""]
    )

    yaml_path = TRAINING_DIR / "dataset.yaml"
    yaml_path.write_text(yaml_content, encoding="utf-8")
    print(f"[convert] Wrote {yaml_path}  (nc={num_classes})")


if __name__ == "__main__":
    main()
