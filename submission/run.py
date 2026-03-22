"""
NorgesGruppen Object Detection — submission entry point.

Called by the sandbox as:
    python run.py --input /data/images --output /output/predictions.json

Constraints (https://app.ainm.no/docs/norgesgruppen-data/submission):
  - No network, no pip install at runtime
  - Blocked imports: os, sys, subprocess, yaml, pickle, threading, gc, etc.
  - Use pathlib for file operations, json for config files
  - GPU (NVIDIA L4, 24 GB VRAM, CUDA 12.4) is always available
  - Timeout: 300 seconds
"""

import argparse
import json
import re
from pathlib import Path

import torch
from ultralytics import YOLO

# ── Inference config ───────────────────────────────────────────────────────────
CONF_THRESHOLD = 0.20    # detection confidence — lower catches more, more noise
IOU_THRESHOLD  = 0.45    # NMS IoU threshold
IMG_SIZE       = 1280    # must match training imgsz
AUGMENT_TTA    = True    # test-time augmentation — slightly slower, slightly better


def parse_image_id(filename: str) -> int:
    """Extract first numeric token from filename.  img_00042.jpg → 42"""
    match = re.search(r"(\d+)", Path(filename).stem)
    if not match:
        raise ValueError(f"Could not parse numeric image_id from filename: {filename}")
    return int(match.group(1))


def main() -> None:
    parser = argparse.ArgumentParser(description="NM i AI product detection")
    parser.add_argument("--input",  required=True, help="Directory of shelf images")
    parser.add_argument("--output", required=True, help="Output predictions JSON path")
    args = parser.parse_args()

    input_dir   = Path(args.input)
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # ── Load model ────────────────────────────────────────────────────────────
    # model.pt lives next to run.py in the zip root
    model_path = Path(__file__).parent / "model.pt"
    device     = "cuda" if torch.cuda.is_available() else "cpu"

    print(f"[run] Device: {device}")
    print(f"[run] Loading model: {model_path}")
    model = YOLO(str(model_path))

    # ── Collect images ────────────────────────────────────────────────────────
    images = sorted(
        [
            p
            for p in input_dir.iterdir()
            if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}
        ]
    )
    print(f"[run] Found {len(images)} images in {input_dir}")

    # ── Inference ─────────────────────────────────────────────────────────────
    predictions: list[dict] = []

    for img_path in images:
        try:
            image_id = parse_image_id(img_path.name)

            results = model.predict(
                source=str(img_path),
                conf=CONF_THRESHOLD,
                iou=IOU_THRESHOLD,
                imgsz=IMG_SIZE,
                device=device,
                augment=AUGMENT_TTA,
                verbose=False,
            )

            for result in results:
                if result.boxes is None:
                    continue
                for box in result.boxes:
                    x1, y1, x2, y2 = box.xyxy[0].tolist()
                    predictions.append(
                        {
                            "image_id": image_id,
                            "category_id": int(box.cls[0].item()),
                            "bbox": [
                                round(x1, 2),
                                round(y1, 2),
                                round(x2 - x1, 2),
                                round(y2 - y1, 2),
                            ],
                            "score": round(float(box.conf[0].item()), 4),
                        }
                    )
        except Exception as image_error:
            print(f"[run] Skipping {img_path.name}: {image_error}")

    # ── Write output ──────────────────────────────────────────────────────────
    output_path.write_text(json.dumps(predictions), encoding="utf-8")
    print(f"[run] Wrote {len(predictions)} predictions → {output_path}")


def write_fallback_output_from_cli() -> None:
    """Best-effort fallback: write an empty predictions list to --output."""
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--input")
    parser.add_argument("--output")
    args, _ = parser.parse_known_args()

    if args.output:
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text("[]", encoding="utf-8")
        print(f"[run] Wrote fallback empty predictions → {output_path}")


if __name__ == "__main__":
    try:
        main()
    except Exception as fatal_error:
        print(f"[run] Fatal error: {fatal_error}")
        write_fallback_output_from_cli()
