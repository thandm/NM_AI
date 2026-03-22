# NM_AI

Solution code for the NM i AI NorgesGruppen product detection task.

## Repository layout
- `training/` — data conversion + YOLO training scripts
- `submission/` — inference entrypoint and packaging script

## What is excluded from Git
Large competition assets are intentionally not tracked:
- training images/annotations (`train/`)
- product reference images (`product_images/`)
- model weights (`*.pt`)
- archives (`*.zip`)
- run artifacts (`runs/`)

## Typical workflow
1. Convert COCO labels:
   - `python3 training/convert_coco_to_yolo.py`
2. Train model:
   - `python3 training/train_yolo.py`
3. Build submission zip:
   - `bash submission/pack.sh`

## Public submission note
The competition upload package should contain `run.py` and `model.pt` at zip root.
