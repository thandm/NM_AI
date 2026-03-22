#!/bin/bash
# ─────────────────────────────────────────────────────────────────────────────
# Pack submission.zip for https://app.ainm.no
#
# Run from the project root (nm_ai/):
#     bash submission/pack.sh
#
# Requires:
#   submission/run.py      ← inference entry point
#   submission/model.pt    ← trained weights (download from GCS first)
#
# Download weights from GCS (if training on cloud):
#   gcloud storage cp gs://YOUR_BUCKET/models/best.pt submission/model.pt
# ─────────────────────────────────────────────────────────────────────────────
set -e

SUBMISSION_DIR="submission"
OUTPUT_ZIP="submission.zip"

# ── Sanity checks ─────────────────────────────────────────────────────────────
if [ ! -f "${SUBMISSION_DIR}/run.py" ]; then
    echo "ERROR: ${SUBMISSION_DIR}/run.py not found."
    exit 1
fi

if [ ! -f "${SUBMISSION_DIR}/model.pt" ]; then
    echo "ERROR: ${SUBMISSION_DIR}/model.pt not found."
    echo "       Download it from GCS first:"
    echo "       gcloud storage cp gs://YOUR_BUCKET/models/best.pt submission/model.pt"
    exit 1
fi

# ── Check size ────────────────────────────────────────────────────────────────
MODEL_SIZE_MB=$(du -sm "${SUBMISSION_DIR}/model.pt" | cut -f1)
echo "model.pt size: ${MODEL_SIZE_MB} MB  (limit: 420 MB)"
if [ "${MODEL_SIZE_MB}" -gt 420 ]; then
    echo "ERROR: model.pt exceeds 420 MB limit."
    echo "       Export to FP16 ONNX to reduce size:"
    echo "       python training/export_onnx.py"
    exit 1
fi

# ── Remove stale zip ──────────────────────────────────────────────────────────
rm -f "${OUTPUT_ZIP}"

# ── Create zip — run.py must be at the root, not in a subfolder ───────────────
cd "${SUBMISSION_DIR}"
zip -r "../${OUTPUT_ZIP}" . \
    -x "*.pyc" \
    -x "__pycache__/*" \
    -x ".*" \
    -x "*.DS_Store"
cd ..

# ── Verify ────────────────────────────────────────────────────────────────────
echo ""
echo "Contents of ${OUTPUT_ZIP}:"
unzip -l "${OUTPUT_ZIP}" | head -20

TOTAL_SIZE=$(du -sh "${OUTPUT_ZIP}" | cut -f1)
echo ""
echo "✓  ${OUTPUT_ZIP}  (${TOTAL_SIZE})"
echo ""
echo "Verify run.py appears at the root (not inside a folder) in the listing above."
echo "Then upload at: https://app.ainm.no"
