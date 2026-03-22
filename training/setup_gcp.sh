#!/bin/bash
# ─────────────────────────────────────────────────────────────────────────────
# NM i AI — GCP Training Environment Setup
# https://app.ainm.no/docs/google-cloud/services
#
# Run these commands from your local machine (or GCP Cloud Shell).
# Adjust PROJECT_ID and BUCKET_NAME before running.
# ─────────────────────────────────────────────────────────────────────────────
set -e

# ── Config — EDIT THESE ───────────────────────────────────────────────────────
PROJECT_ID="ai-nm26osl-1858"      # your GCP project
BUCKET_NAME="${PROJECT_ID}-nm-ai"  # Cloud Storage bucket (must be globally unique)
VM_NAME="nm-ai-training"
ZONE="europe-north1-b"             # Finland — T4 GPUs available here
# For faster training, use ZONE="us-central1-c" with machine-type=a2-highgpu-1g (A100)

# ── 1. Cloud Storage Bucket ───────────────────────────────────────────────────
echo "==> Creating Cloud Storage bucket: gs://${BUCKET_NAME}"
gcloud storage buckets create "gs://${BUCKET_NAME}" \
  --project="${PROJECT_ID}" \
  --location=europe-north1 \
  --uniform-bucket-level-access

# ── 2. Upload local data to GCS ───────────────────────────────────────────────
# Run from the NM_AI project root on your local machine
echo "==> Uploading training data to GCS (this may take a few minutes)..."
gcloud storage cp -r train/          "gs://${BUCKET_NAME}/data/train/"
gcloud storage cp -r product_images/ "gs://${BUCKET_NAME}/data/product_images/"
gcloud storage cp -r training/       "gs://${BUCKET_NAME}/training/"
gcloud storage cp -r submission/     "gs://${BUCKET_NAME}/submission/"
echo "==> Upload complete."

# ── 3. Create GPU VM ──────────────────────────────────────────────────────────
# Uses the Deep Learning VM image (PyTorch + CUDA 12 pre-installed)
# T4 (16 GB VRAM) is sufficient for YOLOv8m at imgsz=1280
echo "==> Creating GPU VM: ${VM_NAME} in ${ZONE}"
gcloud compute instances create "${VM_NAME}" \
  --project="${PROJECT_ID}" \
  --zone="${ZONE}" \
  --machine-type=n1-standard-8 \
  --accelerator="type=nvidia-tesla-t4,count=1" \
  --image-family=pytorch-latest-gpu \
  --image-project=deeplearning-platform-release \
  --boot-disk-size=100GB \
  --boot-disk-type=pd-ssd \
  --maintenance-policy=TERMINATE \
  --metadata="install-nvidia-driver=True" \
  --scopes=https://www.googleapis.com/auth/cloud-platform

echo ""
echo "==> VM created. SSH in with:"
echo "    gcloud compute ssh ${VM_NAME} --zone=${ZONE}"
echo ""
echo "==> Then run the VM setup block below inside the VM."

# ─────────────────────────────────────────────────────────────────────────────
# STEP 4: Copy/paste the following block INSIDE THE VM after SSH
# ─────────────────────────────────────────────────────────────────────────────
cat << 'VM_SETUP_EOF'

# ─── Run inside the VM (after: gcloud compute ssh nm-ai-training --zone=europe-north1-b) ───

set -e
cd ~

# Replace with your actual bucket name
BUCKET_NAME="your-project-id-nm-ai"

# Download project data from Cloud Storage
echo "==> Downloading data from GCS..."
mkdir -p nm_ai
gcloud storage cp -r "gs://${BUCKET_NAME}/data/train/"          nm_ai/train/
gcloud storage cp -r "gs://${BUCKET_NAME}/data/product_images/" nm_ai/product_images/
gcloud storage cp -r "gs://${BUCKET_NAME}/training/"            nm_ai/training/
gcloud storage cp -r "gs://${BUCKET_NAME}/submission/"          nm_ai/submission/
cd nm_ai

# Install Python deps — pinned to match the submission sandbox exactly
echo "==> Installing Python dependencies..."
pip install \
  ultralytics==8.1.0 \
  timm==0.9.12 \
  albumentations==1.3.1 \
  pycocotools==2.0.7 \
  scikit-learn==1.4.0 \
  numpy==1.26.4 \
  scipy==1.12.0 \
  "Pillow==10.2.0"
# Note: torch and torchvision are already on the Deep Learning VM image.
# If they need upgrading: pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124

# Verify GPU
python3 -c "import torch; print('CUDA available:', torch.cuda.is_available()); print('GPU:', torch.cuda.get_device_name(0))"

# ── Convert COCO annotations to YOLO format ───────────────────────────────────
echo "==> Converting COCO annotations to YOLO format..."
python3 training/convert_coco_to_yolo.py

# ── Train ─────────────────────────────────────────────────────────────────────
echo "==> Starting YOLOv8 training..."
python3 training/train_yolo.py

# ── Save best weights back to GCS ────────────────────────────────────────────
echo "==> Uploading trained weights to GCS..."
gcloud storage cp submission/model.pt "gs://${BUCKET_NAME}/models/best.pt"
echo "==> Done. Download model.pt locally with:"
echo "    gcloud storage cp gs://${BUCKET_NAME}/models/best.pt submission/model.pt"

VM_SETUP_EOF

# ── 5. Stop VM when done (to avoid charges) ───────────────────────────────────
# Run this from your local machine after training is complete:
# gcloud compute instances stop ${VM_NAME} --zone=${ZONE}
# To delete entirely:
# gcloud compute instances delete ${VM_NAME} --zone=${ZONE}
