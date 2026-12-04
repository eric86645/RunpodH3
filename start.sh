#!/bin/bash
# Point ComfyUI at the models on the Network Volume.
# MODELS_DIR can be changed in the endpoint's environment variables.
MODELS_DIR="${MODELS_DIR:-/runpod-volume/ComfyUI/models}"

cat > /comfyui/extra_model_paths.yaml <<EOF
volume:
  base_path: ${MODELS_DIR}
  checkpoints: checkpoints/
  diffusion_models: diffusion_models/
  unet: unet/
  vae: vae/
  text_encoders: text_encoders/
  clip: clip/
  loras: loras/
EOF

nvidia-smi --query-gpu=name,driver_version --format=csv,noheader || true
python -c "import torch; print('torch', torch.__version__, 'cuda', torch.version.cuda, 'available', torch.cuda.is_available())"
# A cu130 build needs a CUDA 13 driver; without a GPU ComfyUI would silently run on the CPU, so exit and let RunPod replace the worker.
python -c "import sys, torch; sys.exit(0 if torch.cuda.is_available() else 1)" || { echo "ERROR: CUDA not available (driver too old for cu130?)"; exit 1; }

echo "Models dir: ${MODELS_DIR}"
ls "${MODELS_DIR}" || echo "WARNING: models dir not found - check MODELS_DIR"
cd /app && exec python -u handler.py
