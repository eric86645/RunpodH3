# CUDA 13 build of PyTorch: ComfyUI disables comfy-kitchen's CUDA kernels (int8 / NVFP4 matmuls)
# on anything below cu130 and falls back to slow "eager" ops, which also ran out of VRAM on long clips.
# Workers need an NVIDIA driver that supports CUDA 13.0 (set "CUDA versions" = 13.0 on the endpoint).
FROM runpod/pytorch:2.2.0-cu1300-torch291-ubuntu2404

ENV DEBIAN_FRONTEND=noninteractive PYTHONUNBUFFERED=1 PIP_BREAK_SYSTEM_PACKAGES=1
RUN apt-get update && apt-get install -y git ffmpeg libgl1 libglib2.0-0 && rm -rf /var/lib/apt/lists/*

RUN git clone --depth 1 https://github.com/comfyanonymous/ComfyUI /comfyui
WORKDIR /comfyui
RUN pip install --no-cache-dir --ignore-installed cryptography && pip install --no-cache-dir -r requirements.txt runpod requests

# No SageAttention: 1.0.6 (Triton) hits "illegal memory access" on the RTX PRO 6000 Blackwell and aborts ComfyUI.
# The handler only adds --use-sage-attention when the package is importable, so ComfyUI uses PyTorch attention.

COPY handler.py workflow_api.json start.sh /app/
RUN chmod +x /app/start.sh
ENTRYPOINT []
CMD ["bash", "/app/start.sh"]
