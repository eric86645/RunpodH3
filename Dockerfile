# CUDA 13 build of PyTorch: ComfyUI disables comfy-kitchen's CUDA kernels (int8 / NVFP4 matmuls)
# on anything below cu130 and falls back to slow "eager" ops, which also ran out of VRAM on long clips.
# Workers need an NVIDIA driver that supports CUDA 13.0 (set "CUDA versions" = 13.0 on the endpoint).
FROM runpod/pytorch:2.2.0-cu1300-torch291-ubuntu2404

ENV DEBIAN_FRONTEND=noninteractive PYTHONUNBUFFERED=1 PIP_BREAK_SYSTEM_PACKAGES=1
RUN apt-get update && apt-get install -y git ffmpeg libgl1 libglib2.0-0 && rm -rf /var/lib/apt/lists/*

RUN git clone --depth 1 https://github.com/comfyanonymous/ComfyUI /comfyui
WORKDIR /comfyui
RUN pip install --no-cache-dir --ignore-installed cryptography && pip install --no-cache-dir -r requirements.txt runpod requests

# SageAttention 2 (compiled CUDA kernels). 1.0.6 is Triton-only and hits "illegal memory access" on
# Blackwell (RTX PRO 6000), which takes the whole ComfyUI process down. 2.x has sm_100 / sm_120 kernels.
# The build machine has no GPU, so the target architectures are given explicitly:
# 10.0 = B200, 12.0 = RTX PRO 6000 Blackwell. Optional: if the build fails the image still builds and the
# handler starts ComfyUI without it (COMFY_SAGE=0 on the endpoint also turns it off).
ARG SAGE_COMMIT=eed55afe8c3213a2e32a7d6aec150fd79d6e49f5
RUN (git clone https://github.com/thu-ml/SageAttention.git /tmp/sage \
     && cd /tmp/sage && git checkout ${SAGE_COMMIT} \
     && TORCH_CUDA_ARCH_LIST="10.0;12.0" EXT_PARALLEL=2 MAX_JOBS=4 NVCC_APPEND_FLAGS="--threads 2" \
        pip install --no-cache-dir --no-build-isolation . \
     && python -c "import sageattention, importlib.metadata as m; print('sageattention', m.version('sageattention'))") \
    || (pip uninstall -y sageattention; echo "WARNING: SageAttention 2 build failed; continuing without it"); \
    rm -rf /tmp/sage

COPY handler.py workflow_api.json start.sh /app/
RUN chmod +x /app/start.sh
ENTRYPOINT []
CMD ["bash", "/app/start.sh"]
