# SPDX-License-Identifier: MIT
# 7-Bit Rocker Universal Remote GPU Stemmer (RunPod, Vast.ai, Lambda, Cloud Run GPU, HF Spaces, LAN)
#
# Build 6-stem default (no Meta DeFormer installed):
#   docker build -t 7br-gpu-stemmer cloud_worker/
#
# Build with optional CC-BY-NC 4.0 Meta DeFormer 12-stem support (personal/non-commercial use):
#   docker build --build-arg INSTALL_DEFORMER=1 -t 7br-gpu-stemmer cloud_worker/
#
# Run (pass HF_TOKEN if downloading gated Meta DeFormer weights after accepting Meta's HF form):
#   docker run --gpus all -p 8765:8765 \
#     -e SEVENBR_WORKER_TOKEN="your-secret-token-here" \
#     -e HF_TOKEN="hf_your_read_token" \
#     -v 7br_models:/models 7br-gpu-stemmer

FROM pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PORT=8765 \
    SEVENBR_MODEL_DIR=/models

RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    libsndfile1 \
    git \
    ca-certificates \
    && rm -rf /var/lib/apt/lists/*

RUN pip install --no-cache-dir \
    "audio-separator[gpu]" \
    "soundfile>=0.12.1" \
    "scipy>=1.14.0" \
    "numpy>=2.0.0" \
    "fastapi>=0.115.0" \
    "uvicorn[standard]>=0.30.0" \
    "python-multipart>=0.0.9"

# Optional Meta DeFormer 12-stem support (CC-BY-NC 4.0 — personal/non-commercial use only).
# Disabled by default; pass `--build-arg INSTALL_DEFORMER=1` to include the package.
# Weights are NOT baked into the image; users accept Meta's form at huggingface.co/facebook/DeFormer
# and pass their personal HF_TOKEN at runtime so weights download to /models on first request.
ARG INSTALL_DEFORMER=0
RUN if [ "$INSTALL_DEFORMER" = "1" ]; then \
      pip install --no-cache-dir "deformer @ git+https://github.com/facebookresearch/DeFormer.git"; \
    fi

WORKDIR /app
COPY modal_stem_worker.py /app/modal_stem_worker.py

RUN mkdir -p /models
EXPOSE 8765

# Requires SEVENBR_WORKER_TOKEN (>= 8 chars) to be supplied at runtime.
CMD ["sh", "-c", "python /app/modal_stem_worker.py --serve-local --host 0.0.0.0 --port ${PORT} --model-dir ${SEVENBR_MODEL_DIR}"]
