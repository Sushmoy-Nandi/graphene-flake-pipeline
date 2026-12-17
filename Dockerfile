# Lightweight CPU Docker image for the Graphene Flake Pipeline Streamlit Demo
# Compatible with Hugging Face Spaces (Docker SDK, port 7860) and AWS App Runner / EC2.

FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    MPLBACKEND=Agg \
    STREAMLIT_SERVER_HEADLESS=true \
    STREAMLIT_SERVER_ADDRESS=0.0.0.0 \
    STREAMLIT_SERVER_PORT=7860 \
    STREAMLIT_BROWSER_GATHER_USAGE_STATS=false \
    HOME=/home/user

# Minimal system runtime libraries (OpenMP for scikit-learn/torch/shap + TLS certs)
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 ca-certificates \
    && rm -rf /var/lib/apt/lists/*

# Non-root UID 1000 user required by Hugging Face Spaces Docker SDK
RUN useradd -m -u 1000 user
WORKDIR /home/user/app

# Install CPU-only PyTorch wheels first so requirements.txt never pulls ~2 GB CUDA wheels
COPY requirements.txt ./
RUN pip install --no-cache-dir \
        --index-url https://download.pytorch.org/whl/cpu \
        "torch>=2.2" "torchvision>=0.17" \
    && pip install --no-cache-dir \
        --extra-index-url https://download.pytorch.org/whl/cpu \
        -r requirements.txt

# Copy repository files (filtered by .dockerignore) and install package cleanly
COPY --chown=user:user . ./
RUN pip install --no-cache-dir -e . --no-deps \
    && mkdir -p /home/user/app/.cache/checkpoints /home/user/app/outputs/checkpoints \
    && chown -R user:user /home/user/app

USER user

EXPOSE 7860

HEALTHCHECK --interval=30s --timeout=10s --start-period=30s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:7860/_stcore/health', timeout=5)" || exit 1

CMD ["streamlit", "run", "app/demo.py", "--server.port=7860", "--server.address=0.0.0.0", "--server.headless=true"]
