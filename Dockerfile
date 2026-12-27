FROM nvidia/cuda:13.5.1-runtime-ubuntu24.04

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    HOST=0.0.0.0 \
    LAIS_MODELS_DIR=/models \
    LAIS_OUTPUTS_DIR=/app/outputs \
    LAIS_UPLOADS_DIR=/app/uploads

# Install Python 3.12, pip, and git
RUN apt-get update && apt-get install -y --no-install-recommends \
    python3.12 \
    python3.12-venv \
    python3-pip \
    git \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY pyproject.toml .
COPY src/ ./src/

# Install the package with web + infer extras
RUN python3.12 -m pip install --no-cache-dir ".[web,infer]"

# Pin diffusers from main for reproducible builds 
RUN python3.12 -m pip install --no-cache-dir --force-reinstall --no-deps \
    "git+https://github.com/huggingface/diffusers.git@0fe91f0368fa636e43701120873fd4270a2e0915"

RUN mkdir -p /models /app/outputs /app/uploads

EXPOSE 8000

CMD ["local-ai-studio"]