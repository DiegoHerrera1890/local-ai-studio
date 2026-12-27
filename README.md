<div align="center">

# 🛠️ Local AI Studio

**Generate images and video on an 8 GB GPU, and know it will fit before you press Run.**

Local AI Studio estimates a job's VRAM and RAM from your live free memory, picks the offload strategy that fits, and refuses the job with a clear explanation if nothing does. No node graph, no account, no cloud.

[![CI](https://github.com/DiegoHerrera1890/local-ai-studio/actions/workflows/ci.yml/badge.svg)](https://github.com/DiegoHerrera1890/local-ai-studio/actions/workflows/ci.yml)
[![License: Apache 2.0](https://img.shields.io/badge/license-Apache%202.0-blue.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](pyproject.toml)
[![Status: alpha](https://img.shields.io/badge/status-alpha-orange.svg)](#roadmap)

[Quick start](#quick-start) · [What it can do](#what-it-can-do) · [Benchmarks](#measured-on-a-laptop) · [API](docs/API.md) · [Contribute](CONTRIBUTING.md)

<br>

<img src="docs/assets/gallery-1.jpg" width="49%" alt="Red mountains with a glowing river"> <img src="docs/assets/gallery-2.jpg" width="49%" alt="Giant crack in a red desert, full of light">
<img src="docs/assets/gallery-3.jpg" width="49%" alt="Anime street between stone walls and modern buildings"> <img src="docs/assets/gallery-4.jpg" width="49%" alt="Earth oven with food wrapped in leaves">

<sub>Generated locally with Local AI Studio and Qwen-Image 2.1 on a laptop RTX 5060 (8 GB).</sub>

</div>

## Image to video, on the same laptop

<table>
<tr>
<td align="center"><img src="docs/assets/sample-image.jpg" width="320" alt="Generated purple thistle"><br><sub>Image: Qwen-Image 2.1</sub></td>
<td align="center"><img src="docs/assets/sample-video.gif" width="430" alt="A bee landing on the thistle"><br><sub>4 s video from that image: Wan 2.2 TI2V-5B, 5.2 GB peak VRAM</sub></td>
</tr>
</table>

## The interface

<div align="center"><img src="docs/assets/ui.png" width="90%" alt="Local AI Studio web interface with live memory gauges and the anti-OOM plan"></div>

## Why it exists

Modern image and video models want more memory than most GPUs have. Usually you find out when the run crashes, sometimes minutes in.

Local AI Studio makes that decision first:

```mermaid
flowchart LR
    A[Your job<br>model, size, frames] --> B[Estimate<br>weights + activations]
    C[Live free<br>VRAM + RAM] --> D{Does it fit?}
    B --> D
    D -->|Fully in VRAM| E[full_gpu]
    D -->|Modules can swap| F[model_cpu_offload]
    D -->|Only piece by piece| G[sequential_offload]
    D -->|No| H[Refused, with<br>the numbers]
```

## What it can do

- 🧮 **Memory plan before loading.** See the estimated VRAM and RAM split for any job, from the UI or `POST /api/plan`.
- 📊 **Live gauges.** VRAM and RAM update every second, along with the models currently in memory, and one click unloads them.
- 🖼️ **Images.** Text-to-image and image editing with Qwen-Image 2.1.
- 🎬 **Video.** Text-to-video and image-to-video with Wan 2.2 TI2V-5B.
- 🪶 **Low-memory Wan mode.** A rewritten attention and modulation path, with a test that checks its output matches the original.
- 📦 **Reuses ComfyUI weights.** It reads ComfyUI's folder layout and its int8 ConvRot files, so you don't need a second copy of your models.
- 🔒 **One heavy job at a time.** A GPU lease stops an image job and a video job from colliding.
- 💻 **Ollama included.** Plan for and call local coding models through the same API.
- 🔌 **Small HTTP API.** Script long batches and chain images into other tools.

Nothing you generate leaves your machine. The server listens on `127.0.0.1` only and there is no telemetry.

## Quick start

You need Python 3.11+. This first part installs the interface and the memory planner, with no large downloads.

```bash
git clone https://github.com/DiegoHerrera1890/local-ai-studio.git
cd local-ai-studio
python -m venv .venv
.venv\Scripts\activate            # Linux/macOS: source .venv/bin/activate
pip install -e ".[web]"
local-ai-studio
```

Open <http://127.0.0.1:8000> and press **Show plan**.

### Enable image and video generation

You need an NVIDIA GPU. Adjust the CUDA version in the first line to match your driver.

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu130
pip install -e ".[web,infer]"
pip install -U "git+https://github.com/huggingface/diffusers"   # Qwen-Image 2.1 needs diffusers main

python scripts/download_models.py          # Qwen-Image 2.1, about 17.3 GB
python scripts/download_models.py --wan    # also Wan 2.2 TI2V-5B, about 11.6 GB more
```

The low-memory Wan mode patches diffusers internals and was written against `0.41.0.dev0`. If a newer version changes that code, `tests/test_wan_lowmem.py` will fail.

### Already have ComfyUI?

Point Local AI Studio at your models folder before starting it:

```bash
set LAIS_MODELS_DIR=<path-to>/ComfyUI/models      # PowerShell: $env:LAIS_MODELS_DIR = "<path-to>/ComfyUI/models"
```

It looks for files in `diffusion_models/`, `text_encoders/` and `vae/`.

## Measured on a laptop

RTX 5060 Laptop (8 GB VRAM) and 32 GB RAM. These are single runs on one machine, so treat them as a guide. [Share yours!](../../issues/new?template=benchmark.yml)

| Job | Steps | Generation time | Peak VRAM | Result |
|---|---:|---:|---:|---|
| Image, 1024×1024 | 40 | about 2.3 min | | ✅ |
| Image, 1024×1024 | 4 | 22 s | 2.2 GB | ✅ |
| Image, 2048×2048 | 4 | 82 s | 3.9 GB | ✅ |
| Image, 2560×2560 | 4 | 165 s | 5.1 GB | ✅ |
| Image, 3072×3072 | 4 | | | ❌ driver error |
| Image to video, 832×480, 97 frames (4 s) | 15 | 7 min | 5.2 GB | ✅ |
| Video, 832×480, 161 frames (6.7 s) | 4 | 5.6 min | 6.1 GB | ✅ |
| Video, 832×480, 241 frames (10 s) | 4 | | | ❌ driver error |
| Video, 1280×704, 49 frames (2 s) | 4 | 3.7 min | 5.1 GB | ✅ |
| Video, 1280×704, 81 frames (3.4 s) | 4 | | | ❌ driver error |

Four steps is a stress test, not a quality setting. Loading a model adds about 30 s the first time. The process also uses about 18 GB of system RAM with Qwen-Image and about 12 GB with Wan.

> [!NOTE]
> The failed runs show what's still missing: a job can pass the estimate and still fail in the driver. Better calibration is the most useful thing you could help with.

## Local AI Studio or ComfyUI?

[ComfyUI](https://github.com/comfyanonymous/ComfyUI) is excellent, and this project uses its weight files. They solve different problems:

| Choose | When you want |
|---|---|
| **ComfyUI** | Node graphs, custom workflows, a huge ecosystem and many supported models |
| **Local AI Studio** | A memory answer before running, a one-page UI, and a small Python codebase with a simple API |

## How the code is organized

The core decides what to do and knows nothing about any backend, so the anti-OOM logic can be tested without a GPU.

```
src/lais/
  core/        estimator and offload policy (pure logic, no I/O)
  ports/       interfaces for metrics, LLMs and images
  adapters/    Ollama, Qwen-Image, Wan, ComfyUI formats, RAM/VRAM metrics
  app/         orchestrator, GPU lease, fallback ladder
  interfaces/  FastAPI server and web UI
  config.py    every path and URL, set by environment variables
scripts/       model download, batch jobs, benchmarks
tools/         leak checker used by the pre-commit hook and CI
```

## Configuration

Everything is optional.

| Variable | Default | Meaning |
|---|---|---|
| `LAIS_HOME` | `~/.local-ai-studio` | Base folder for all data |
| `LAIS_MODELS_DIR` | `$LAIS_HOME/models` | Model weights |
| `LAIS_OUTPUTS_DIR` | `$LAIS_HOME/outputs` | Generated files |
| `LAIS_UPLOADS_DIR` | `$LAIS_HOME/uploads` | Reference images |
| `LAIS_OLLAMA_URL` | `http://127.0.0.1:11434` | Ollama server |
| `LAIS_ALLOWED_HOSTS` | empty | Extra accepted `Host` headers |
| `LAIS_ALLOW_EXTERNAL_PATHS` | `0` | `1` lets the API read and write outside its data folders |

## Roadmap

Early days, and plenty of room to shape it. Tested only on Windows with one NVIDIA GPU so far.

- [ ] Connect the fallback ladder to the server, so a job that doesn't fit retries smaller (`app/ladder.py` exists and is tested)
- [ ] Calibrate the estimator from more GPUs, so it catches the failures above
- [ ] Confirm Linux support, and make batch scripts cross-platform
- [ ] Docker image
- [ ] Add a code tab to the UI (the API already works)
- [ ] More models: FLUX, SDXL and others
- [ ] Translate the remaining Spanish code comments to English

## Running with Docker (NVIDIA GPU)

### Prerequisites
- Docker Engine
- [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html) installed on the host

### Build the image
```bash: docker build -t lais-app .```

### Run the container
Mount your local model weights directory to `/models` (read-only via `LAIS_MODELS_DIR`) and a local directory for generated outputs (`LAIS_OUTPUTS_DIR`).

> **Security note:** This API has no authentication. Always publish the port on loopback only (`-p 127.0.0.1:8000:8000`), never `-p 8000:8000`, so it is not exposed to your local network or the internet.

```bash
docker run --rm --gpus all \
  -p 127.0.0.1:8000:8000 \
  -e LAIS_MODELS_DIR=/models \
  -e LAIS_OUTPUTS_DIR=/app/outputs \
  -v /path/to/your/models:/models:ro \
  -v /path/to/your/outputs:/app/outputs \
  lais-app
```

Open `http://127.0.0.1:8000` in your browser once the server starts.

## Contributing

Bug reports, benchmarks from your GPU and pull requests are all welcome. See [CONTRIBUTING.md](CONTRIBUTING.md), or pick something labeled `good first issue`. Sharing a benchmark takes five minutes and needs no coding.

## Security

The API has no login, so keep it on `127.0.0.1` and never expose it to a network. To report a vulnerability, see [SECURITY.md](SECURITY.md).

## License and credits

The code is under the [Apache 2.0 license](LICENSE). Model weights aren't included and have their own licenses, so check them before commercial use. You are responsible for what you generate.

Built on [diffusers](https://github.com/huggingface/diffusers), [PyTorch](https://pytorch.org), [FastAPI](https://fastapi.tiangolo.com) and [Ollama](https://ollama.com). Thanks to the ComfyUI team for the repackaged weights and `comfy_kitchen` (see [NOTICE](NOTICE)), and to the Qwen and Wan teams for their models.

<div align="center"><br>

**If this got a model running on your GPU, a ⭐ helps others find it.**

</div>



