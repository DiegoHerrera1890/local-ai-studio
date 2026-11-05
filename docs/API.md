# HTTP API

Start the server with `local-ai-studio`. Interactive documentation is at <http://127.0.0.1:8000/docs>.

The server listens only on `127.0.0.1` and handles one heavy job at a time; other requests wait in a queue.

## Plan a job without running it

```bash
curl -X POST http://127.0.0.1:8000/api/plan -H "Content-Type: application/json" \
  -d '{"model": "wan2.2-ti2v-5b", "width": 832, "height": 480, "frames": 97}'
```

If it fits, you get the `strategy`, `estimate_total`, `gpu_gib`, `ram_gib` and notes. If it doesn't, you get `"feasible": false`, the `error`, `needed_gb` and `available_gb`.

## Generate an image

`POST /api/image`

| Field | Required | Default | Meaning |
|---|---|---|---|
| `prompt` | yes | | What to generate, or what to change in the reference image |
| `init_image` | no | | Reference image: the `url` returned by `/api/upload` |
| `width`, `height` | no | 1024 | Size in pixels (multiples of 16) |
| `steps` | no | 40 | Quality; 12 to 20 is good for quick tests |
| `seed` | no | random | Repeat a result |
| `output_name` | no | random | File name (`.png`, `.jpg`, `.webp`) |
| `output_dir` | no | outputs folder | Needs `LAIS_ALLOW_EXTERNAL_PATHS=1` |
| `model` | no | `qwen-image-2.1` | Image model |

Success: `{"ok": true, "url": "...", "path": "...", "seconds": 95.3, "plan": {...}}`. Failure: `{"error": "..."}`.

## Generate a video

`POST /api/video`

| Field | Required | Default | Meaning |
|---|---|---|---|
| `prompt` | yes | | What should happen |
| `init_image` | no | | Start image, from `/api/upload` |
| `width`, `height` | no | 832, 480 | Size in pixels |
| `frames` | no | 97 | Must be 4k+1; 97 is 4 s at 24 fps |
| `steps` | no | 15 | Quality |
| `fps` | no | 24 | Frames per second |
| `seed` | no | random | Repeat a result |

## Other endpoints

| Endpoint | Purpose |
|---|---|
| `POST /api/upload` | Upload a reference image (png, jpg, webp; 32 MB maximum) |
| `POST /api/code`, `POST /api/code/stream` | Generate text with a local Ollama model |
| `GET /api/budget` | Current VRAM and RAM |
| `GET /api/models` | Known models and those installed in Ollama |
| `GET /api/loaded` | Models currently in memory |
| `POST /api/unload` | Free a model from memory |
| `GET /api/health` | Server, GPU and Ollama status |
| `WS /ws/metrics` | VRAM and RAM every second |

## Command-line client

`scripts/api_image.py` generates one image and prints where it was saved, which makes it easy to chain from other programs:

```bash
python scripts/api_image.py "a watercolor fox" --steps 20 --name fox.png
```

It prints `OK <path>  (<seconds> s)` or `ERROR <message>`.

Using your own folders with `--image` or `--out-dir` requires starting the server with `LAIS_ALLOW_EXTERNAL_PATHS=1`. Any program on your computer can then read images from and write files to those locations through the API, so leave it off unless you need it.

## Batch jobs

`scripts/lote_imagenes.bat` and `scripts/lote_video.bat` (Windows only for now) run long resumable batches from a JSON file, and restart after a crash or when memory runs low. The expected JSON keys are in `scripts/lote_imagenes.py` and `scripts/lote_video.py`.
