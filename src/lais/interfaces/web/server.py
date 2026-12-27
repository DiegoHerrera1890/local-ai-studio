"""FastAPI server for Local AI Studio.

Serves a single-page UI plus a small JSON API and a WebSocket that streams live
RAM/VRAM. Binds to 127.0.0.1 only (see run()). The heavy inference stack is
optional: code generation works through Ollama; image/video endpoints return a
clear error until the ``infer`` extra (torch+diffusers) is installed.

Security model: the API has no authentication, so it is only safe on loopback.
It rejects foreign Host headers (DNS rebinding) and foreign Origins (requests
sent by web pages you visit), only stores image uploads, and cannot touch paths
outside its data folders unless LAIS_ALLOW_EXTERNAL_PATHS=1. See SECURITY.md.
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from urllib.parse import urlparse

import uuid

from fastapi import FastAPI, File, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, PlainTextResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from starlette.middleware.trustedhost import TrustedHostMiddleware

from ... import config
from ...adapters.ollama_llm import OllamaLLM
from ...adapters.sys_metrics import SystemMetrics
from ...app.orchestrator import Orchestrator
from ...core.errors import BackendUnavailable, InsufficientMemory, ModelNotFound, OutOfMemoryDuringRun
from ...core.models import LLMArch, MemoryBudget, Modality, ModelSpec, OffloadPlan, Quant
from ...ports.metrics import MetricsProvider

_STATIC = Path(__file__).parent / "static"
_IMAGE_SUFFIXES = (".png", ".jpg", ".jpeg", ".webp")
_MAX_UPLOAD_BYTES = 32 * 1024 * 1024

# Known local models -> how to size them. Extend as you add models.
MODEL_REGISTRY: dict[str, ModelSpec] = {
    "qwen3-coder:30b": ModelSpec(
        "qwen3-coder:30b", Modality.CODE, 30.5, Quant.Q4_K_M,
        LLMArch(n_layers=48, n_kv_heads=4, head_dim=128, active_params_b=3.3),
    ),
    "qwen2.5:7b": ModelSpec(
        "qwen2.5:7b", Modality.CODE, 7.6, Quant.Q4_K_M,
        LLMArch(n_layers=28, n_kv_heads=4, head_dim=128),
    ),
    # Image: sizes are the real on-disk weights (int8/gguf), so the estimator is accurate.
    # Qwen-Image 2.1: DiT int8 (6.76) + codificador Qwen3-VL int8 (8.71) + VAE (0.63).
    "qwen-image-2.1": ModelSpec(
        "qwen-image-2.1", Modality.IMAGE, 7.0, Quant.INT8, weight_file_gib=16.1
    ),
    # Wan 2.2 TI2V-5B: transformer GGUF (3.20) + UMT5 fp8 (6.27) + VAE (1.31).
    "wan2.2-ti2v-5b": ModelSpec(
        "wan2.2-ti2v-5b", Modality.VIDEO, 5.0, Quant.Q4_K_M, weight_file_gib=10.8,
        # Con wan_lowmem la activación casi no crece: medido 5.2 GB de pico total en
        # 832x480x97 (≈0.03 por MP·fotograma latente); 0.05 deja margen.
        act_gib_per_mp_frame=0.05,
    ),
}


class PlanRequest(BaseModel):
    model: str
    ctx_len: int = 8192
    width: int = 1024
    height: int = 1024
    steps: int = 20
    frames: int = 1


class CodeRequest(BaseModel):
    model: str = "qwen2.5:7b"
    prompt: str = Field(min_length=1)
    max_tokens: int = 0  # 0 = unlimited (bounded only by the context window)


class UnloadRequest(BaseModel):
    model: str


class ImageRequest(BaseModel):
    model: str = "qwen-image-2.1"
    prompt: str = Field(min_length=1)
    width: int = 1024
    height: int = 1024
    steps: int = 40
    seed: int | None = None
    # img2img/edición: ruta absoluta de una imagen en disco, o nombre/URL de /api/upload
    init_image: str | None = None
    # Dónde guardar el resultado (opcional, requiere LAIS_ALLOW_EXTERNAL_PATHS=1).
    output_dir: str | None = None
    output_name: str | None = None  # p. ej. "escena_03.png"


class VideoRequest(BaseModel):
    model: str = "wan2.2-ti2v-5b"
    prompt: str = Field(min_length=1)
    width: int = 832
    height: int = 480
    frames: int = 97  # Wan: 4*k+1 fotogramas; 97 = 4 s a 24 fps
    steps: int = 15
    fps: int = 24
    seed: int | None = None
    init_image: str | None = None  # imagen→video: nombre o URL devuelto por /api/upload


def _budget_dict(b: MemoryBudget) -> dict[str, object]:
    return {
        "has_gpu": b.has_gpu,
        "vram_total": round(b.total_vram_gib, 2),
        "vram_free": round(b.free_vram_gib, 2),
        "vram_used": round(b.total_vram_gib - b.free_vram_gib, 2),
        "ram_total": round(b.total_ram_gib, 2),
        "ram_free": round(b.free_ram_gib, 2),
        "ram_used": round(b.total_ram_gib - b.free_ram_gib, 2),
    }


def _plan_dict(p: OffloadPlan) -> dict[str, object]:
    e = p.estimate
    return {
        "strategy": p.strategy.value,
        "feasible": p.feasible,
        "estimate_total": round(e.total_gib, 2),
        "weights": round(e.weights_gib, 2),
        "kv_cache": round(e.kv_cache_gib, 2),
        "activations": round(e.activations_gib, 2),
        "overhead": round(e.overhead_gib, 2),
        "gpu_gib": round(p.gpu_gib, 2),
        "ram_gib": round(p.ram_gib, 2),
        "n_gpu_layers": p.n_gpu_layers,
        "vae_tiling": p.vae_tiling,
        "notes": list(p.notes),
    }


class SameOriginMiddleware:
    """Refuse browser requests sent by another site (CSRF, cross-site WebSocket).

    Browsers attach an Origin header to cross-site requests; non-browser clients
    such as scripts/api_image.py send none, so they are unaffected.
    """

    def __init__(self, app) -> None:  # type: ignore[no-untyped-def]
        self.app = app

    async def __call__(self, scope, receive, send) -> None:  # type: ignore[no-untyped-def]
        if scope["type"] in ("http", "websocket"):
            headers = dict(scope["headers"])
            origin = headers.get(b"origin", b"").decode("latin-1")
            host = headers.get(b"host", b"").decode("latin-1")
            if origin and urlparse(origin).netloc != host:
                if scope["type"] == "websocket":
                    await send({"type": "websocket.close", "code": 1008})
                else:
                    await PlainTextResponse("Cross-origin request refused", 403)(scope, receive, send)
                return
        await self.app(scope, receive, send)


def create_app(metrics: MetricsProvider | None = None) -> FastAPI:
    app = FastAPI(title="Local AI Studio", version="0.1.0")
    app.add_middleware(SameOriginMiddleware)
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=config.allowed_hosts())
    _UPLOADS = config.uploads_dir()
    _OUTPUTS = config.outputs_dir()
    _UPLOADS.mkdir(parents=True, exist_ok=True)
    _OUTPUTS.mkdir(parents=True, exist_ok=True)
    metrics = metrics or SystemMetrics()
    orch = Orchestrator(metrics)
    llm = OllamaLLM(config.ollama_url())

    @app.get("/api/health")
    async def health() -> dict[str, object]:
        snap = metrics.snapshot()
        return {"status": "ok", "gpu": snap.has_gpu, "ollama": await llm.is_up()}

    @app.get("/api/budget")
    async def budget() -> dict[str, object]:
        return _budget_dict(metrics.snapshot())

    @app.get("/api/models")
    async def models() -> dict[str, object]:
        installed: list[str] = []
        try:
            installed = await llm.list_models()
        except BackendUnavailable:
            installed = []
        by_modality: dict[str, list[str]] = {"code": [], "image": [], "video": []}
        for name, spec in MODEL_REGISTRY.items():
            by_modality[spec.modality.value].append(name)
        return {
            "known": list(MODEL_REGISTRY),
            "by_modality": by_modality,
            "ollama_installed": installed,
        }

    @app.post("/api/plan")
    async def plan(req: PlanRequest) -> dict[str, object]:
        spec = MODEL_REGISTRY.get(req.model)
        if spec is None:
            return {"error": f"unknown model '{req.model}'"}
        # If this exact model is already resident in Ollama, a re-run reuses its
        # memory instead of allocating again -> it fits by definition.
        already_loaded = False
        if spec.modality is Modality.CODE:
            try:
                already_loaded = any(m["name"] == req.model for m in await llm.loaded_models())
            except BackendUnavailable:
                already_loaded = False
        try:
            if spec.modality is Modality.CODE:
                p = orch.plan_code(spec, req.ctx_len)
            else:
                p = orch.plan_image(
                    spec, width=req.width, height=req.height, steps=req.steps, frames=req.frames
                )
        except InsufficientMemory as e:
            if already_loaded:
                return {"feasible": True, "strategy": "already_loaded",
                        "estimate_total": round(e.needed_gb, 2),
                        "weights": 0.0, "kv_cache": 0.0, "activations": 0.0, "overhead": 0.0,
                        "gpu_gib": 0.0, "ram_gib": 0.0, "n_gpu_layers": None, "vae_tiling": False,
                        "notes": ["Model already loaded; a new request reuses that memory."]}
            return {"feasible": False, "error": str(e),
                    "needed_gb": round(e.needed_gb, 2), "available_gb": round(e.available_gb, 2)}
        d = _plan_dict(p)
        if already_loaded:
            d["notes"] = [*d["notes"], "Model already loaded (fast response)."]
        return d

    @app.post("/api/code")
    async def code(req: CodeRequest) -> dict[str, object]:
        if not await llm.is_up():
            return {"error": f"Ollama is not responding at {config.ollama_url()}"}
        try:
            out = await llm.generate(req.model, req.prompt, max_tokens=req.max_tokens)
        except BackendUnavailable as e:
            return {"error": str(e)}
        return {"output": out}

    @app.post("/api/code/stream")
    async def code_stream(req: CodeRequest) -> StreamingResponse:
        async def gen():  # type: ignore[no-untyped-def]
            if not await llm.is_up():
                yield f"[error] Ollama is not responding at {config.ollama_url()}"
                return
            try:
                async for piece in llm.generate_stream(
                    req.model, req.prompt, max_tokens=req.max_tokens
                ):
                    yield piece
            except BackendUnavailable as e:
                yield f"\n[error] {e}"

        return StreamingResponse(gen(), media_type="text/plain; charset=utf-8")

    @app.get("/api/loaded")
    async def loaded() -> dict[str, object]:
        try:
            models = await llm.loaded_models()
        except BackendUnavailable:
            models = []
        if heavy_state["name"] is not None:
            models = [*models, _heavy_usage()]
        return {"models": models}

    @app.post("/api/unload")
    async def unload(req: UnloadRequest) -> dict[str, object]:
        if req.model == heavy_state["name"]:
            # Espera a que termine una generación en curso antes de descargar.
            async with orch.lease.acquire():
                await asyncio.to_thread(_unload_heavy)
            return {"ok": True, "unloaded": req.model}
        try:
            await llm.unload(req.model)
        except BackendUnavailable as e:
            return {"error": str(e)}
        return {"ok": True, "unloaded": req.model}

    @app.post("/api/upload")
    async def upload(file: UploadFile = File(...)) -> dict[str, object]:
        """Save a reference image (for img2img / image->video) and return its URL."""
        suffix = Path(file.filename or "img.png").suffix.lower()
        if suffix not in _IMAGE_SUFFIXES:  # never store files a browser would execute (.html, .svg)
            return {"error": f"unsupported file type '{suffix}'; use {', '.join(_IMAGE_SUFFIXES)}"}
        data = await file.read(_MAX_UPLOAD_BYTES + 1)
        if len(data) > _MAX_UPLOAD_BYTES:
            return {"error": f"file larger than {_MAX_UPLOAD_BYTES // 1024 // 1024} MB"}
        name = f"{uuid.uuid4().hex}{suffix}"
        dest = _UPLOADS / name
        dest.write_bytes(data)
        return {"ok": True, "path": str(dest), "url": f"/uploads/{name}",
                "size_kb": round(len(data) / 1024, 1)}

    # UN solo modelo pesado (imagen o video) cargado a la vez: la RAM es justa
    # (Qwen-Image ~16 GB, Wan ~10 GB). Se mantiene entre peticiones (cargar cuesta
    # ~25-30 s) y se descarga al cambiar de modelo.
    heavy_state: dict[str, object] = {"name": None, "backend": None, "plan": None}

    async def _plan_heavy(spec: ModelSpec, **job: int) -> OffloadPlan:
        """Plan de memoria que tiene en cuenta el modelo pesado ya cargado.

        La RAM libre que mide el planificador NO incluye la que ocupa el propio
        modelo cargado: sin esto, la 2.ª imagen seguida se rechazaba por "falta de
        RAM" justo por el modelo que iba a reutilizar.
        """
        try:
            return orch.plan_image(spec, **job)
        except InsufficientMemory:
            if heavy_state["name"] == spec.name and heavy_state["plan"] is not None:
                return heavy_state["plan"]  # type: ignore[return-value]  # se reutiliza
            if heavy_state["name"] is None:
                raise
            # Hay OTRO modelo pesado cargado: se descarga y se vuelve a planificar.
            async with orch.lease.acquire():
                await asyncio.to_thread(_unload_heavy)
            return orch.plan_image(spec, **job)

    def _unload_heavy() -> None:
        backend = heavy_state["backend"]
        heavy_state.update(name=None, backend=None, plan=None)
        if backend is not None:
            backend.unload()  # type: ignore[attr-defined]

    def _heavy_usage() -> dict[str, object]:
        """Memoria del modelo de imagen/video cargado (este proceso), en GiB."""
        import psutil

        vram = 0.0
        try:
            import torch

            if torch.cuda.is_available():
                vram = torch.cuda.memory_reserved() / 1024**3
        except ImportError:
            pass
        ram = psutil.Process().memory_info().rss / 1024**3
        return {"name": heavy_state["name"], "vram_gib": round(vram, 1), "ram_gib": round(ram, 1)}

    def _get_backend(model: str, plan: OffloadPlan) -> object:
        if heavy_state["name"] == model and heavy_state["backend"] is not None:
            return heavy_state["backend"]
        _unload_heavy()
        if model == "qwen-image-2.1":
            from ...adapters.qwen_image21 import QwenImage21Assets, QwenImage21Image

            backend: object = QwenImage21Image(QwenImage21Assets.default(), _OUTPUTS)
        elif model == "wan2.2-ti2v-5b":
            from ...adapters.wan_video import Wan22Assets, Wan22Video

            backend = Wan22Video(Wan22Assets.default(), _OUTPUTS)
        else:
            raise BackendUnavailable(f"model not supported yet: {model}")
        backend.load(plan)  # type: ignore[attr-defined]
        heavy_state.update(name=model, backend=backend, plan=plan)
        return backend

    def _reference(name: str | None) -> Path | None:
        if not name:
            return None
        given = Path(name)
        if given.is_absolute() and not name.startswith("/uploads/"):
            resolved = given.resolve()
            inside_uploads = resolved.parent == _UPLOADS.resolve()
            if not inside_uploads and not config.allow_external_paths():
                raise ModelNotFound(
                    "paths outside the uploads folder are disabled; send the image to "
                    "/api/upload or set LAIS_ALLOW_EXTERNAL_PATHS=1"
                )
            if resolved.suffix.lower() not in _IMAGE_SUFFIXES or not resolved.is_file():
                raise ModelNotFound(f"reference image not found: {name}")
            return resolved
        path = _UPLOADS / given.name  # .name drops any directory part, so no "../" escape
        if not path.is_file():
            raise ModelNotFound(f"reference image not found: {name}")
        return path

    @app.post("/api/image")
    async def image(req: ImageRequest) -> dict[str, object]:
        spec = MODEL_REGISTRY.get(req.model)
        if spec is None or spec.modality is not Modality.IMAGE:
            return {"error": f"unknown image model: '{req.model}'"}
        if req.output_dir and not config.allow_external_paths():
            return {"error": "output_dir is disabled; set LAIS_ALLOW_EXTERNAL_PATHS=1 to enable it"}
        try:
            p = await _plan_heavy(spec, width=req.width, height=req.height, steps=req.steps)
        except InsufficientMemory as e:
            return {"error": str(e), "needed_gb": round(e.needed_gb, 2),
                    "available_gb": round(e.available_gb, 2)}
        out_dir = Path(req.output_dir) if req.output_dir else _OUTPUTS
        name = Path(req.output_name).name if req.output_name else f"{uuid.uuid4().hex[:12]}.png"
        if Path(name).suffix.lower() not in (".png", ".jpg", ".jpeg", ".webp"):
            name += ".png"
        started = asyncio.get_running_loop().time()
        async with orch.lease.acquire():
            try:
                init_image = _reference(req.init_image)
                out_dir.mkdir(parents=True, exist_ok=True)
                backend = await asyncio.to_thread(_get_backend, req.model, p)
                path = await asyncio.to_thread(
                    backend.generate,  # type: ignore[attr-defined]
                    req.prompt, width=req.width, height=req.height, steps=req.steps,
                    init_image=init_image, out_path=out_dir / name, seed=req.seed,
                )
            except (BackendUnavailable, OutOfMemoryDuringRun, ModelNotFound, OSError) as e:
                return {"error": str(e)}
        path = Path(path).resolve()
        url = f"/outputs/{path.name}" if path.parent == _OUTPUTS.resolve() else None
        return {"ok": True, "url": url, "path": str(path),
                "seconds": round(asyncio.get_running_loop().time() - started, 1),
                "plan": _plan_dict(p)}

    @app.post("/api/video")
    async def video(req: VideoRequest) -> dict[str, object]:
        spec = MODEL_REGISTRY.get(req.model)
        if spec is None or spec.modality is not Modality.VIDEO:
            return {"error": f"unknown video model: '{req.model}'"}
        try:
            p = await _plan_heavy(spec, width=req.width, height=req.height, steps=req.steps,
                                  frames=req.frames)
        except InsufficientMemory as e:
            return {"error": str(e), "needed_gb": round(e.needed_gb, 2),
                    "available_gb": round(e.available_gb, 2)}
        name = f"{uuid.uuid4().hex[:12]}.mp4"
        started = asyncio.get_running_loop().time()
        async with orch.lease.acquire():
            try:
                init_image = _reference(req.init_image)
                backend = await asyncio.to_thread(_get_backend, req.model, p)
                path = await asyncio.to_thread(
                    backend.generate,  # type: ignore[attr-defined]
                    req.prompt, width=req.width, height=req.height, frames=req.frames,
                    steps=req.steps, fps=req.fps, init_image=init_image,
                    out_path=_OUTPUTS / name, seed=req.seed,
                )
            except (BackendUnavailable, OutOfMemoryDuringRun, ModelNotFound) as e:
                return {"error": str(e)}
        return {"ok": True, "url": f"/outputs/{Path(path).name}", "path": str(path),
                "seconds": round(asyncio.get_running_loop().time() - started, 1),
                "plan": _plan_dict(p)}

    @app.websocket("/ws/metrics")
    async def ws_metrics(ws: WebSocket) -> None:
        await ws.accept()
        try:
            while True:
                await ws.send_json(_budget_dict(metrics.snapshot()))
                await asyncio.sleep(1.0)
        except WebSocketDisconnect:
            return

    @app.get("/")
    async def index() -> FileResponse:
        return FileResponse(_STATIC / "index.html")

    app.mount("/static", StaticFiles(directory=_STATIC), name="static")
    app.mount("/uploads", StaticFiles(directory=_UPLOADS), name="uploads")
    app.mount("/outputs", StaticFiles(directory=_OUTPUTS), name="outputs")
    return app


app = create_app()


def run(host: str | None = None, port: int | None = None) -> None:
    import os
    import uvicorn

    host = host or os.getenv("HOST", "127.0.0.1")
    port = port or int(os.getenv("PORT", "8000"))
    uvicorn.run(app, host=host, port=port)


if __name__ == "__main__":
    run()

