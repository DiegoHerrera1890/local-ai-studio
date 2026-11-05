"""Web layer tests using FastAPI's TestClient (no running server, no model loaded)."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from lais.core.models import MemoryBudget
from lais.interfaces.web.server import create_app


class RoomyMetrics:
    """A fixed, generous machine, so results do not depend on the PC running the tests."""

    def snapshot(self) -> MemoryBudget:
        return MemoryBudget(total_vram_gib=8, free_vram_gib=8, total_ram_gib=128, free_ram_gib=128)


client = TestClient(create_app(RoomyMetrics()), base_url="http://127.0.0.1")


def test_health_ok() -> None:
    r = client.get("/api/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert "gpu" in body


def test_budget_reports_ram() -> None:
    b = client.get("/api/budget").json()
    assert b["ram_total"] > 0
    assert b["ram_used"] >= 0


def test_plan_code_endpoint() -> None:
    r = client.post("/api/plan", json={"model": "qwen3-coder:30b", "ctx_len": 8192})
    p = r.json()
    assert "strategy" in p
    assert p["estimate_total"] > 0


def test_plan_unknown_model() -> None:
    p = client.post("/api/plan", json={"model": "does-not-exist"}).json()
    assert "error" in p


def test_image_endpoint_requires_prompt() -> None:
    assert client.post("/api/image", json={}).status_code == 422


def test_image_endpoint_unknown_model() -> None:
    p = client.post("/api/image", json={"model": "no-existe", "prompt": "x"}).json()
    assert "error" in p


def test_ws_metrics_streams_budget() -> None:
    with client.websocket_connect("ws://127.0.0.1/ws/metrics") as ws:
        data = ws.receive_json()
        assert data["ram_total"] > 0
        assert "vram_total" in data


def test_index_served() -> None:
    r = client.get("/")
    assert r.status_code == 200
    assert "Local AI Studio" in r.text


# --- security: each of these fails before any model is loaded ------------------


@pytest.mark.parametrize("path", ["/etc/passwd.png", "C:/Windows/secret.png", "/home/someone/photo.jpg"])
def test_reference_outside_uploads_is_refused(path: str, tmp_path) -> None:  # type: ignore[no-untyped-def]
    p = client.post("/api/image", json={"prompt": "x", "width": 256, "height": 256, "steps": 1,
                                        "init_image": path}).json()
    assert "error" in p
    assert "ok" not in p


def test_output_dir_is_refused_by_default(tmp_path) -> None:  # type: ignore[no-untyped-def]
    target = tmp_path / "written-by-api"
    p = client.post("/api/image", json={"prompt": "x", "output_dir": str(target)}).json()
    assert "output_dir is disabled" in p["error"]
    assert not target.exists()


@pytest.mark.parametrize("name", ["evil.html", "evil.svg", "evil.exe", "evil.png.html", "noextension"])
def test_upload_refuses_non_images(name: str) -> None:
    r = client.post("/api/upload", files={"file": (name, b"<script>alert(1)</script>")})
    assert "unsupported file type" in r.json()["error"]


def test_upload_accepts_image_and_ignores_client_filename() -> None:
    r = client.post("/api/upload", files={"file": ("../../evil.png", b"\x89PNG")}).json()
    assert r["ok"] is True
    assert "evil" not in r["url"]
    assert client.get(r["url"]).status_code == 200


def test_foreign_host_is_refused() -> None:
    # DNS rebinding: a malicious domain resolving to 127.0.0.1.
    assert client.get("/api/health", headers={"host": "evil.example"}).status_code == 400


def test_foreign_origin_is_refused() -> None:
    r = client.post("/api/plan", json={"model": "x"}, headers={"origin": "https://evil.example"})
    assert r.status_code == 403
    upload = client.post("/api/upload", files={"file": ("a.png", b"x")},
                         headers={"origin": "https://evil.example"})
    assert upload.status_code == 403


def test_same_origin_is_allowed() -> None:
    r = client.get("/api/health", headers={"origin": "http://127.0.0.1"})
    assert r.status_code == 200


def test_foreign_origin_websocket_is_refused() -> None:
    with pytest.raises(WebSocketDisconnect):
        with client.websocket_connect("ws://127.0.0.1/ws/metrics", headers={"origin": "https://evil.example"}):
            pass


def test_no_machine_specific_defaults(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:  # type: ignore[no-untyped-def]
    from lais import config
    from lais.adapters.qwen_image21 import QwenImage21Assets

    monkeypatch.setenv("LAIS_MODELS_DIR", str(tmp_path))
    assert config.models_dir() == tmp_path
    assert QwenImage21Assets.default().vae.is_relative_to(tmp_path)
