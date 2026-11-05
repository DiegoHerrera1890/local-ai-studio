"""The leak checker must catch what it promises. Fake secrets are assembled at runtime."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

_path = Path(__file__).resolve().parent.parent / "tools" / "check_leaks.py"
_spec = importlib.util.spec_from_file_location("check_leaks", _path)
assert _spec and _spec.loader
leaks = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(leaks)


def _scan(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, name: str, data: bytes, words=()) -> list[str]:  # type: ignore[no-untyped-def]
    monkeypatch.setattr(leaks, "ROOT", tmp_path)
    file = tmp_path / name
    file.write_bytes(data)
    return leaks.scan(file, list(words))


@pytest.mark.parametrize("content", [
    b"key = " + b"sk-" + b"a" * 30,
    b"token: " + b"ghp_" + b"b" * 30,
    b"hf = " + b"hf_" + b"c" * 30,
    b'password = "' + b"hunter2hunter2" + b'"',
    b"-----BEGIN RSA " + b"PRIVATE KEY-----",
    b"write to someone" + b"@gmail.com",
    b"models in " + b"D:" + b"\\AI\\models",
    b"see " + b"C:" + b"/Users/someone/file",
    b"/ho" + b"me/someone/data",
    b"printer at 192." + b"168.0.20",
])
def test_catches(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, content: bytes) -> None:
    assert _scan(tmp_path, monkeypatch, "a.py", content)


@pytest.mark.parametrize("content", [
    b"http://127.0.0.1:8000/docs",
    b"https://github.com/huggingface/diffusers",
    b"user" + b"@example.com",
    b"~/.local-ai-studio/models",
    b"key = " + b"sk-" + b"a" * 30 + b"  # leakcheck: allow",
])
def test_ignores(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, content: bytes) -> None:
    assert not _scan(tmp_path, monkeypatch, "a.py", content)


def test_private_words_match_in_any_case_and_in_binaries(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    assert _scan(tmp_path, monkeypatch, "a.bin", b"\x00\x01PrivateName\x00", [b"privatename"])


def test_allowed_phrase_exempts_only_that_phrase(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(leaks, "ROOT", tmp_path)
    file = tmp_path / "a.md"
    file.write_bytes(b"https://github.com/PrivateName99/project")
    assert not leaks.scan(file, [b"privatename"], [b"privatename99"])
    file.write_bytes(b"https://github.com/PrivateName99/project by PrivateName")
    assert leaks.scan(file, [b"privatename"], [b"privatename99"])


@pytest.mark.parametrize("name", [".env", "id_rsa", "model.safetensors", "server.log", "cert.pem", "notes.pdf"])
def test_forbidden_files(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, name: str) -> None:
    assert _scan(tmp_path, monkeypatch, name, b"x")


def test_png_with_metadata(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    assert _scan(tmp_path, monkeypatch, "a.png", b"\x89PNG\r\n\x1a\n....tEXtprompt")
