"""Runtime configuration, read from environment variables.

Nothing in this project may hard-code a machine-specific path. Everything that
touches the disk or the network goes through this module.

Variable                     Default                    Meaning
---------------------------  -------------------------  ---------------------------------
LAIS_HOME                    ~/.local-ai-studio         Base folder for all data
LAIS_MODELS_DIR              $LAIS_HOME/models          Weights, in ComfyUI's folder layout
LAIS_OUTPUTS_DIR             $LAIS_HOME/outputs         Generated images and videos
LAIS_UPLOADS_DIR             $LAIS_HOME/uploads         Reference images sent to the API
LAIS_OLLAMA_URL              http://127.0.0.1:11434     Ollama server
LAIS_ALLOWED_HOSTS           (empty)                    Extra Host headers, comma separated
LAIS_ALLOW_EXTERNAL_PATHS    0                          1 = API may use paths outside the data folders
"""

from __future__ import annotations

import os
from pathlib import Path


def _env_path(name: str, default: Path) -> Path:
    value = os.environ.get(name, "").strip()
    return Path(value).expanduser() if value else default


def home() -> Path:
    return _env_path("LAIS_HOME", Path.home() / ".local-ai-studio")


def models_dir() -> Path:
    return _env_path("LAIS_MODELS_DIR", home() / "models")


def outputs_dir() -> Path:
    return _env_path("LAIS_OUTPUTS_DIR", home() / "outputs")


def uploads_dir() -> Path:
    return _env_path("LAIS_UPLOADS_DIR", home() / "uploads")


def ollama_url() -> str:
    return os.environ.get("LAIS_OLLAMA_URL", "").strip() or "http://127.0.0.1:11434"


def allowed_hosts() -> list[str]:
    extra = os.environ.get("LAIS_ALLOWED_HOSTS", "")
    return ["127.0.0.1", "localhost", *(h.strip() for h in extra.split(",") if h.strip())]


def allow_external_paths() -> bool:
    """Off by default: the HTTP API has no authentication, so it must not be able
    to read or write arbitrary locations unless the owner explicitly opts in."""
    return os.environ.get("LAIS_ALLOW_EXTERNAL_PATHS", "").strip() == "1"
