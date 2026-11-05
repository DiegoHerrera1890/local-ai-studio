"""Ports: abstract interfaces (Protocols) the app depends on.

Adapters implement these; the application layer depends only on the Protocol,
never on a concrete backend. This is what makes Ollama<->vLLM or
diffusers<->ComfyUI swappable without touching core logic.
"""
