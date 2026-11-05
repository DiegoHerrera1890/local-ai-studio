# Contributing

Thanks for helping! You don't need to write code to make a real difference.

## Easy ways to help

- **Share a benchmark.** Results from other GPUs are what the estimator needs most. Open a [benchmark issue](../../issues/new?template=benchmark.yml).
- **Report a wrong estimate.** A job that was planned but crashed, or one that was refused but would have fit, is very useful.
- **Try it on Linux.** It has only been tested on Windows so far.
- **Pick a `good first issue`** and comment that you're taking it.

## Set up

```bash
git clone https://github.com/DiegoHerrera1890/local-ai-studio.git
cd local-ai-studio
python -m venv .venv
.venv\Scripts\activate            # Linux/macOS: source .venv/bin/activate
pip install -e ".[web,dev]"
git config core.hooksPath .githooks
```

## Test

```bash
python -m pytest -q -m "not live"     # no GPU or model downloads needed
python -m pytest -q -m live           # needs Ollama running
python tools/check_leaks.py           # looks for secrets and personal data
```

Tests that need torch skip themselves if it isn't installed.

## Pull requests

1. Keep each one focused on a single change, and open an issue first for large ones.
2. Add a test for new behavior. Core logic in `src/lais/core` must stay free of I/O and GPU code.
3. To add a model: add its `ModelSpec` to the registry in `server.py` with real measured sizes, write an adapter in `adapters/`, and include your benchmark numbers.
4. Never hard-code a path. Use `lais.config`.
5. Don't commit weights, generated media, logs or `.env` files.

The hook and CI run the leak checker on every change. If it flags something harmless, add the comment `leakcheck: allow` on that line.

## Be kind

Be respectful and assume good intent. Harassment isn't tolerated, and maintainers may remove comments or block people to keep this a welcoming place.
