# Security

## Reporting a vulnerability

Please don't open a public issue. Use the **Report a vulnerability** button in this repository's **Security** tab, which sends a private report to the maintainers.

## Security model

Local AI Studio is built for one person on their own computer.

- **No authentication.** The server listens only on `127.0.0.1`. Don't bind it to `0.0.0.0` or forward its port: anyone who can reach it can use your GPU and read your generated files.
- **Requests from websites are refused.** Foreign `Origin` and `Host` headers are rejected, so a page you visit can't call the API, including through DNS rebinding.
- **Other local programs are trusted.** Any program running on your computer can call the API.
- **Uploads are limited to images** (png, jpg, webp) and get random file names.
- **The API stays inside its data folders** unless you set `LAIS_ALLOW_EXTERNAL_PATHS=1`. With it on, local programs can read image files anywhere and write generated images to any folder your user can access.
- **No telemetry.** The only outside connections are the ones you start: installing packages and downloading models from Hugging Face.

## Model files

Weights are loaded as `.safetensors` and `.gguf`, which don't execute code when read. Only download them from sources you trust.
