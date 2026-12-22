# RMBG-2.0 Background Removal API

FastAPI service wrapping [briaai/RMBG-2.0](https://huggingface.co/briaai/RMBG-2.0), packaged as a Docker image.

> RMBG-2.0 is licensed CC BY-NC 4.0 (non-commercial). Fine for learning; commercial use needs a license from BRIA.

## Setup

1. Accept the model terms on the Hugging Face model page (it's gated).
2. `cp .env.example .env` and set `HF_TOKEN`.

## Run locally (Docker, GPU)

```bash
docker compose up --build
```

On first start the model (~900 MB) downloads into `./models/RMBG-2.0` (mounted into the container), so later starts are fast.
The model is kept out of the image on purpose: on Azure ML it will come from the model registry instead.

CPU-only image: `docker build --build-arg TORCH_INDEX=cpu -t rmbg-api:cpu .` and run without `--gpus`.

## Endpoints

| Method | Path | Purpose |
|---|---|---|
| GET | `/health` | Liveness: process is up |
| GET | `/ready` | Readiness: model loaded (503 until then) |
| GET | `/info` | Model, device, GPU, versions, load time |
| POST | `/remove-background` | Multipart upload → PNG. `?output=rgba` (default) or `mask` |
| POST | `/predict` | JSON `{image_base64, output}` → `{image_base64, width, height, inference_ms}` |

Interactive docs: http://localhost:8000/docs

```bash
curl -F "file=@photo.jpg" http://localhost:8000/remove-background -o cutout.png
python scripts/try_api.py photo.jpg
```

## Development

Python 3.11 (same as the image). torch is installed first from the CPU index, pinned in `requirements-torch.txt`:

```bash
py -3.11 -m venv .venv && .venv\Scripts\activate     # Windows
pip install -r requirements-torch.txt --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt -r requirements-dev.txt

ruff check . && ruff format --check .   # lint + formatting (ruff format . to fix)
pytest tests/unit                       # fast tests with a fake model, no weights needed
pytest tests/smoke -s                   # real model on samples/cats.jpg vs a golden mask (~1 min on CPU)
```

Integration tests run against the real container, with the model mounted the way Azure ML mounts it (PowerShell):

```powershell
docker build --build-arg TORCH_INDEX=cpu --build-arg GIT_SHA=local -t rmbg-api:local .
docker run -d --name rmbg-local -p 8000:8000 `
  -v "${PWD}/models:/var/azureml-app/azureml-models/rmbg-2/1:ro" `
  -e AZUREML_MODEL_DIR=/var/azureml-app/azureml-models/rmbg-2/1 -e DEVICE=cpu rmbg-api:local
pytest tests/integration -v          # skips if nothing is listening on localhost:8000
docker rm -f rmbg-local
```

CI (`.github/workflows/ci.yml`) runs all of this on every pull request and on pushes to `master`:
lint and unit tests first, then the smoke test and the Docker build + integration tests in parallel.

## Configuration (env vars)

| Var | Default | |
|---|---|---|
| `HF_TOKEN` | – | Needed only if the model must be downloaded |
| `MODEL_ID` | `briaai/RMBG-2.0` | |
| `MODEL_DIR` | `/models/RMBG-2.0` | Where the model is loaded from / downloaded to |
| `DEVICE` | `auto` | `auto`, `cuda` or `cpu` |
| `MAX_UPLOAD_MB` | `20` | |
