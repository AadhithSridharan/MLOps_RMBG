"""Download RMBG-2.0 from Hugging Face into a local folder.

Usage:  python -m app.download [--dir PATH]
"""

import argparse
import logging
from pathlib import Path

from huggingface_hub import snapshot_download

from app.config import get_settings

log = logging.getLogger(__name__)

# Only what PyTorch inference needs (skips the ONNX exports and duplicate .bin weights).
ALLOW_PATTERNS = ["*.py", "*.json", "model.safetensors"]


def is_model_present(model_dir: Path) -> bool:
    return (model_dir / "config.json").exists() and (model_dir / "model.safetensors").exists()


def ensure_model(
    model_dir: Path, model_id: str, token: str | None, revision: str | None = None
) -> Path:
    if is_model_present(model_dir):
        log.info("Model already present at %s", model_dir)
        return model_dir
    if not token:
        raise RuntimeError(
            f"Model not found at {model_dir} and HF_TOKEN is not set. "
            "RMBG-2.0 is a gated model, so a Hugging Face token is required to download it."
        )
    log.info("Downloading %s@%s to %s ...", model_id, revision or "latest", model_dir)
    model_dir.mkdir(parents=True, exist_ok=True)
    snapshot_download(
        repo_id=model_id,
        revision=revision,
        local_dir=model_dir,
        token=token,
        allow_patterns=ALLOW_PATTERNS,
    )
    log.info("Download complete")
    return model_dir


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    s = get_settings()
    parser = argparse.ArgumentParser()
    parser.add_argument("--dir", type=Path, default=s.model_dir)
    args = parser.parse_args()
    ensure_model(args.dir, s.model_id, s.hf_token, s.model_revision)


if __name__ == "__main__":
    main()
