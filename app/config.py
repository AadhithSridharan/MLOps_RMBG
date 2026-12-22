import os
from functools import lru_cache
from pathlib import Path

from pydantic import model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore", protected_namespaces=())

    hf_token: str | None = None
    model_id: str = "briaai/RMBG-2.0"
    # Exact Hugging Face commit to download, so every download (laptop, CI, Docker) gets
    # byte-identical files even if the model repo is updated upstream.
    model_revision: str = "6a88d6a65119856a743be87ec1e6bee6f08e1f93"
    # Local folder holding the model files. If empty/missing, the model is downloaded here.
    # On Azure ML this will point at the mounted model asset (AZUREML_MODEL_DIR).
    model_dir: Path = Path("/models/RMBG-2.0")
    device: str = "auto"  # auto | cuda | cpu
    image_size: int = 1024
    max_upload_mb: int = 20
    # Git commit the running image was built from (set by the Docker build in CI).
    git_sha: str = "unknown"

    @model_validator(mode="after")
    def _use_azureml_model_dir(self) -> "Settings":
        # On an Azure ML online endpoint the registered model is mounted (read-only) at
        # $AZUREML_MODEL_DIR/<folder name it was registered from>, e.g. .../RMBG-2.0.
        # Use that mount instead of downloading from Hugging Face.
        azml = os.environ.get("AZUREML_MODEL_DIR")
        if not azml or (self.model_dir / "config.json").exists():
            return self
        root = Path(azml)
        found = (
            [root]
            if (root / "config.json").exists()
            else [p.parent for p in root.glob("*/config.json")]
        )
        if found:
            self.model_dir = found[0]
        return self


@lru_cache
def get_settings() -> Settings:
    return Settings()
