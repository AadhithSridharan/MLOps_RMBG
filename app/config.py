from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore", protected_namespaces=())

    hf_token: str | None = None
    model_id: str = "briaai/RMBG-2.0"
    # Local folder holding the model files. If empty/missing, the model is downloaded here.
    # On Azure ML this will point at the mounted model asset (AZUREML_MODEL_DIR).
    model_dir: Path = Path("/models/RMBG-2.0")
    device: str = "auto"  # auto | cuda | cpu
    image_size: int = 1024
    max_upload_mb: int = 20


@lru_cache
def get_settings() -> Settings:
    return Settings()
