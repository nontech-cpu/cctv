"""Environment configuration for the Vision Engine."""

from functools import lru_cache
from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT_ENV_PATH = Path(__file__).resolve().parents[2] / ".env"


class VisionSettings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=str(ROOT_ENV_PATH) if ROOT_ENV_PATH.exists() else ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    backend_url: str = "http://localhost:8000"
    backend_ws_url: str = "ws://localhost:8000"
    force_device: str = "auto"  # auto | cuda | openvino | mps | cpu
    model_cache_dir: str = "./models"
    license_key: str = "DINESTROOM-DEV-LOCAL-2026"


@lru_cache(maxsize=1)
def get_vision_settings() -> VisionSettings:
    return VisionSettings()
