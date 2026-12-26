"""Environment configuration for the Vision Engine."""

from functools import lru_cache
from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict

VISION_ROOT_DIR = Path(__file__).resolve().parents[1]
ROOT_ENV_PATH = Path(__file__).resolve().parents[2] / ".env"
DEFAULT_MODELS_DIR = str(VISION_ROOT_DIR / "models")


class VisionSettings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=str(ROOT_ENV_PATH) if ROOT_ENV_PATH.exists() else ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    backend_url: str = "http://localhost:8000"
    backend_ws_url: str = "ws://localhost:8000"
    force_device: str = "auto"  # auto | cuda | openvino | mps | cpu
    model_cache_dir: str = DEFAULT_MODELS_DIR
    auto_hardware_tune: bool = True
    license_key: str = "VISIONOPS-OFFICE-2026"
    gemini_api_key: str = ""

    def resolved_model_cache_dir(self) -> str:
        raw = (self.model_cache_dir or "").strip()
        if not raw or raw in {"./models", "models", ".\\models"}:
            return DEFAULT_MODELS_DIR
        p = Path(raw)
        return str(p if p.is_absolute() else (VISION_ROOT_DIR / p).resolve())


@lru_cache(maxsize=1)
def get_vision_settings() -> VisionSettings:
    return VisionSettings()
