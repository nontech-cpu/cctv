"""Application configuration loaded from environment / .env."""

from functools import lru_cache
from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT_ENV_PATH = Path(__file__).resolve().parents[2] / ".env"


class Settings(BaseSettings):
    """Runtime settings for the FastAPI backend."""

    model_config = SettingsConfigDict(
        env_file=str(ROOT_ENV_PATH) if ROOT_ENV_PATH.exists() else ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    database_url: str = "sqlite:///./cctv_monitor.db"
    backend_host: str = "0.0.0.0"
    backend_port: int = 8000
    default_camera_source: str = "0"
    default_camera_name: str = "Main Dining Camera"
    default_camera_location: str = "Main Floor"
    license_enforcement: str = "optional"
    license_key: str = "DINESTROOM-DEV-LOCAL-2026"
    cors_origins: str = "*"
    telegram_enabled: bool = False
    telegram_bot_token: str = ""
    telegram_chat_id: str = ""
    telegram_attendance_only: bool = True

    # Virtual Try-On & Modal Serverless GPU Configuration
    backend_public_url: str = "http://localhost:8000"
    tryon_storage_backend: str = "local"  # local | s3
    tryon_media_dir: str = "./tryon_media"
    s3_endpoint_url: str = ""
    s3_region: str = "auto"
    s3_bucket_name: str = ""
    s3_access_key_id: str = ""
    s3_secret_access_key: str = ""
    s3_public_base_url: str = ""
    s3_presign_ttl_seconds: int = 900
    modal_tryon_dispatch_url: str = ""
    modal_auth_token: str = ""
    tryon_webhook_secret: str = "dev-tryon-webhook-secret"
    tryon_inference_steps: int = 32
    tryon_guidance_scale: float = 2.5
    tryon_max_upload_mb: int = 15
    tryon_max_model_upload_mb: int = 50
    tryon_allowed_categories: str = "upper_body,lower_body,full_body,overall"
    tryon_colab_notebook_url: str = (
        "https://colab.research.google.com/github/nontech-cpu/cctv/blob/main/ai-worker/VisionOps_TryOn_Colab.ipynb"
    )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached backend settings instance."""
    return Settings()
