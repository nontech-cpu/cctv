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


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached backend settings instance."""
    return Settings()
