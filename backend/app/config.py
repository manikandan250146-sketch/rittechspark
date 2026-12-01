from __future__ import annotations

import logging
from pathlib import Path
from typing import List

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


BACKEND_ROOT = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    """Application configuration loaded from environment variables and .env."""

    model_config = SettingsConfigDict(
        env_file=str(BACKEND_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_env: str = "development"
    app_host: str = "127.0.0.1"
    app_port: int = 8000
    log_level: str = "INFO"

    database_path: str = "./data/floodguard.db"
    upload_dir: str = "./data/uploads"
    output_dir: str = "./data/outputs"
    sample_dir: str = "./sample_data"

    yolo_model_primary: str = "yolov8n.pt"
    yolo_model_fallback: str = "yolov8n.pt"
    yolo_confidence_threshold: float = Field(default=0.25, ge=0.05, le=0.95)
    yolo_iou_threshold: float = Field(default=0.45, ge=0.1, le=0.95)
    video_sample_fps: float = Field(default=1.0, ge=0.2, le=10.0)
    max_video_frames: int = Field(default=45, ge=1, le=300)

    sentinel_hub_client_id: str = ""
    sentinel_hub_client_secret: str = ""
    nasa_firms_map_key: str = ""
    bhuvan_api_key: str = ""

    cors_origins: str = "http://localhost:5173,http://127.0.0.1:5173"

    def resolve_path(self, raw_path: str) -> Path:
        p = Path(raw_path)
        return p if p.is_absolute() else (BACKEND_ROOT / p).resolve()

    @property
    def db_file(self) -> Path:
        return self.resolve_path(self.database_path)

    @property
    def uploads_path(self) -> Path:
        return self.resolve_path(self.upload_dir)

    @property
    def outputs_path(self) -> Path:
        return self.resolve_path(self.output_dir)

    @property
    def samples_path(self) -> Path:
        return self.resolve_path(self.sample_dir)

    @property
    def cors_origin_list(self) -> List[str]:
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]

    def ensure_directories(self) -> None:
        self.db_file.parent.mkdir(parents=True, exist_ok=True)
        self.uploads_path.mkdir(parents=True, exist_ok=True)
        self.outputs_path.mkdir(parents=True, exist_ok=True)
        self.samples_path.mkdir(parents=True, exist_ok=True)

    def safe_public_dict(self) -> dict:
        """Return configuration suitable for UI display without exposing secrets."""
        return {
            "app_env": self.app_env,
            "yolo_model_primary": self.yolo_model_primary,
            "yolo_model_fallback": self.yolo_model_fallback,
            "yolo_confidence_threshold": self.yolo_confidence_threshold,
            "yolo_iou_threshold": self.yolo_iou_threshold,
            "video_sample_fps": self.video_sample_fps,
            "max_video_frames": self.max_video_frames,
            "integrations_configured": {
                "sentinel_hub": bool(self.sentinel_hub_client_id and self.sentinel_hub_client_secret),
                "nasa_firms": bool(self.nasa_firms_map_key),
                "bhuvan": bool(self.bhuvan_api_key),
                "openstreetmap_overpass": True,
                "open_meteo_weather": True,
            },
        }


settings = Settings()
settings.ensure_directories()


def configure_logging() -> logging.Logger:
    logging.basicConfig(
        level=getattr(logging, settings.log_level.upper(), logging.INFO),
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    )
    return logging.getLogger("floodguard")
    

logger = configure_logging()
