"""
config.py — Centralised configuration management using Pydantic BaseSettings.

All values have sensible defaults but can be overridden via environment
variables or a .env file.  Import `settings` anywhere you need config.
"""

from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    # ── Application ───────────────────────────────────────────────────────────
    APP_NAME: str = "WasteVision AI — FastAPI Backend"
    APP_VERSION: str = "1.0.0"
    APP_DESCRIPTION: str = (
        "Production-ready inference API for the Automated Three-Stage Waste "
        "Classification System using EfficientNetB3 + CBAM + ELM Ensemble."
    )
    DEBUG: bool = False

    # ── Server ────────────────────────────────────────────────────────────────
    HOST: str = "0.0.0.0"
    PORT: int = 8000
    WORKERS: int = 1  # Keep at 1 — model is loaded once per process

    # ── CORS — comma-separated list of allowed origins ────────────────────────
    ALLOWED_ORIGINS: str = "*"

    # ── Artifact paths (relative to project root) ─────────────────────────────
    WEIGHTS_DIR: Path = Path("weights")
    MODEL_WEIGHTS: str = "best_accuracy.weights.h5"
    ELM_PATH: str = "elm_ensemble.pkl"
    SCALER_PATH: str = "feature_scaler.pkl"
    CLASS_INDICES_PATH: str = "class_indices.json"
    CALIBRATION_PATH: str = "calibration.json"   # Optional — missing → T=1.0

    # ── Model / inference ─────────────────────────────────────────────────────
    IMG_SIZE: int = 224          # Both height and width
    NUM_CLASSES: int = 36
    OOD_THRESHOLD: float = 0.30  # Below this confidence → Out-Of-Distribution
    OOD_ENTROPY_THRESHOLD: float = 0.92
    TTA_PASSES: int = 5          # Number of augmented passes for TTA mode

    # ── Logging ───────────────────────────────────────────────────────────────
    LOG_LEVEL: str = "INFO"
    LOG_FILE: Path = Path("logs/app.log")

    # ── Upload limits ─────────────────────────────────────────────────────────
    MAX_UPLOAD_SIZE_MB: int = 10
    ALLOWED_EXTENSIONS: list[str] = ["jpg", "jpeg", "png", "webp", "bmp"]

    class Config:
        env_file = ".env"          # Optional .env file support
        case_sensitive = False     # Allow lowercase env-var names


@lru_cache()
def get_settings() -> Settings:
    """
    Returns a cached singleton Settings instance.
    The @lru_cache ensures we read the .env file only once — thread-safe.
    """
    return Settings()


# Convenient module-level alias
settings = get_settings()
