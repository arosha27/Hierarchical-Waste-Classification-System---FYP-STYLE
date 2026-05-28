"""
routes/health.py — Health-check endpoint.

GET /health
Returns the API status and whether the model is loaded.
"""

from fastapi import APIRouter
from app.schemas.schemas import HealthResponse
from app.services.model_loader import is_loaded
from app.core.config import settings
from app.core.logging_config import get_logger

logger = get_logger(__name__)
router = APIRouter(tags=["Health"])


@router.get(
    "/health",
    response_model=HealthResponse,
    summary="Health Check",
    description="Returns the running status of the API and whether the model is loaded.",
)
async def health_check() -> HealthResponse:
    """
    Simple liveness + readiness probe.

    - `status`: Always "running" if the process is alive.
    - `model_loaded`: True once all artifacts are loaded at startup.
    - `version`: Application version from config.
    """
    loaded = is_loaded()
    logger.debug("Health check called — model_loaded=%s", loaded)
    return HealthResponse(
        status="running",
        model_loaded=loaded,
        version=settings.APP_VERSION,
    )
