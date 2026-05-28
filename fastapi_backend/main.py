"""
main.py — FastAPI application entry point.

This is the file Uvicorn/Gunicorn runs.  It:
  1. Creates the FastAPI app with metadata.
  2. Registers middleware (CORS, request logging).
  3. Registers global exception handlers.
  4. Wires up the API routers.
  5. Handles startup (load artifacts) and shutdown events via lifespan.
"""

from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.core.config import settings
from app.core.logging_config import get_logger, setup_logging
from app.core.middleware import RequestLoggingMiddleware, register_exception_handlers
from app.api.routes import health, predict
from app.services.model_loader import load_artifacts

# ── Initialise logging FIRST (before any other import that might log) ─────────
setup_logging()
logger = get_logger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
#  Lifespan context manager (startup + shutdown)
# ─────────────────────────────────────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Code before `yield` runs at STARTUP.
    Code after  `yield` runs at SHUTDOWN.

    We load all ML artifacts at startup so they are always in memory,
    avoiding any per-request loading overhead.
    """
    logger.info("=" * 60)
    logger.info("Starting %s v%s", settings.APP_NAME, settings.APP_VERSION)
    logger.info("=" * 60)

    try:
        load_artifacts()                     # Blocks until all artifacts are ready
    except Exception as exc:
        logger.critical(
            "FATAL: Could not load model artifacts at startup: %s", exc
        )
        # We let the app start so /health can return model_loaded=False,
        # but prediction requests will receive 503 responses.

    yield  # API is now serving requests

    logger.info("=" * 60)
    logger.info("Shutting down %s …", settings.APP_NAME)
    logger.info("=" * 60)


# ─────────────────────────────────────────────────────────────────────────────
#  Application factory
# ─────────────────────────────────────────────────────────────────────────────

def create_app() -> FastAPI:
    """
    Create and fully configure the FastAPI application.
    Separated into a factory function for testability.
    """
    app = FastAPI(
        title       = settings.APP_NAME,
        description = settings.APP_DESCRIPTION,
        version     = settings.APP_VERSION,
        lifespan    = lifespan,
        docs_url    = "/docs",       # Swagger UI
        redoc_url   = "/redoc",      # ReDoc
        openapi_url = "/openapi.json",
    )

    # ── CORS ──────────────────────────────────────────────────────────────────
    # Allow all origins by default (override ALLOWED_ORIGINS in .env for prod)
    origins = (
        ["*"]
        if settings.ALLOWED_ORIGINS == "*"
        else [o.strip() for o in settings.ALLOWED_ORIGINS.split(",")]
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins     = origins,
        allow_credentials = True,
        allow_methods     = ["*"],
        allow_headers     = ["*"],
    )

    # ── Request logging ───────────────────────────────────────────────────────
    app.add_middleware(RequestLoggingMiddleware)

    # ── Global exception handlers ─────────────────────────────────────────────
    register_exception_handlers(app)

    # ── Routers ───────────────────────────────────────────────────────────────
    # All routes are prefixed with /api/v1 for versioning.
    # Health lives at /health (no prefix) for easy load-balancer probing.
    app.include_router(health.router)
    app.include_router(predict.router, prefix="/api/v1")

    # Also register /predict without prefix for convenience / backward compat
    app.include_router(predict.router)

    logger.info("FastAPI application configured.  Routes registered.")
    return app


# ─────────────────────────────────────────────────────────────────────────────
#  Module-level app instance (referenced by Uvicorn)
# ─────────────────────────────────────────────────────────────────────────────
app = create_app()

@app.get("/")
async def root():
    return {
        "message": "WasteVision AI FastAPI Backend Running Successfully"
    }
