"""
middleware.py — Global exception handlers and request logging middleware.

Registers two types of middleware:
  1. ExceptionMiddleware — catches all WasteVisionBaseError subclasses and
     maps them to correct HTTP responses with machine-readable error codes.
  2. RequestLoggingMiddleware — logs every incoming request and its outcome.
"""

import time
import traceback

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from starlette.middleware.base import BaseHTTPMiddleware

from app.core.logging_config import get_logger
from app.utils.exceptions import WasteVisionBaseError

logger = get_logger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
#  Exception handler
# ─────────────────────────────────────────────────────────────────────────────

def register_exception_handlers(app: FastAPI) -> None:
    """
    Register a catch-all exception handler that converts:
      - WasteVisionBaseError subclasses → typed JSON error with correct HTTP status
      - Any other unhandled exception   → generic 500 Internal Server Error
    """

    @app.exception_handler(WasteVisionBaseError)
    async def handle_app_error(
        request: Request, exc: WasteVisionBaseError
    ) -> JSONResponse:
        logger.error(
            "Application error [%s] on %s %s: %s",
            exc.error_code, request.method, request.url.path, exc.message
        )
        return JSONResponse(
            status_code=exc.http_status,
            content={
                "detail":     exc.message,
                "error_code": exc.error_code,
            },
        )

    @app.exception_handler(Exception)
    async def handle_unexpected_error(
        request: Request, exc: Exception
    ) -> JSONResponse:
        logger.error(
            "Unexpected error on %s %s:\n%s",
            request.method, request.url.path, traceback.format_exc()
        )
        return JSONResponse(
            status_code=500,
            content={
                "detail":     "An internal server error occurred. Please try again later.",
                "error_code": "INTERNAL_ERROR",
            },
        )


# ─────────────────────────────────────────────────────────────────────────────
#  Request / response logging middleware
# ─────────────────────────────────────────────────────────────────────────────

class RequestLoggingMiddleware(BaseHTTPMiddleware):
    """
    Logs every HTTP request with method, path, status code, and duration.
    Keeps a short, consistent log format that is easy to parse or ship to
    a log aggregator (e.g. CloudWatch, Datadog).
    """

    async def dispatch(self, request: Request, call_next):
        t0 = time.perf_counter()
        try:
            response = await call_next(request)
        except Exception as exc:
            # Log the raw exception before FastAPI's handler gets it
            logger.error(
                "Unhandled exception during %s %s: %s",
                request.method, request.url.path, exc
            )
            raise

        duration_ms = (time.perf_counter() - t0) * 1000
        logger.info(
            "HTTP %s %s → %d  (%.1f ms)  client=%s",
            request.method,
            request.url.path,
            response.status_code,
            duration_ms,
            request.client.host if request.client else "unknown",
        )
        return response
