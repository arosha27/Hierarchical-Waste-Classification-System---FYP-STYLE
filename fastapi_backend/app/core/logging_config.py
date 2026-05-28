"""
logging_config.py — Structured logging setup.

Sets up both a rotating file handler (logs/app.log) and a console handler.
Every module gets a logger via:  logger = get_logger(__name__)
"""

import logging
import logging.handlers
import os
from app.core.config import settings


def setup_logging() -> None:
    """
    Configure the root logger.  Called once at application startup.
    Creates the logs/ directory if it does not exist.
    """
    # Ensure the logs directory exists
    log_dir = settings.LOG_FILE.parent
    os.makedirs(log_dir, exist_ok=True)

    # Define a human-readable format that includes timestamp, level, module, message
    log_format = (
        "%(asctime)s | %(levelname)-8s | %(name)s:%(lineno)d | %(message)s"
    )
    date_format = "%Y-%m-%d %H:%M:%S"

    # ── File handler (rotating: 10 MB per file, keep last 5) ──────────────────
    file_handler = logging.handlers.RotatingFileHandler(
        filename    = settings.LOG_FILE,
        maxBytes    = 10 * 1024 * 1024,   # 10 MB
        backupCount = 5,
        encoding    = "utf-8",
    )
    file_handler.setFormatter(logging.Formatter(log_format, datefmt=date_format))

    # ── Console (stdout) handler ───────────────────────────────────────────────
    console_handler = logging.StreamHandler()
    console_handler.setFormatter(logging.Formatter(log_format, datefmt=date_format))

    # ── Root logger ───────────────────────────────────────────────────────────
    root_logger = logging.getLogger()
    root_logger.setLevel(getattr(logging, settings.LOG_LEVEL.upper(), logging.INFO))
    root_logger.addHandler(file_handler)
    root_logger.addHandler(console_handler)

    # Silence overly chatty third-party loggers
    logging.getLogger("tensorflow").setLevel(logging.ERROR)
    logging.getLogger("absl").setLevel(logging.ERROR)
    logging.getLogger("uvicorn.access").setLevel(logging.WARNING)


def get_logger(name: str) -> logging.Logger:
    """
    Convenience helper — import and call this in every module:
        logger = get_logger(__name__)
    """
    return logging.getLogger(name)
