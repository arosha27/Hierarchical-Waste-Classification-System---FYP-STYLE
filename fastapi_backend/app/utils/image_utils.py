"""
image_utils.py — Image validation and preprocessing utilities.

The preprocessing pipeline here EXACTLY matches the Streamlit app:
  1. Open image with PIL  →  convert to RGB
  2. Resize to (224, 224) using LANCZOS (high-quality downsampling)
  3. Cast to float32  →  keep pixel values in [0, 255]
  4. Add batch dimension  →  shape (1, 224, 224, 3)

Note: EfficientNet's `preprocess_input` is applied INSIDE the Keras model
graph (as a layer), so we must NOT rescale pixels here.
"""

import io
from pathlib import Path

import numpy as np
from PIL import Image, UnidentifiedImageError

from app.core.config import settings
from app.core.logging_config import get_logger
from app.utils.exceptions import (
    EmptyFileError,
    FileTooLargeError,
    InvalidImageError,
    UnsupportedFormatError,
)

logger = get_logger(__name__)

# Accepted MIME-type prefixes (quick sanity check after PIL opens the file)
_ALLOWED_PIL_FORMATS = {"JPEG", "PNG", "WEBP", "BMP"}


def validate_and_load_image(file_bytes: bytes, filename: str) -> Image.Image:
    """
    Validate the uploaded file and return a PIL RGB image.

    Raises application-level exceptions (defined in exceptions.py) for all
    invalid input so the middleware can map them to correct HTTP status codes.

    Args:
        file_bytes: Raw bytes read from the uploaded file.
        filename:   Original filename (used to extract the extension).

    Returns:
        PIL.Image in RGB mode, ready for preprocessing.
    """
    # ── 1. Empty file check ───────────────────────────────────────────────────
    if not file_bytes:
        raise EmptyFileError()

    # ── 2. Size limit check ───────────────────────────────────────────────────
    size_mb = len(file_bytes) / (1024 * 1024)
    if size_mb > settings.MAX_UPLOAD_SIZE_MB:
        raise FileTooLargeError(size_mb, settings.MAX_UPLOAD_SIZE_MB)

    # ── 3. Extension check ────────────────────────────────────────────────────
    extension = Path(filename).suffix.lstrip(".").lower()
    if extension not in settings.ALLOWED_EXTENSIONS:
        raise UnsupportedFormatError(extension, settings.ALLOWED_EXTENSIONS)

    # ── 4. Try to open with PIL ───────────────────────────────────────────────
    try:
        img = Image.open(io.BytesIO(file_bytes))
        img.verify()            # Detects truncated / corrupt files early
    except (UnidentifiedImageError, Exception) as exc:
        logger.warning("Image decode failed for '%s': %s", filename, exc)
        raise InvalidImageError(
            f"The uploaded file '{filename}' could not be decoded as an image. "
            "It may be corrupted or not a true image file."
        ) from exc

    # Re-open after verify() (verify() "consumes" the stream)
    try:
        img = Image.open(io.BytesIO(file_bytes))
    except Exception as exc:
        raise InvalidImageError(str(exc)) from exc

    # ── 5. PIL format check (belt-and-suspenders) ─────────────────────────────
    if img.format and img.format.upper() not in _ALLOWED_PIL_FORMATS:
        logger.warning("PIL format '%s' not in allowed list", img.format)
        # We still allow it through; PIL format != file extension always matches

    logger.debug(
        "Image validated: file=%s  size=%dx%d  mode=%s  format=%s",
        filename, img.width, img.height, img.mode, img.format
    )
    return img


def preprocess_image(img: Image.Image) -> np.ndarray:
    """
    Convert a PIL image into a model-ready NumPy batch tensor.

    Pipeline (identical to Streamlit app.py):
      - Convert to RGB (drops alpha channel if present)
      - Resize to (IMG_SIZE, IMG_SIZE) with LANCZOS filter
      - Cast to float32  — pixels remain in [0, 255]
      - Expand dims      — shape becomes (1, H, W, 3)

    The EfficientNet preprocess_input normalisation is baked into the Keras
    model graph, so no manual rescaling is needed here.

    Args:
        img: PIL Image (any mode).

    Returns:
        NumPy array of shape (1, 224, 224, 3), dtype=float32.
    """
    target = (settings.IMG_SIZE, settings.IMG_SIZE)

    # Convert mode and resize
    rgb = img.convert("RGB").resize(target, Image.LANCZOS)

    # To float32, keeping [0, 255] range — matches training pipeline
    arr = np.array(rgb, dtype=np.float32)

    # Add batch dimension: (H, W, 3) → (1, H, W, 3)
    batch = np.expand_dims(arr, axis=0)

    logger.debug(
        "Preprocessed image: input_mode=%s  output_shape=%s  dtype=%s  "
        "pixel_range=[%.1f, %.1f]",
        img.mode, batch.shape, batch.dtype, batch.min(), batch.max()
    )
    return batch
