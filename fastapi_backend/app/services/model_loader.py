"""
model_loader.py — Singleton artifact loader with thread-safe access.

Loads all artifacts exactly ONCE during FastAPI startup, then stores them
in a module-level singleton.  Every subsequent request reads from this
singleton — no repeated disk I/O or model reconstruction.

Artifacts loaded:
  - Keras model weights    (best_accuracy.weights.h5)
  - ELM ensemble           (elm_ensemble.pkl)
  - Feature scaler         (feature_scaler.pkl)
  - Class indices mapping  (class_indices.json)
  - Temperature scalar     (calibration.json)  ← optional, defaults to 1.0
"""

import json
import pickle
import threading
from pathlib import Path

import joblib
import numpy as np

from app.core.config import settings
from app.core.logging_config import get_logger
from app.models.architecture import build_model
from app.utils.exceptions import ArtifactNotFoundError, ModelLoadError

logger = get_logger(__name__)

# ─────────────────────────────────────────────────────────────────────────────
#  Thread-safe singleton container
# ─────────────────────────────────────────────────────────────────────────────

class _ModelStore:
    """
    Internal container that holds all loaded artifacts.
    Access it through the module-level functions below.
    """

    def __init__(self):
        self._lock     = threading.Lock()    # Protects concurrent reads during load
        self._loaded   = False

        # Filled by load_artifacts()
        self.cnn_model         = None
        self.feature_extractor = None
        self.elm_payload       = None        # list of dicts: [{W, b, beta}, ...]
        self.scaler            = None        # sklearn StandardScaler (or similar)
        self.class_indices     = None        # dict: {int_index → class_label}
        self.temperature       = 1.0         # Temperature scaling factor


_store = _ModelStore()


# ─────────────────────────────────────────────────────────────────────────────
#  Internal helpers
# ─────────────────────────────────────────────────────────────────────────────

def _require_file(path: Path, name: str) -> Path:
    """Raise a clean error if a required artifact file is missing."""
    if not path.exists():
        raise ArtifactNotFoundError(name)
    return path


# ─────────────────────────────────────────────────────────────────────────────
#  Public API
# ─────────────────────────────────────────────────────────────────────────────

def load_artifacts() -> None:
    """
    Load every artifact from disk into the in-memory singleton.

    This function is called ONCE from the FastAPI lifespan startup event.
    It is idempotent — calling it again after the first successful load
    is a no-op (guarded by _store._loaded).

    Raises:
        ArtifactNotFoundError: If a required file does not exist.
        ModelLoadError:        If any artifact fails to deserialise.
    """
    with _store._lock:
        if _store._loaded:
            logger.info("Artifacts already loaded — skipping reload.")
            return

        weights_dir = settings.WEIGHTS_DIR

        logger.info("=" * 60)
        logger.info("Loading WasteVision model artifacts …")
        logger.info("Weights directory: %s", weights_dir.resolve())

        # ── 1. Build model architecture ───────────────────────────────────────
        try:
            cnn_model, feature_extractor = build_model()
        except Exception as exc:
            raise ModelLoadError(f"Architecture build failed: {exc}") from exc

        # ── 2. Load Keras weights ─────────────────────────────────────────────
        weights_path = weights_dir / settings.MODEL_WEIGHTS
        _require_file(weights_path, settings.MODEL_WEIGHTS)
        try:
            logger.info("Loading Keras weights from: %s", weights_path)
            cnn_model.load_weights(str(weights_path))
            logger.info("✅ Keras weights loaded successfully.")
        except Exception as exc:
            raise ModelLoadError(f"Keras weights load failed: {exc}") from exc

        # ── 3. Load ELM ensemble ──────────────────────────────────────────────
        elm_path = weights_dir / settings.ELM_PATH
        _require_file(elm_path, settings.ELM_PATH)
        try:
            logger.info("Loading ELM ensemble from: %s", elm_path)
            with open(elm_path, "rb") as fh:
                elm_payload = pickle.load(fh)
            logger.info("✅ ELM ensemble loaded: %d classifiers.", len(elm_payload))
        except Exception as exc:
            raise ModelLoadError(f"ELM ensemble load failed: {exc}") from exc

        # ── 4. Load feature scaler ────────────────────────────────────────────
        scaler_path = weights_dir / settings.SCALER_PATH
        _require_file(scaler_path, settings.SCALER_PATH)
        try:
            logger.info("Loading feature scaler from: %s", scaler_path)
            scaler = joblib.load(str(scaler_path))
            logger.info("✅ Feature scaler loaded.")
        except Exception as exc:
            raise ModelLoadError(f"Scaler load failed: {exc}") from exc

        # ── 5. Load class indices ─────────────────────────────────────────────
        class_idx_path = weights_dir / settings.CLASS_INDICES_PATH
        _require_file(class_idx_path, settings.CLASS_INDICES_PATH)
        try:
            logger.info("Loading class indices from: %s", class_idx_path)
            with open(class_idx_path) as fh:
                raw = json.load(fh)
            # Ensure keys are integers (JSON serialises them as strings)
            class_indices = {int(k): v for k, v in raw.items()}
            logger.info("✅ Class indices loaded: %d classes.", len(class_indices))
        except Exception as exc:
            raise ModelLoadError(f"Class indices load failed: {exc}") from exc

        # ── 6. Load calibration temperature (optional) ────────────────────────
        calib_path = weights_dir / settings.CALIBRATION_PATH
        temperature = 1.0          # Default: no calibration
        if calib_path.exists():
            try:
                with open(calib_path) as fh:
                    temperature = float(json.load(fh).get("temperature", 1.0))
                logger.info(
                    "✅ Temperature calibration loaded: T=%.4f", temperature
                )
            except Exception as exc:
                logger.warning(
                    "Could not load calibration.json (%s). Defaulting to T=1.0.", exc
                )
        else:
            logger.info(
                "calibration.json not found — using T=1.0 (no calibration)."
            )

        # ── 7. Warm-up inference (optional but recommended) ───────────────────
        # Running a dummy forward pass on startup ensures the first real
        # request does not pay the TensorFlow graph compilation penalty.
        try:
            logger.info("Running warm-up inference …")
            dummy = np.zeros(
                (1, settings.IMG_SIZE, settings.IMG_SIZE, 3), dtype=np.float32
            )
            cnn_model.predict(dummy, verbose=0)
            feature_extractor.predict(dummy, verbose=0)
            logger.info("✅ Warm-up complete.")
        except Exception as exc:
            logger.warning("Warm-up inference failed (non-fatal): %s", exc)

        # ── 8. Store in singleton ─────────────────────────────────────────────
        _store.cnn_model          = cnn_model
        _store.feature_extractor  = feature_extractor
        _store.elm_payload        = elm_payload
        _store.scaler             = scaler
        _store.class_indices      = class_indices
        _store.temperature        = temperature
        _store._loaded            = True

        logger.info("=" * 60)
        logger.info("All artifacts loaded successfully.  API is ready.")
        logger.info("=" * 60)


def is_loaded() -> bool:
    """Return True if artifacts have been loaded successfully."""
    return _store._loaded


def get_store() -> _ModelStore:
    """
    Return the singleton model store.

    Raises:
        RuntimeError: If called before load_artifacts() has succeeded.
    """
    if not _store._loaded:
        raise RuntimeError(
            "Model artifacts have not been loaded yet. "
            "Call load_artifacts() at startup."
        )
    return _store
