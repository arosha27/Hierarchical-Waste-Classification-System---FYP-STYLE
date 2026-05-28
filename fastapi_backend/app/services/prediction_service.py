"""
prediction_service.py — Core inference engine.

Implements three inference modes (exactly matching the Streamlit app):
  - "cnn" : Single forward pass through EfficientNetB3
  - "tta" : Test-Time Augmentation (5 augmented passes, averaged)
  - "elm" : ELM ensemble (7 ELMs vote; CNN softmax used for probabilities)

Post-processing:
  - Temperature calibration (converts logits back through scaled softmax)
  - OOD detection (confidence < threshold OR normalised entropy > threshold)
  - 3-stage label mapping
  - Top-5 probability extraction
  - Disposal guide + environmental impact lookup
"""

import time
from typing import Any

import numpy as np
from PIL import Image
from tensorflow.keras.preprocessing.image import ImageDataGenerator

from app.core.config import settings
from app.core.constants import (
    DISPOSAL_GUIDE,
    ENV_IMPACT,
    STAGE_2_TO_STAGE_1,
    STAGE_3_TO_STAGE_2,
)
from app.core.logging_config import get_logger
from app.services.model_loader import get_store
from app.utils.image_utils import preprocess_image

logger = get_logger(__name__)

# ── TTA augmentation generator (identical config to Streamlit app) ─────────────
_TTA_DATAGEN = ImageDataGenerator(
    horizontal_flip=True,
    zoom_range=0.1,
    rotation_range=10,
    brightness_range=[0.85, 1.15],
)


# ─────────────────────────────────────────────────────────────────────────────
#  Private helpers
# ─────────────────────────────────────────────────────────────────────────────

def _apply_temperature(probs: np.ndarray, temperature: float) -> np.ndarray:
    """
    Temperature scaling — post-training confidence calibration.

    Converts softmax probabilities → logits → re-scaled softmax.
    T > 1 softens overconfident predictions; T = 1.0 is a no-op.

    This exactly mirrors _apply_temperature() in the Streamlit app.
    """
    if temperature == 1.0:
        return probs
    probs  = np.clip(probs, 1e-7, 1.0)
    logits = np.log(probs)
    scaled = np.exp(logits / temperature)
    return scaled / scaled.sum()


def _check_ood(probs: np.ndarray) -> tuple[bool, float, float]:
    """
    Out-Of-Distribution detection.

    Returns:
        (is_ood, max_confidence, normalised_entropy)
    """
    max_conf = float(np.max(probs))
    entropy  = -np.sum(probs * np.log(probs + 1e-10))
    norm_ent = float(entropy / np.log(len(probs)))
    is_ood   = (max_conf < settings.OOD_THRESHOLD) or (norm_ent > settings.OOD_ENTROPY_THRESHOLD)
    return is_ood, max_conf, norm_ent


def _infer_cnn(img_array: np.ndarray) -> tuple[np.ndarray, int]:
    """Single forward pass. Returns (probabilities, class_index)."""
    store = get_store()
    probs = store.cnn_model.predict(img_array, verbose=0)[0]
    return probs, int(np.argmax(probs))


def _infer_tta(img_array: np.ndarray, n_tta: int) -> tuple[np.ndarray, int]:
    """
    Test-Time Augmentation.
    Runs n_tta augmented passes plus the original, then averages probabilities.
    """
    store    = get_store()
    img_np   = img_array[0]                      # shape: (H, W, 3)
    all_probs = [store.cnn_model.predict(img_array, verbose=0)[0]]

    for _ in range(n_tta):
        aug   = _TTA_DATAGEN.random_transform(img_np.copy())
        probs = store.cnn_model.predict(np.expand_dims(aug, 0), verbose=0)[0]
        all_probs.append(probs)

    avg = np.mean(all_probs, axis=0)
    return avg, int(np.argmax(avg))


def _infer_elm(img_array: np.ndarray) -> tuple[np.ndarray, int]:
    """
    ELM ensemble inference (7 ELMs, majority vote).

    Returns:
        CNN softmax probabilities (for confidence reporting) + ELM-voted class index.
    """
    store       = get_store()
    probs       = store.cnn_model.predict(img_array, verbose=0)[0]
    feat_raw    = store.feature_extractor.predict(img_array, verbose=0)
    feat_scaled = store.scaler.transform(feat_raw)

    votes = []
    for elm in store.elm_payload:
        # ELM forward pass: H = ReLU(X·W + b),  Y = H·beta
        H = np.maximum(0.0, feat_scaled @ elm["W"] + elm["b"])
        votes.append(int(np.argmax(H @ elm["beta"], axis=1)[0]))

    elm_idx = int(np.bincount(votes).argmax())   # majority vote
    return probs, elm_idx


# ─────────────────────────────────────────────────────────────────────────────
#  Public prediction function
# ─────────────────────────────────────────────────────────────────────────────

def predict(img: Image.Image, mode: str = "elm") -> dict[str, Any]:
    """
    Run the full inference pipeline on a PIL image.

    Args:
        img:  PIL Image (any mode — preprocess_image handles conversion).
        mode: Inference mode — "cnn" | "tta" | "elm".

    Returns:
        A dict with all result fields, ready to be serialised as a
        PredictionResponse or OODResponse.
    """
    t_start = time.perf_counter()

    # ── 1. Preprocess ─────────────────────────────────────────────────────────
    img_array = preprocess_image(img)    # (1, 224, 224, 3) float32 [0, 255]

    # ── 2. Run inference ──────────────────────────────────────────────────────
    logger.info("Running inference | mode=%s", mode)

    if mode == "cnn":
        probs, class_idx = _infer_cnn(img_array)
    elif mode == "tta":
        probs, class_idx = _infer_tta(img_array, n_tta=settings.TTA_PASSES)
    else:  # "elm" (default)
        probs, class_idx = _infer_elm(img_array)

    # ── 3. Temperature calibration ────────────────────────────────────────────
    store = get_store()
    probs = _apply_temperature(probs, store.temperature)

    # ── 4. OOD detection ──────────────────────────────────────────────────────
    is_ood, max_conf, norm_ent = _check_ood(probs)

    inference_ms = (time.perf_counter() - t_start) * 1000

    logger.info(
        "Inference result | mode=%s  class_idx=%d  confidence=%.4f  "
        "ood=%s  time_ms=%.1f",
        mode, class_idx, max_conf, is_ood, inference_ms
    )

    if is_ood:
        return {
            "ood":              True,
            "max_confidence":   max_conf,
            "normalised_entropy": norm_ent,
            "inference_ms":     inference_ms,
            "model_mode":       mode,
        }

    # ── 5. Label mapping (3-stage hierarchy) ──────────────────────────────────
    stage3 = store.class_indices.get(class_idx, "Unknown")
    stage2 = STAGE_3_TO_STAGE_2.get(stage3, "Unknown")
    stage1 = STAGE_2_TO_STAGE_1.get(stage2, "Unknown")

    # ── 6. Top-5 probabilities ────────────────────────────────────────────────
    top5_indices = np.argsort(probs)[::-1][:5]
    top5 = [
        {"label": store.class_indices.get(int(i), "?"), "probability": float(probs[i])}
        for i in top5_indices
    ]

    # ── 7. Ancillary lookups ──────────────────────────────────────────────────
    disposal = DISPOSAL_GUIDE.get(stage2, "Please consult local waste guidelines.")
    env      = ENV_IMPACT.get(stage2, "Proper disposal helps protect the environment.")

    return {
        "ood":                False,
        "predicted_class":    stage3,
        "confidence":         float(probs[class_idx]),
        "hierarchy": {
            "stage3_fine":  stage3,
            "stage2_mid":   stage2,
            "stage1_broad": stage1,
        },
        "top5_probabilities":  top5,
        "disposal_guide":      disposal,
        "environmental_impact": env,
        "inference_ms":        inference_ms,
        "model_mode":          mode,
    }
