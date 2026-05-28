"""
routes/predict.py — POST /predict endpoint.

Accepts an uploaded image, validates it, runs inference, and returns
either a PredictionResponse or an OODResponse.
"""

from typing import Annotated

from fastapi import APIRouter, File, Query, UploadFile
from fastapi.responses import JSONResponse

from app.core.constants import INFERENCE_MODES
from app.core.logging_config import get_logger
from app.schemas.schemas import OODResponse, PredictionResponse
from app.services.model_loader import is_loaded
from app.services.prediction_service import predict
from app.utils.exceptions import InvalidModeError, ModelNotLoadedError
from app.utils.image_utils import validate_and_load_image

logger = get_logger(__name__)
router = APIRouter(tags=["Prediction"])


@router.post(
    "/predict",
    summary="Classify Waste Image",
    description=(
        "Upload an image (jpg, jpeg, png, webp, bmp) and receive a three-stage "
        "waste classification result using EfficientNetB3 + CBAM + ELM ensemble.\n\n"
        "**Inference modes:**\n"
        "- `cnn` — Fast single forward pass\n"
        "- `tta` — Test-Time Augmentation (5 passes, ~5× slower, more robust)\n"
        "- `elm` — ELM ensemble with majority vote (recommended, default)\n\n"
        "If the uploaded image does not resemble any known waste category, "
        "the API returns an Out-Of-Distribution (OOD) response instead of "
        "a potentially wrong classification."
    ),
    responses={
        200: {
            "description": "Successful classification",
            "model": PredictionResponse,
        },
        202: {
            "description": "Image is out-of-distribution (OOD) — no reliable classification possible",
            "model": OODResponse,
        },
        400: {"description": "Invalid inference mode"},
        413: {"description": "File too large"},
        415: {"description": "Unsupported file format"},
        422: {"description": "Invalid or corrupt image"},
        503: {"description": "Model not yet loaded"},
    },
)
async def predict_endpoint(
    file: Annotated[UploadFile, File(description="Image file to classify")],
    mode: Annotated[
        str,
        Query(
            description="Inference mode: cnn | tta | elm",
            example="elm",
        ),
    ] = "elm",
) -> JSONResponse:
    """
    Main prediction endpoint.

    Workflow:
    1. Check model is loaded (returns 503 if not).
    2. Validate inference mode.
    3. Read and validate the uploaded image.
    4. Run the inference pipeline.
    5. Return PredictionResponse (HTTP 200) or OODResponse (HTTP 202).
    """

    # ── 1. Guard: model must be ready ─────────────────────────────────────────
    if not is_loaded():
        raise ModelNotLoadedError()

    # ── 2. Validate mode ──────────────────────────────────────────────────────
    mode = mode.lower().strip()
    if mode not in INFERENCE_MODES:
        raise InvalidModeError(mode, INFERENCE_MODES)

    # ── 3. Read and validate uploaded file ───────────────────────────────────
    filename  = file.filename or "upload"
    raw_bytes = await file.read()

    logger.info(
        "Received prediction request | file=%s  size=%d bytes  mode=%s",
        filename, len(raw_bytes), mode
    )

    # validate_and_load_image raises typed exceptions on failure
    pil_image = validate_and_load_image(raw_bytes, filename)

    # ── 4. Run inference ──────────────────────────────────────────────────────
    result = predict(pil_image, mode=mode)

    # ── 5. Build and return response ──────────────────────────────────────────
    if result["ood"]:
        logger.warning(
            "OOD detected | file=%s  max_conf=%.4f  norm_ent=%.4f  mode=%s",
            filename, result["max_confidence"], result["normalised_entropy"], mode
        )
        ood_resp = OODResponse(
            is_out_of_distribution=True,
            max_confidence=result["max_confidence"],
            normalised_entropy=result["normalised_entropy"],
            inference_time_ms=round(result["inference_ms"], 2),
            model_mode=mode,
        )
        return JSONResponse(
            status_code=202,
            content=ood_resp.model_dump(),
        )

    logger.info(
        "Prediction success | file=%s  class=%s  stage2=%s  stage1=%s  "
        "conf=%.4f  mode=%s  time_ms=%.1f",
        filename,
        result["predicted_class"],
        result["hierarchy"]["stage2_mid"],
        result["hierarchy"]["stage1_broad"],
        result["confidence"],
        mode,
        result["inference_ms"],
    )

    response = PredictionResponse(
        predicted_class       = result["predicted_class"],
        confidence            = round(result["confidence"], 6),
        hierarchy             = result["hierarchy"],
        top5_probabilities    = result["top5_probabilities"],
        disposal_guide        = result["disposal_guide"],
        environmental_impact  = result["environmental_impact"],
        is_out_of_distribution= False,
        inference_time_ms     = round(result["inference_ms"], 2),
        model_mode            = mode,
    )
    return JSONResponse(status_code=200, content=response.model_dump())
