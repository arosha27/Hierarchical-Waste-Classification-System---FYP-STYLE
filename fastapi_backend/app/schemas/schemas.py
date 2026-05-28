"""
schemas.py — Pydantic models for request validation and response serialisation.

FastAPI uses these to:
  - Validate incoming request data (query params, body)
  - Auto-generate the OpenAPI/Swagger documentation
  - Serialise outgoing responses with clear types
"""

from __future__ import annotations

from typing import Optional
from pydantic import BaseModel, Field


# ─────────────────────────────────────────────────────────────────────────────
#  Request Schemas
# ─────────────────────────────────────────────────────────────────────────────

class InferenceMode(str):
    """
    Valid values for the 'mode' query parameter on /predict.
    Using a plain str so FastAPI renders it as a free-text field in Swagger,
    with the validation logic handled in the route.
    """
    CNN = "cnn"
    TTA = "tta"
    ELM = "elm"


# ─────────────────────────────────────────────────────────────────────────────
#  Response Schemas
# ─────────────────────────────────────────────────────────────────────────────

class HealthResponse(BaseModel):
    """Response schema for GET /health."""
    status: str = Field(..., example="running")
    model_loaded: bool = Field(..., example=True)
    version: str = Field(..., example="1.0.0")


class Top5Entry(BaseModel):
    """A single entry in the top-5 class probability list."""
    label: str = Field(..., example="O_Plastic Bottle")
    probability: float = Field(..., ge=0.0, le=1.0, example=0.82)


class HierarchyResult(BaseModel):
    """The three-stage hierarchical classification result."""
    stage3_fine: str = Field(
        ..., description="Fine-grained class (36 classes)",
        example="O_Plastic Bottle"
    )
    stage2_mid: str = Field(
        ..., description="Mid-level waste category (9 categories)",
        example="E_Polymer (Petrolium Based)"
    )
    stage1_broad: str = Field(
        ..., description="Broad biodegradability class (2 classes)",
        example="B-Non Biodegradable"
    )


class PredictionResponse(BaseModel):
    """
    Response schema for POST /predict — standard (in-distribution) result.
    """
    # ── Core classification ───────────────────────────────────────────────────
    predicted_class: str = Field(
        ..., description="Fine-grained predicted label",
        example="O_Plastic Bottle"
    )
    confidence: float = Field(
        ..., ge=0.0, le=1.0,
        description="Confidence score of the top prediction",
        example=0.94
    )
    hierarchy: HierarchyResult = Field(
        ..., description="Full 3-stage classification breakdown"
    )
    top5_probabilities: list[Top5Entry] = Field(
        ..., description="Top-5 class probabilities"
    )

    # ── Disposal guidance ─────────────────────────────────────────────────────
    disposal_guide: str = Field(
        ..., description="Recommended disposal method",
        example="Check resin code (#1-#7). Rigid plastics go to recycling."
    )
    environmental_impact: str = Field(
        ..., description="Environmental impact note",
        example="Recycling plastic bottles saves energy."
    )

    # ── OOD flag ─────────────────────────────────────────────────────────────
    is_out_of_distribution: bool = Field(
        default=False,
        description="True if the image does not look like known waste"
    )

    # ── Diagnostics ──────────────────────────────────────────────────────────
    inference_time_ms: float = Field(
        ..., description="End-to-end inference time in milliseconds",
        example=38.4
    )
    model_mode: str = Field(
        ..., description="Inference mode used: cnn | tta | elm",
        example="elm"
    )


class OODResponse(BaseModel):
    """
    Response returned when the image is flagged as Out-Of-Distribution.
    The model refuses to classify because confidence is too low.
    """
    is_out_of_distribution: bool = Field(default=True)
    message: str = Field(
        default=(
            "The uploaded image does not appear to contain recognisable waste. "
            "Please upload a clear photo of the item to classify."
        )
    )
    max_confidence: float = Field(..., example=0.18)
    normalised_entropy: float = Field(..., example=0.94)
    inference_time_ms: float = Field(..., example=22.1)
    model_mode: str = Field(..., example="elm")


class ErrorResponse(BaseModel):
    """Generic error response schema."""
    detail: str = Field(..., example="Invalid image format. Accepted: jpg, jpeg, png, webp, bmp")
    error_code: str = Field(..., example="INVALID_IMAGE_FORMAT")
