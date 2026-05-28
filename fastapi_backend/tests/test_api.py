"""
tests/test_api.py — Basic API tests using FastAPI's built-in TestClient.

Run with:
    pytest tests/ -v

These tests do NOT require a real model — they test validation logic,
health endpoint, and error handling using mock data.
"""

import io
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from main import app

client = TestClient(app, raise_server_exceptions=False)


# ─────────────────────────────────────────────────────────────────────────────
#  Helpers
# ─────────────────────────────────────────────────────────────────────────────

def _make_fake_image_bytes(fmt: str = "JPEG") -> bytes:
    """Create a small valid image in memory and return its bytes."""
    img = Image.new("RGB", (64, 64), color=(100, 150, 200))
    buf = io.BytesIO()
    img.save(buf, format=fmt)
    buf.seek(0)
    return buf.read()


# ─────────────────────────────────────────────────────────────────────────────
#  Health endpoint
# ─────────────────────────────────────────────────────────────────────────────

class TestHealthEndpoint:
    def test_health_returns_200(self):
        resp = client.get("/health")
        assert resp.status_code == 200

    def test_health_contains_status_field(self):
        resp = client.get("/health")
        data = resp.json()
        assert "status" in data
        assert data["status"] == "running"

    def test_health_contains_model_loaded_field(self):
        resp = client.get("/health")
        data = resp.json()
        assert "model_loaded" in data
        assert isinstance(data["model_loaded"], bool)

    def test_health_contains_version_field(self):
        resp = client.get("/health")
        data = resp.json()
        assert "version" in data


# ─────────────────────────────────────────────────────────────────────────────
#  Predict endpoint — validation errors (no model required)
# ─────────────────────────────────────────────────────────────────────────────

class TestPredictValidation:
    def test_empty_file_returns_error(self):
        """Sending an empty body should return a non-200 status."""
        resp = client.post(
            "/predict",
            files={"file": ("empty.jpg", b"", "image/jpeg")},
        )
        assert resp.status_code in (400, 422)

    def test_invalid_extension_returns_415(self):
        """Sending a .gif (unsupported) should return 415."""
        resp = client.post(
            "/predict",
            files={"file": ("photo.gif", _make_fake_image_bytes(), "image/gif")},
        )
        assert resp.status_code == 415

    def test_invalid_mode_returns_error(self):
        """Passing an unknown mode query param should return 400 or 503."""
        resp = client.post(
            "/predict?mode=invalid_mode",
            files={"file": ("photo.jpg", _make_fake_image_bytes(), "image/jpeg")},
        )
        # Returns 400 (bad mode) OR 503 (model not loaded) — both are correct
        assert resp.status_code in (400, 503)

    def test_missing_file_returns_422(self):
        """Sending no file at all should return 422 Unprocessable Entity."""
        resp = client.post("/predict")
        assert resp.status_code == 422

    def test_corrupted_image_returns_422(self):
        """Sending random bytes as an image should return 422."""
        resp = client.post(
            "/predict",
            files={"file": ("photo.jpg", b"not-an-image-xxxxx", "image/jpeg")},
        )
        assert resp.status_code in (422, 503)  # 503 if model not loaded first


# ─────────────────────────────────────────────────────────────────────────────
#  Image utils unit tests
# ─────────────────────────────────────────────────────────────────────────────

class TestImageUtils:
    def test_preprocess_output_shape(self):
        from app.utils.image_utils import preprocess_image
        img = Image.new("RGB", (512, 256))
        arr = preprocess_image(img)
        assert arr.shape == (1, 224, 224, 3)

    def test_preprocess_dtype(self):
        from app.utils.image_utils import preprocess_image
        img = Image.new("RGB", (100, 100))
        arr = preprocess_image(img)
        assert arr.dtype == np.float32

    def test_preprocess_pixel_range(self):
        """Pixels must stay in [0, 255] — not rescaled to [0, 1]."""
        from app.utils.image_utils import preprocess_image
        img = Image.new("RGB", (100, 100), color=(200, 100, 50))
        arr = preprocess_image(img)
        assert arr.max() <= 255.0
        assert arr.min() >= 0.0

    def test_validate_accepts_valid_jpg(self):
        from app.utils.image_utils import validate_and_load_image
        img_bytes = _make_fake_image_bytes("JPEG")
        result = validate_and_load_image(img_bytes, "test.jpg")
        assert result.mode == "RGB"

    def test_validate_rejects_empty_bytes(self):
        from app.utils.exceptions import EmptyFileError
        from app.utils.image_utils import validate_and_load_image
        with pytest.raises(EmptyFileError):
            validate_and_load_image(b"", "test.jpg")

    def test_validate_rejects_bad_extension(self):
        from app.utils.exceptions import UnsupportedFormatError
        from app.utils.image_utils import validate_and_load_image
        with pytest.raises(UnsupportedFormatError):
            validate_and_load_image(b"data", "test.gif")


# ─────────────────────────────────────────────────────────────────────────────
#  Stage mapping unit tests
# ─────────────────────────────────────────────────────────────────────────────

class TestStageMappings:
    def test_all_stage3_have_stage2(self):
        from app.core.constants import STAGE_3_TO_STAGE_2
        assert len(STAGE_3_TO_STAGE_2) == 36

    def test_all_stage2_have_stage1(self):
        from app.core.constants import STAGE_2_TO_STAGE_1, STAGE_3_TO_STAGE_2
        for s2 in STAGE_3_TO_STAGE_2.values():
            assert s2 in STAGE_2_TO_STAGE_1, f"Missing stage1 for: {s2}"

    def test_stage1_only_two_values(self):
        from app.core.constants import STAGE_2_TO_STAGE_1
        unique_s1 = set(STAGE_2_TO_STAGE_1.values())
        assert unique_s1 == {"A-Biodegradable", "B-Non Biodegradable"}
