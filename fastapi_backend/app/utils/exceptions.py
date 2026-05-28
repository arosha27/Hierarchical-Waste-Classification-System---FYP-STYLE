"""
exceptions.py — Custom exception hierarchy for the WasteVision API.

Raising specific exceptions (instead of generic ones) lets the global
exception handler in middleware.py return precise HTTP status codes and
machine-readable error codes to the client.
"""


class WasteVisionBaseError(Exception):
    """Base class for all application-level exceptions."""
    http_status: int = 500
    error_code: str = "INTERNAL_ERROR"

    def __init__(self, message: str = "An unexpected error occurred."):
        self.message = message
        super().__init__(message)


# ── Model / Artifact errors ───────────────────────────────────────────────────

class ModelNotLoadedError(WasteVisionBaseError):
    """Raised when inference is attempted before the model is ready."""
    http_status = 503
    error_code = "MODEL_NOT_LOADED"

    def __init__(self):
        super().__init__(
            "The model is not yet loaded. Please wait for startup to complete "
            "or check /health for status."
        )


class ArtifactNotFoundError(WasteVisionBaseError):
    """Raised when a required artifact file is missing from disk."""
    http_status = 500
    error_code = "ARTIFACT_NOT_FOUND"

    def __init__(self, artifact_name: str):
        super().__init__(
            f"Required artifact '{artifact_name}' was not found. "
            "Please ensure all model weights and config files are placed "
            "in the weights/ directory."
        )


class ModelLoadError(WasteVisionBaseError):
    """Raised when artifact loading fails (corrupted file, wrong format, etc.)."""
    http_status = 500
    error_code = "MODEL_LOAD_FAILED"

    def __init__(self, detail: str):
        super().__init__(f"Failed to load model artifacts: {detail}")


# ── Image / Request errors ────────────────────────────────────────────────────

class InvalidImageError(WasteVisionBaseError):
    """Raised when the uploaded file cannot be decoded as an image."""
    http_status = 422
    error_code = "INVALID_IMAGE"

    def __init__(self, detail: str = "Could not decode the uploaded file as an image."):
        super().__init__(detail)


class UnsupportedFormatError(WasteVisionBaseError):
    """Raised when the file extension is not in the allowed list."""
    http_status = 415
    error_code = "UNSUPPORTED_FORMAT"

    def __init__(self, extension: str, allowed: list[str]):
        super().__init__(
            f"File format '.{extension}' is not supported. "
            f"Accepted formats: {', '.join(allowed)}"
        )


class FileTooLargeError(WasteVisionBaseError):
    """Raised when the upload exceeds the configured size limit."""
    http_status = 413
    error_code = "FILE_TOO_LARGE"

    def __init__(self, size_mb: float, limit_mb: int):
        super().__init__(
            f"Uploaded file is {size_mb:.1f} MB. "
            f"Maximum allowed size is {limit_mb} MB."
        )


class EmptyFileError(WasteVisionBaseError):
    """Raised when an empty file is uploaded."""
    http_status = 400
    error_code = "EMPTY_FILE"

    def __init__(self):
        super().__init__("The uploaded file is empty. Please upload a valid image.")


class InvalidModeError(WasteVisionBaseError):
    """Raised when an unsupported inference mode is requested."""
    http_status = 400
    error_code = "INVALID_MODE"

    def __init__(self, mode: str, valid: list[str]):
        super().__init__(
            f"Inference mode '{mode}' is not recognised. "
            f"Valid options: {', '.join(valid)}"
        )
