# ─────────────────────────────────────────────────────────────────────────────
# Dockerfile — WasteVision AI FastAPI Backend
#
# Multi-stage build:
#   Stage 1 (builder) — installs Python dependencies into a clean venv.
#   Stage 2 (runtime) — copies only the venv + app code; no build tools.
#
# This keeps the final image small (~1-2 GB vs ~3+ GB) and free of compilers.
# ─────────────────────────────────────────────────────────────────────────────

# ── Stage 1: dependency builder ───────────────────────────────────────────────
FROM python:3.11-slim AS builder

# Prevent Python from writing .pyc files and buffering stdout/stderr
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /build

# Install system libraries needed by TensorFlow / Pillow / scipy
RUN apt-get update && apt-get install -y --no-install-recommends \
        libgomp1 \
        libglib2.0-0 \
        libgl1 \
    && rm -rf /var/lib/apt/lists/*

# Create a virtual environment so the runtime stage can copy just /venv
RUN python -m venv /venv
ENV PATH="/venv/bin:$PATH"

# Copy and install Python requirements
COPY requirements.txt .
RUN pip install --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt


# ── Stage 2: runtime image ────────────────────────────────────────────────────
FROM python:3.11-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PATH="/venv/bin:$PATH" \
    # TensorFlow: suppress verbose startup messages
    TF_CPP_MIN_LOG_LEVEL=2

WORKDIR /app

# Install only the runtime system libraries (no build tools)
RUN apt-get update && apt-get install -y --no-install-recommends \
        libgomp1 \
        libglib2.0-0 \
        libgl1 \
    && rm -rf /var/lib/apt/lists/*

# Copy the pre-built virtual environment from the builder stage
COPY --from=builder /venv /venv

# Copy application source code
COPY app/       ./app/
COPY main.py    .

# Create the logs directory (app writes here at runtime)
RUN mkdir -p logs

# Copy model artifacts
# NOTE: Place your trained weight files in ./weights/ before building.
COPY weights/   ./weights/

# Create a non-root user for security
RUN useradd --create-home appuser && \
    chown -R appuser:appuser /app
USER appuser

# Expose the API port
EXPOSE 8000

# Health check — Docker will mark the container unhealthy if /health fails
HEALTHCHECK --interval=30s --timeout=10s --start-period=60s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')"

# ── Default command ───────────────────────────────────────────────────────────
# Uvicorn with 1 worker (model is loaded once per process).
# For production behind a load balancer, scale horizontally (multiple containers)
# rather than using multiple workers per container.
CMD ["uvicorn", "main:app", \
     "--host", "0.0.0.0", \
     "--port", "8000", \
     "--workers", "1", \
     "--log-level", "warning"]
