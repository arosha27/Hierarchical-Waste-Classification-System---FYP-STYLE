#!/usr/bin/env bash
# ─────────────────────────────────────────────────────────────────────────────
# start.sh — Start the WasteVision AI FastAPI backend (local development)
#
# Usage:
#   chmod +x start.sh
#   ./start.sh                  ← development mode (auto-reload)
#   ./start.sh prod             ← production mode (no reload)
# ─────────────────────────────────────────────────────────────────────────────

set -e

# ── Load .env if present ──────────────────────────────────────────────────────
if [ -f ".env" ]; then
    echo "📋 Loading environment from .env …"
    export $(grep -v '^#' .env | xargs)
fi

HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-8000}"
LOG_LEVEL="${LOG_LEVEL:-info}"
MODE="${1:-dev}"

echo "============================================================"
echo " WasteVision AI — FastAPI Backend"
echo " Mode: $MODE  |  Host: $HOST  |  Port: $PORT"
echo "============================================================"

# ── Ensure logs directory exists ──────────────────────────────────────────────
mkdir -p logs

# ── Check weights directory ───────────────────────────────────────────────────
if [ ! -d "weights" ] || [ -z "$(ls -A weights 2>/dev/null)" ]; then
    echo ""
    echo "⚠️  WARNING: weights/ directory is empty."
    echo "   Place the following files in weights/ before running:"
    echo "     - best_accuracy.weights.h5"
    echo "     - elm_ensemble.pkl"
    echo "     - feature_scaler.pkl"
    echo "     - class_indices.json"
    echo "     - calibration.json (optional)"
    echo ""
fi

if [ "$MODE" = "prod" ]; then
    echo "🚀 Starting in PRODUCTION mode …"
    exec gunicorn main:app \
        --bind "${HOST}:${PORT}" \
        --worker-class uvicorn.workers.UvicornWorker \
        --workers 1 \
        --timeout 120 \
        --graceful-timeout 30 \
        --log-level "${LOG_LEVEL}" \
        --access-logfile logs/access.log \
        --error-logfile logs/error.log
else
    echo "🔧 Starting in DEVELOPMENT mode (auto-reload enabled) …"
    exec uvicorn main:app \
        --host "${HOST}" \
        --port "${PORT}" \
        --reload \
        --log-level "${LOG_LEVEL}"
fi
