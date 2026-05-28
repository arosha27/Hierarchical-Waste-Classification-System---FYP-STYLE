# ♻️ WasteVision AI — FastAPI Backend

> **Automated Three-Stage Waste Classification System**  
> EfficientNetB3 + CBAM + 7× ELM Ensemble · 36 Fine-grained Classes · 3-Stage Hierarchy

---

## 📁 Project Structure

```
wastevision-api/
│
├── app/
│   ├── api/
│   │   └── routes/
│   │       ├── health.py          ← GET /health
│   │       └── predict.py         ← POST /predict
│   │
│   ├── core/
│   │   ├── config.py              ← All settings (pydantic-settings)
│   │   ├── constants.py           ← Stage mappings, disposal guides
│   │   ├── logging_config.py      ← Rotating file + console logging
│   │   └── middleware.py          ← Global exception handler + request logger
│   │
│   ├── models/
│   │   └── architecture.py        ← Keras model graph (MUST match training)
│   │
│   ├── schemas/
│   │   └── schemas.py             ← Pydantic request/response models
│   │
│   ├── services/
│   │   ├── model_loader.py        ← Singleton artifact loader (startup)
│   │   └── prediction_service.py  ← CNN / TTA / ELM inference pipeline
│   │
│   └── utils/
│       ├── exceptions.py          ← Custom exception hierarchy
│       └── image_utils.py         ← Validation + preprocessing
│
├── weights/                       ← Place model artifacts here
│   ├── best_accuracy.weights.h5
│   ├── elm_ensemble.pkl
│   ├── feature_scaler.pkl
│   ├── class_indices.json
│   └── calibration.json           ← Optional (T=1.0 default if absent)
│
├── logs/                          ← Auto-created at runtime
│   └── app.log
│
├── tests/
│   └── test_api.py
│
├── main.py                        ← FastAPI app entry point
├── requirements.txt
├── Dockerfile
├── docker-compose.yml
├── .env.example
├── .dockerignore
├── .gitignore
└── start.sh
```

---

## 🚀 Quick Start (Local — No Docker)

### Prerequisites
- Python 3.11+
- Your trained artifacts placed in `weights/`

### Steps

```bash
# 1. Clone / copy the project
cd wastevision-api

# 2. Create a virtual environment
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Copy and edit configuration
cp .env.example .env
# Edit .env if needed

# 5. Place model artifacts
# Copy into weights/:
#   best_accuracy.weights.h5
#   elm_ensemble.pkl
#   feature_scaler.pkl
#   class_indices.json
#   calibration.json  (optional)

# 6. Start the server (development mode with auto-reload)
chmod +x start.sh
./start.sh

# Or directly with uvicorn:
uvicorn main:app --host 0.0.0.0 --port 8000 --reload
```

API will be live at: **http://localhost:8000**

---

## 🐳 Docker Deployment

### Build and run with a single command

```bash
# Build the image
docker build -t wastevision-api:latest .

# Run the container
docker run -d \
  --name wastevision \
  -p 8000:8000 \
  -v $(pwd)/logs:/app/logs \
  wastevision-api:latest

# View logs
docker logs -f wastevision
```

### Using Docker Compose (recommended)

```bash
# First run (build + start)
docker compose up --build

# Detached (background)
docker compose up -d

# View logs
docker compose logs -f api

# Stop
docker compose down

# Rebuild after code change
docker compose up --build --force-recreate
```

---

## 📡 API Endpoints

### `GET /health` — Liveness + Readiness Probe

```bash
curl http://localhost:8000/health
```

**Response:**
```json
{
  "status": "running",
  "model_loaded": true,
  "version": "1.0.0"
}
```

---

### `POST /predict` — Classify a Waste Image

#### Parameters

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `file` | File (multipart) | required | Image to classify (jpg/jpeg/png/webp/bmp) |
| `mode` | Query string | `elm` | Inference mode: `cnn` \| `tta` \| `elm` |

#### Inference Modes

| Mode | Speed | Description |
|------|-------|-------------|
| `cnn` | Fast (~20-30 ms) | Single EfficientNetB3 forward pass |
| `tta` | Slow (~100-150 ms) | 5-pass Test-Time Augmentation, averaged |
| `elm` | Medium (~40-60 ms) | 7-classifier ELM ensemble with majority vote |

---

## 🧪 Testing the API

### cURL Examples

```bash
# Health check
curl -X GET "http://localhost:8000/health"

# Predict with ELM (default, recommended)
curl -X POST "http://localhost:8000/predict" \
  -F "file=@/path/to/plastic_bottle.jpg"

# Predict with CNN only (fastest)
curl -X POST "http://localhost:8000/predict?mode=cnn" \
  -F "file=@/path/to/image.jpg"

# Predict with TTA (most robust)
curl -X POST "http://localhost:8000/predict?mode=tta" \
  -F "file=@/path/to/image.jpg"
```

### Python Example

```python
import requests

url = "http://localhost:8000/predict"

with open("image.jpg", "rb") as f:
    response = requests.post(
        url,
        files={"file": ("image.jpg", f, "image/jpeg")},
        params={"mode": "elm"},
    )

result = response.json()
print(f"Predicted class : {result['predicted_class']}")
print(f"Confidence      : {result['confidence']:.2%}")
print(f"Stage 2         : {result['hierarchy']['stage2_mid']}")
print(f"Stage 1         : {result['hierarchy']['stage1_broad']}")
print(f"Inference time  : {result['inference_time_ms']:.1f} ms")
```

### Postman

1. **Method**: POST
2. **URL**: `http://localhost:8000/predict?mode=elm`
3. **Body**: form-data → key: `file`, type: File, value: pick your image

---

## 📊 Response Examples

### Successful Classification (HTTP 200)

```json
{
  "predicted_class": "O_Plastic Bottle",
  "confidence": 0.943,
  "hierarchy": {
    "stage3_fine": "O_Plastic Bottle",
    "stage2_mid": "E_Polymer (Petrolium Based)",
    "stage1_broad": "B-Non Biodegradable"
  },
  "top5_probabilities": [
    {"label": "O_Plastic Bottle",   "probability": 0.943},
    {"label": "Q_Plastic Containers","probability": 0.031},
    {"label": "R_Plastic Cups",     "probability": 0.012},
    {"label": "N_Plastic Bag",      "probability": 0.009},
    {"label": "S_Tetra Pak",        "probability": 0.003}
  ],
  "disposal_guide": "Check resin code (#1-#7). Rigid plastics go to recycling; soft film to plastic bag drop-off.",
  "environmental_impact": "Recycling plastic bottles saves energy and reduces ocean plastic pollution.",
  "is_out_of_distribution": false,
  "inference_time_ms": 43.2,
  "model_mode": "elm"
}
```

### Out-Of-Distribution Image (HTTP 202)

```json
{
  "is_out_of_distribution": true,
  "message": "The uploaded image does not appear to contain recognisable waste. Please upload a clear photo of the item to classify.",
  "max_confidence": 0.17,
  "normalised_entropy": 0.95,
  "inference_time_ms": 28.1,
  "model_mode": "elm"
}
```

---

## 📖 API Documentation

Once the server is running:

| Interface | URL |
|-----------|-----|
| Swagger UI | http://localhost:8000/docs |
| ReDoc | http://localhost:8000/redoc |
| OpenAPI JSON | http://localhost:8000/openapi.json |

---

## 🧪 Running Tests

```bash
pip install pytest pytest-asyncio httpx
pytest tests/ -v
```

---

## ☁️ Cloud Deployment Notes

### AWS (ECS / Fargate)
1. Push image to ECR: `docker tag wastevision-api:latest <ecr-url>/wastevision-api:latest`
2. Create ECS Task Definition pointing to the ECR image
3. Set environment variables via ECS Task Definition environment section
4. Mount EFS volume for weights/ if you want dynamic updates

### Azure (Container Instances / AKS)
1. Push to ACR: `az acr build --registry <name> --image wastevision-api:latest .`
2. Deploy as Container Instance or AKS Pod

### GCP (Cloud Run)
```bash
gcloud run deploy wastevision-api \
  --image gcr.io/PROJECT_ID/wastevision-api \
  --platform managed \
  --memory 4Gi \
  --cpu 2 \
  --port 8000
```

---

## ⚙️ Configuration Reference

All settings can be set via environment variables or `.env` file.

| Variable | Default | Description |
|----------|---------|-------------|
| `PORT` | `8000` | Server port |
| `LOG_LEVEL` | `INFO` | Logging level |
| `OOD_THRESHOLD` | `0.30` | Min confidence before OOD flag |
| `TTA_PASSES` | `5` | Number of TTA augmentation passes |
| `MAX_UPLOAD_SIZE_MB` | `10` | Max image upload size |
| `ALLOWED_ORIGINS` | `*` | CORS allowed origins |
| `WEIGHTS_DIR` | `weights` | Directory containing artifacts |
