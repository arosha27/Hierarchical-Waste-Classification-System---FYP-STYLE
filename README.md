# ♻️ Hierarchical Waste Classification System

> **Automated Three-Stage Waste Classification System**  
> EfficientNetB3 + CBAM + 7× ELM Ensemble · 36 Fine-grained Classes · 3-Stage Hierarchy

---

## 📋 Overview

This project implements an advanced AI-powered waste classification system using a hierarchical three-stage taxonomy. The system can classify waste images into 36 fine-grained categories, organized into 9 mid-level categories and 2 broad categories (Biodegradable vs Non-Biodegradable).

### 🎯 Key Features

- **36 Fine-grained Waste Classes**: From specific items like plastic bottles to broad categories
- **3-Stage Hierarchical Classification**: Fine → Mid → Broad level taxonomy
- **Advanced Model Architecture**: EfficientNetB3 with CBAM attention mechanism
- **Multiple Inference Modes**: CNN-only, Test-Time Augmentation (TTA), and 7× ELM Ensemble
- **Explainability**: Grad-CAM heatmaps for model interpretation
- **Out-of-Distribution Detection**: Identifies non-waste images
- **Temperature-Calibrated Confidence**: Improved probability estimates

### 🏗️ Project Architecture

This project consists of **two independent components** that can be used separately or together:

1. **Streamlit Frontend** (`streamlit_frontend/`) - Interactive web application for waste classification
2. **FastAPI Backend** (`fastapi_backend/`) - RESTful API service for programmatic access

**Note**: Each component can be deployed and used as a standalone project. The Streamlit frontend includes the complete ML pipeline and can run independently. The FastAPI backend provides the same classification capabilities via a REST API for integration with other applications.

---

## 🌐 Live Demo

**Streamlit Frontend Demo**: https://arosha27-hierarchical-waste-classi-streamlit-frontendapp-bpeukn.streamlit.app/

---

## 📁 Project Structure

```
Hierarchical-Waste-Classification-System---FYP-STYLE/
│
├── streamlit_frontend/              ← Standalone Streamlit web application
│   ├── app.py                      ← Main Streamlit application
│   ├── requirements.txt            ← Python dependencies
│   ├── style.css                   ← Custom styling
│   ├── weights/                    ← Model artifacts
│   │   ├── best_accuracy.weights.h5
│   │   ├── elm_ensemble.pkl
│   │   ├── feature_scaler.pkl
│   │   ├── class_indices.json
│   │   └── calibration.json
│   └── smart-waste-classification-using-advance-technique.ipynb
│
├── fastapi_backend/                ← Standalone FastAPI REST API
│   ├── main.py                     ← FastAPI application entry point
│   ├── requirements.txt            ← Python dependencies
│   ├── .env.example                ← Environment configuration template
│   ├── app/
│   │   ├── api/routes/             ← API endpoints
│   │   │   ├── health.py
│   │   │   └── predict.py
│   │   ├── core/                   ← Configuration and constants
│   │   │   ├── config.py
│   │   │   ├── constants.py
│   │   │   ├── logging_config.py
│   │   │   └── middleware.py
│   │   ├── models/                 ← Model architecture
│   │   │   └── architecture.py
│   │   ├── schemas/                ← Pydantic models
│   │   │   └── schemas.py
│   │   ├── services/               ← Business logic
│   │   │   ├── model_loader.py
│   │   │   └── prediction_service.py
│   │   └── utils/                  ← Utilities
│   │       ├── exceptions.py
│   │       └── image_utils.py
│   ├── weights/                    ← Model artifacts (place here)
│   ├── tests/                      ← API tests
│   └── logs/                       ← Application logs
│
└── Report/                         ← Project documentation and presentations
```

---

## 🚀 Streamlit Frontend

### Prerequisites

- Python 3.11+
- pip package manager

### Installation & Setup

```bash
# Navigate to the Streamlit frontend directory
cd streamlit_frontend

# Create a virtual environment (recommended)
python -m venv venv
# On Windows:
venv\Scripts\activate
# On Linux/Mac:
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### Running the Application

```bash
# Run the Streamlit app
streamlit run app.py
```

The application will open in your browser at `http://localhost:8501`

### Features

- **Image Upload**: Drag and drop or browse to upload waste images
- **Multiple Model Modes**:
  - CNN Only: Fast single-pass inference (~20-30ms)
  - CNN + TTA: 5-pass test-time augmentation (~100-150ms)
  - CNN + ELM Ensemble: 7-classifier voting (~40-60ms)
- **Grad-CAM Visualization**: Heatmap overlay showing model attention
- **Hierarchical Display**: Shows classification at all 3 levels
- **Disposal Guides**: Context-aware waste disposal instructions
- **Environmental Impact**: Information about environmental benefits
- **Light/Dark Theme**: Customizable UI theme
- **Responsive Design**: Works on desktop and mobile devices

### Model Artifacts

The Streamlit frontend requires the following model artifacts in the `weights/` directory:

- `best_accuracy.weights.h5` - Trained EfficientNetB3 model weights
- `elm_ensemble.pkl` - 7-classifier ELM ensemble model
- `feature_scaler.pkl` - Feature scaler for ELM inputs
- `class_indices.json` - Class label mappings
- `calibration.json` - Temperature calibration parameters

### Deployment Options

**Streamlit Cloud**: The easiest way to deploy. Connect your GitHub repository and Streamlit Cloud will automatically deploy the app.

**Local Server**: Run locally using `streamlit run app.py` for development or internal use.

---

## 🔌 FastAPI Backend

### Prerequisites

- Python 3.11+
- pip package manager

### Installation & Setup

```bash
# Navigate to the FastAPI backend directory
cd fastapi_backend

# Create a virtual environment (recommended)
python -m venv venv
# On Windows:
venv\Scripts\activate
# On Linux/Mac:
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# Copy environment configuration
cp .env.example .env
# Edit .env to customize settings if needed
```

### Model Artifacts

Place the following model artifacts in the `weights/` directory:

- `best_accuracy.weights.h5` - Trained EfficientNetB3 model weights
- `elm_ensemble.pkl` - 7-classifier ELM ensemble model
- `feature_scaler.pkl` - Feature scaler for ELM inputs
- `class_indices.json` - Class label mappings
- `calibration.json` - Temperature calibration parameters (optional)

### Running the Server

```bash
# Development mode with auto-reload
uvicorn main:app --host 0.0.0.0 --port 8000 --reload

# Production mode
uvicorn main:app --host 0.0.0.0 --port 8000 --workers 4
```

API will be live at: **http://localhost:8000**

### API Endpoints

#### `GET /health` - Health Check

Check if the API is running and models are loaded.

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

#### `POST /predict` - Classify Waste Image

Classify an uploaded waste image.

**Parameters:**
- `file` (multipart/form-data): Image file (jpg/jpeg/png/webp/bmp)
- `mode` (query string): Inference mode - `cnn`, `tta`, or `elm` (default: `elm`)

**Inference Modes:**
- `cnn`: Fast (~20-30ms) - Single EfficientNetB3 forward pass
- `tta`: Slow (~100-150ms) - 5-pass Test-Time Augmentation
- `elm`: Medium (~40-60ms) - 7-classifier ELM ensemble with majority vote

**Example:**
```bash
curl -X POST "http://localhost:8000/predict" \
  -F "file=@/path/to/plastic_bottle.jpg"
```

**Python Example:**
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

### API Documentation

Once the server is running, access interactive API documentation:

- **Swagger UI**: http://localhost:8000/docs
- **ReDoc**: http://localhost:8000/redoc
- **OpenAPI JSON**: http://localhost:8000/openapi.json

### Response Examples

**Successful Classification (HTTP 200):**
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

**Out-of-Distribution Image (HTTP 202):**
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

### Configuration

All settings can be configured via environment variables or `.env` file:

| Variable | Default | Description |
|----------|---------|-------------|
| `PORT` | `8000` | Server port |
| `HOST` | `0.0.0.0` | Server host |
| `LOG_LEVEL` | `INFO` | Logging level |
| `OOD_THRESHOLD` | `0.30` | Min confidence before OOD flag |
| `TTA_PASSES` | `5` | Number of TTA augmentation passes |
| `MAX_UPLOAD_SIZE_MB` | `10` | Max image upload size |
| `ALLOWED_ORIGINS` | `*` | CORS allowed origins |
| `WEIGHTS_DIR` | `weights` | Directory containing artifacts |

### Running Tests

```bash
pip install pytest pytest-asyncio httpx
pytest tests/ -v
```

---

## 🧠 Model Architecture

### Backbone: EfficientNetB3 with CBAM

- **EfficientNetB3**: Pre-trained on ImageNet, fine-tuned for waste classification
- **CBAM Attention**: Convolutional Block Attention Module for improved feature extraction
- **Focal Loss**: Addresses class imbalance in waste datasets
- **Label Smoothing**: Improves generalization and calibration

### Ensemble: Extreme Learning Machine (ELM)

- **7-Classifier Ensemble**: Multiple ELM classifiers with majority voting
- **Feature Extraction**: CNN features fed to ELM for final classification
- **Fast Inference**: ELM provides fast prediction with good accuracy

### Three-Stage Hierarchy

**Stage 3 (Fine-grained - 36 classes):**
- A_Foods, B_Animal Dead Body, C_Cardboard, D_Newspaper, E_Paper Cups, F_Papers
- G_Brown Glass, H_Porcelin, I_Green Glass, J_White Glass
- K_Beverage Cans, L_Construction Scrap, M_Metal Containers
- N_Plastic Bag, O_Plastic Bottle, Q_Plastic Containers, R_Plastic Cups, S_Tetra Pak
- T_Clothes, U_Shoes, V_Gloves
- W_Masks, Z_G_Battery, Z_H_Thermometer
- X_Bandai, Z_B_Electrical Cables, Z_C_Electronic Chips, Z_D_Laptops, Z_E_Small Appliances, Z_F_Smartphones
- Y_Medicine and Medicine Strip, Z_A_A_Syringe, Z_A_Diaper, Z_I_Cigarette Butt, Z_J_Pesticidebottle, Z_K_Spray cans

**Stage 2 (Mid-level - 9 categories):**
- A_Green Waste, B_Recyclable Waste, C_Glass, D_Metal
- E_Polymer (Petroleum Based), F_Leather and Fabric
- G_Medical Waste, H_E Waste, I_Hazardous Waste

**Stage 1 (Broad - 2 categories):**
- A-Biodegradable
- B-Non Biodegradable

---

## 📊 Classification Categories

### Biodegradable Waste
- **Green Waste**: Food scraps, animal waste - Compost or organic collection
- **Environmental Impact**: Reduces landfill methane, supports biogas generation

### Non-Biodegradable Waste
- **Recyclable**: Paper, cardboard, glass, metal - Recycling centers
- **Polymers**: Plastics with resin codes - Sorted by type for recycling
- **Textiles**: Clothes, shoes, gloves - Donation or textile banks
- **Medical**: Masks, batteries, thermometers - Authorized medical waste disposal
- **E-Waste**: Electronics, cables, devices - Certified e-waste facilities
- **Hazardous**: Medicine, syringes, pesticides - Hazardous waste drop-off events

---

## 🔧 Technical Stack

### Streamlit Frontend
- **Framework**: Streamlit 1.45.1
- **Deep Learning**: TensorFlow 2.16.2 (CPU)
- **Image Processing**: Pillow 10.4.0
- **Visualization**: Matplotlib 3.9.4
- **Model Persistence**: joblib, scikit-learn

### FastAPI Backend
- **Framework**: FastAPI 0.115.5
- **Server**: Uvicorn 0.32.1
- **Deep Learning**: TensorFlow 2.17.0
- **Data Validation**: Pydantic 2.10.3
- **Image Processing**: Pillow 11.0.0
- **Testing**: pytest, httpx

---

## 📝 Development

### Adding New Waste Classes

1. Update class mappings in `app/core/constants.py` (FastAPI) or `app.py` (Streamlit)
2. Retrain the model with new classes
3. Update `class_indices.json` with new mappings
4. Place new model weights in `weights/` directory

### Model Training

Model training scripts and notebooks are available in the project. Refer to the Jupyter notebook `smart-waste-classification-using-advance-technique.ipynb` for training procedures.

---

## 🤝 Contributing

Contributions are welcome! Please ensure:
- Code follows existing style
- Tests pass for new features
- Documentation is updated
- Model artifacts are properly documented

---

## 📄 License

This project is licensed under the terms specified in the LICENSE file.

---

## 📧 Contact

For questions or support, please refer to the project repository or contact the development team.

---

## 🙏 Acknowledgments

- EfficientNet architecture by Google Research
- CBAM attention mechanism authors
- Waste dataset contributors
- Open source ML community