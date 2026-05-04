# 🌱 PlantGuard — AI-Powered Plant Disease Detection System

> An end-to-end deep learning system for real-time plant disease detection with NVIDIA Triton Inference Server and Generative AI integration.

[![Python](https://img.shields.io/badge/Python-3.11-blue)](https://python.org)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.104-green)](https://fastapi.tiangolo.com)
[![React](https://img.shields.io/badge/React-18-blue)](https://reactjs.org)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.13-orange)](https://tensorflow.org)
[![Docker](https://img.shields.io/badge/Docker-Compose-blue)](https://docker.com)
[![NVIDIA Triton](https://img.shields.io/badge/NVIDIA-Triton-green)](https://developer.nvidia.com/triton-inference-server)
[![License](https://img.shields.io/badge/License-MIT-yellow)](LICENSE)

---

## 📌 Overview

**PlantGuard** is a production-ready, full-stack plant disease detection system that combines:

- 🧠 **EfficientNetB0** deep learning model with **97.26% validation accuracy**
- ⚡ **NVIDIA Triton Inference Server** for GPU-accelerated ONNX model serving
- 🤖 **Groq API (Llama 3.1 8B)** for AI-generated treatment recommendations
- 🐳 **Docker Compose** containerization with 3 services
- 🌐 **React TypeScript** frontend + **FastAPI** Python backend

**Developed by:** Santhosh Kumar N  
**Institution:** SRM Institute of Science and Technology, Kattankulathur  
**Department:** Computer Science with Artificial Intelligence and Machine Learning  
**Email:** sd8663@srmist.edu.in  
**GitHub:** [Sandy403/PlantGuard](https://github.com/Sandy403/PlantGuard)

---

## ✨ Features

- 🎯 **97.26% Accuracy** — EfficientNetB0 fine-tuned on PlantVillage dataset
- 🖼️ **Drag & Drop Upload** — Easy image submission interface
- ⚡ **GPU-Accelerated Inference** — NVIDIA Triton Inference Server with CUDA 13.0
- 🤖 **AI Advisory** — Groq LLM generates cause, symptoms, treatment & prevention
- 🔄 **ONNX Model Export** — Optimized for Triton deployment
- 🐳 **Fully Containerized** — Docker Compose with 3 services
- 🔒 **Secure** — Rate limiting, CORS protection, input validation

---

## 🏗️ System Architecture

```
User (Browser)
     ↓
React TypeScript Frontend (Port 3000)
     ↓
FastAPI Python Backend (Port 8000)
     ↓              ↓
NVIDIA Triton    Groq API
Inference Server (Llama 3.1 8B)
(Port 8900)
     ↓
EfficientNetB0
ONNX Model
(GPU/CUDA)
```

---

## 🎯 Supported Plant Diseases (15 Classes)

| Plant | Diseases |
|-------|----------|
| 🫑 Pepper | Bacterial Spot, Healthy |
| 🥔 Potato | Early Blight, Late Blight, Healthy |
| 🍅 Tomato | Bacterial Spot, Early Blight, Late Blight, Leaf Mold, Septoria Leaf Spot, Spider Mites, Target Spot, Yellow Leaf Curl Virus, Mosaic Virus, Healthy |

---

## 🛠️ Tech Stack

### Frontend
- **React 18** with TypeScript
- **Vite** for fast development
- **TailwindCSS** for styling
- **React Dropzone** for file uploads

### Backend
- **FastAPI** Python API framework
- **TensorFlow 2.13** + **Keras**
- **ONNX Runtime** for model inference
- **Pillow** for image processing
- **Groq API** for LLM integration

### Inference & Deployment
- **NVIDIA Triton Inference Server 24.01**
- **ONNX** model format
- **Docker Compose** v3.8
- **NVIDIA CUDA 13.0**

---

## 🚀 Quick Start

### Prerequisites

- Windows 11 / Ubuntu 22.04
- NVIDIA GPU with CUDA support
- Docker Desktop with GPU support
- Node.js 18+
- Python 3.11+

### Option 1 — Pull from Docker Hub (Recommended)

```bash
# Pull images
docker pull nightfury192/plant-disease-backend:v1.0
docker pull nightfury192/plant-disease-frontend:v1.0
docker pull nvcr.io/nvidia/tritonserver:24.01-py3

# Create .env file
echo "GROQ_API_KEY=your_groq_api_key" > .env

# Run with docker-compose
docker-compose up -d
```

Access the app at: **http://localhost:3000**

---

### Option 2 — Run Locally (Development)

#### 1. Clone Repository

```bash
git clone https://github.com/Sandy403/PlantGuard.git
cd PlantGuard
```

#### 2. Backend Setup

```bash
cd backend
python -m venv venv

# Windows
venv\Scripts\activate

# Linux/Mac
source venv/bin/activate

pip install -r requirements.txt
```

Create `backend/.env`:
```ini
CORS_ORIGINS=http://localhost:5173,http://localhost:3000
MODEL_PATH=models/plant_disease_model.h5
CLASS_NAMES_PATH=models/class_names.json
TRITON_URL=http://localhost:8900
GROQ_API_KEY=your_groq_api_key_here
LLM_MODEL=llama-3.1-8b-instant
```

Start backend:
```bash
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

#### 3. Frontend Setup

```bash
cd frontend
npm install
```

Create `frontend/.env`:
```ini
VITE_API_URL=http://localhost:8000
```

Start frontend:
```bash
npm run dev
```

#### 4. Start Triton Inference Server

```bash
docker run --gpus all --rm -d \
  --name triton_server \
  -p 8900:8000 -p 8901:8001 -p 8902:8002 \
  -v ./triton_models:/models \
  nvcr.io/nvidia/tritonserver:24.01-py3 \
  tritonserver --model-repository=/models
```

#### 5. Access the Application

| Service | URL |
|---------|-----|
| Frontend | http://localhost:5175 |
| Backend API | http://localhost:8000 |
| API Docs (Swagger) | http://localhost:8000/docs |
| Health Check | http://localhost:8000/health |
| Triton Metrics | http://localhost:8902/metrics |

---

## 📊 Model Training

The model was trained using a two-phase transfer learning strategy:

```bash
# Install Jupyter
pip install jupyter

# Launch training notebook
jupyter notebook PlantDiseaseDetection.ipynb
```

**Training Configuration:**
- Base Model: EfficientNetB0 (ImageNet pretrained)
- Dataset: PlantVillage (~690MB, 15 classes)
- Phase 1: 5 epochs (frozen base layers)
- Phase 2: 5 epochs (fine-tune last 20 layers)
- Batch Size: 16 (optimized for 6GB VRAM)
- Final Accuracy: **97.26%**
- GPU: NVIDIA RTX 3050 (CUDA 13.0)

---

## 🔄 ONNX Export for Triton

```bash
python scripts/convert_to_onnx.py
```

This exports the trained `.h5` model to ONNX format and places it in the Triton model repository at `triton_models/plant_disease/1/model.onnx`.

---

## 🐳 Docker Compose Deployment

```bash
# Build all services
docker-compose build

# Start all services
docker-compose up -d

# Check status
docker-compose ps

# Stop all services
docker-compose down
```

**Services:**
| Service | Image | Port |
|---------|-------|------|
| triton | nvcr.io/nvidia/tritonserver:24.01-py3 | 8900 |
| backend | nightfury192/plant-disease-backend:v1.0 | 8080 |
| frontend | nightfury192/plant-disease-frontend:v1.0 | 3000 |

---

## 📡 API Endpoints

### Health Check
```http
GET /health
```

### Disease Prediction
```http
POST /api/predict
Content-Type: multipart/form-data

file: <plant_leaf_image>
```

**Response:**
```json
{
  "top_prediction": {
    "disease": "Tomato_Late_blight",
    "confidence": 99.5,
    "plant": "Tomato",
    "severity": "moderate"
  },
  "inference_ms": 142
}
```

### AI Disease Insights
```http
POST /api/explain
Content-Type: application/json

{
  "disease_name": "Tomato Late Blight",
  "confidence": 99.5
}
```

**Response:**
```json
{
  "disease_name": "Tomato Late Blight",
  "cause": "Caused by the oomycete pathogen Phytophthora infestans",
  "symptoms": ["Dark brown lesions", "White mold on leaf underside", "Rapid wilting"],
  "treatment": ["Apply copper fungicide", "Remove infected plants", "Improve air circulation"],
  "prevention": ["Avoid overhead watering", "Use resistant varieties", "Practice crop rotation"],
  "severity": "High"
}
```

---

## 📈 Performance Metrics

| Metric | Value |
|--------|-------|
| Validation Accuracy | **97.26%** |
| Disease Classes | 15 |
| Inference Latency (Triton) | 115-165 ms |
| ONNX Model Size | 16.5 MB |
| GPU | NVIDIA RTX 3050 (6GB VRAM) |
| CUDA Version | 13.0 |

---

## 🔐 Environment Variables

| Variable | Description |
|----------|-------------|
| `GROQ_API_KEY` | Groq API key (free at console.groq.com) |
| `MODEL_PATH` | Path to trained model .h5 file |
| `TRITON_URL` | Triton server URL |
| `CORS_ORIGINS` | Allowed frontend origins |
| `LLM_MODEL` | Groq model name |

---

## 📄 License

This project is licensed under the **MIT License** — see the [LICENSE](LICENSE) file for details.

---

## 🙏 Acknowledgements

- [PlantVillage Dataset](https://github.com/spMohanty/PlantVillage-Dataset) — Hughes & Salathé (2015)
- [NVIDIA Triton Inference Server](https://developer.nvidia.com/triton-inference-server)
- [Groq API](https://console.groq.com) — Llama 3.1 8B Instant
- [EfficientNet](https://arxiv.org/abs/1905.11946) — Tan & Le (2019)

---

**Made with ❤️ by Santhosh Kumar N — SRM Institute of Science and Technology**
