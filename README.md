# 🧠 NeuroVision Studio Enterprise

![TensorFlow.js](https://img.shields.io/badge/TensorFlow.js-WebGL_2.0-FF6F00?style=flat-square&logo=tensorflow&logoColor=white)
![Vite](https://img.shields.io/badge/Vite-Frontend-646CFF?style=flat-square&logo=vite&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-Telemetry_API-009688?style=flat-square&logo=fastapi&logoColor=white)
![SQLite](https://img.shields.io/badge/SQLite-SQLAlchemy-003B57?style=flat-square&logo=sqlite&logoColor=white)
![Pytest](https://img.shields.io/badge/Tests-Pytest_Passing-22C55E?style=flat-square&logo=pytest&logoColor=white)

**NeuroVision Studio Enterprise** is an **Edge AI & Explainable Computer Vision (XAI) Suite** combining in-browser deep learning inference (**TensorFlow.js**, **MobileNetV2**, **COCO-SSD**, **Custom 10-Class CNN**, **Grad-CAM**) with an optional **FastAPI + SQLAlchemy + SQLite** telemetry backend and **Python Keras-to-TFJS** training pipeline.

---

## 📸 Screenshots

### Vision Hub — In-Browser Edge Inference & Multi-Class Probabilities
![NeuroVision Vision Hub](images/vision-hub.png)

### Explainable AI (XAI) — Grad-CAM Thermal Heatmap & 4-Stage CNN Pipeline
![NeuroVision XAI Grad-CAM](images/xai-gradcam.png)

---

## 🚀 Key Capabilities

- **In-Browser Edge Inference (TensorFlow.js + WebGL):** Zero server upload latency with automatic local Custom CNN fallback when offline.
- **Dual Vision Models & Object Detection:**
  - **MobileNetV2 (1,000 ImageNet classes)**
  - **Custom 10-Class Vehicle Vision CNN** (`public/models/custom_cnn/model.json`)
  - **COCO-SSD** real-time bounding-box object detection
- **Explainable AI (XAI) Lab:**
  - **Grad-CAM** gradient class activation heatmaps
  - **4-Stage CNN Feature Pipeline Inspector** (Normalized Tensor → Conv2D Spatial Filters → Activation Map → Dense Feature Activations)
  - **Semantic Segmentation & Compositing** (Bokeh blur, background removal, chroma key)
- **Teachable Studio & Visual Similarity Engine:** Client-side KNN transfer learning and embedding similarity search.
- **Batch Processing & Adversarial Augmentation Studio:** Bulk image classification with CSV/JSON export and live brightness/contrast/noise/blur/rotation robustness testing.
- **FastAPI Telemetry & Analytics Server (`backend/`):** Async telemetry ingestion (`/api/log-inference`), aggregated latency/class analytics (`/api/analytics`), and localStorage fallback when offline.
- **Python Training & TFJS Export (`python_pipeline/`):** Train custom Keras CNNs and export directly to TensorFlow.js format.

---

## 📂 Project Structure

```text
neurovision-studio/
├── index.html                   # Four-workspace enterprise UI
├── vite.config.js               # Vite dev/build configuration
├── package.json                 # Frontend dependencies & scripts
├── src/
│   ├── main.js                  # Application orchestrator
│   ├── ml/                      # modelService, gradCam, objectDetector, segmenter, teachableStudio, similarityEngine
│   ├── ui/                      # dropzone, webcamManager, pipelineVisualizer, batchProcessor, analyticsDashboard
│   └── styles/main.css          # Design system
├── public/
│   ├── models/custom_cnn/       # Pre-exported TensorFlow.js CNN topology & weights
│   └── samples/                 # Built-in benchmark test images
├── backend/
│   ├── app.py                   # FastAPI telemetry & analytics endpoints
│   ├── database.py              # SQLAlchemy + SQLite engine
│   ├── models.py                # InferenceLog ORM model
│   └── requirements.txt         # Backend Python dependencies
├── python_pipeline/
│   ├── train_cnn.py             # Custom Keras CNN training script
│   └── export_to_tfjs.py        # Keras-to-TFJS exporter
├── tests/
│   └── test_backend.py          # FastAPI telemetry API tests
├── images/
│   ├── vision-hub.png           # Vision Hub screenshot
│   └── xai-gradcam.png          # XAI Grad-CAM & feature pipeline screenshot
└── README.md                    # Project documentation
```

---

## ⚙️ Getting Started Locally

### 1. Clone the Repository
```bash
git clone https://github.com/aleezaumer46/neurovision-studio.git
cd neurovision-studio
```

### 2. Frontend Setup & Run
```bash
npm install
npm run dev
```
Open `http://localhost:5173/` in your browser.

To create and preview a production build:
```bash
npm run build
npm run preview
```

### 3. Optional — FastAPI Telemetry Backend
```bash
pip install -r backend/requirements.txt
uvicorn backend.app:app --host 127.0.0.1 --port 8000 --reload
```

---

## 🧪 Verification & Tests

```bash
npm run build
pytest -v
```

---

## 👩‍💻 Author

**Aleeza Umer** — BSAI Student | AI & Machine Learning Enthusiast  
GitHub: [@aleezaumer46](https://github.com/aleezaumer46)
