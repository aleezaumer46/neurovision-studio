# NeuroVision Studio

An interactive computer vision and Explainable AI (XAI) web lab built with **TensorFlow.js**, **Vite**, and an optional **FastAPI + SQLite** telemetry backend. Models run directly in your browser (using WebGL when available, or CPU fallback), so images stay on your device while you inspect predictions, Grad-CAM heatmaps, and layer activations.

## Screenshots

![NeuroVision Vision Hub](images/vision-hub.png)

![NeuroVision XAI Grad-CAM & Feature Pipeline](images/xai-gradcam.png)

## What you can do in it

- **Image Classification & Object Detection:** Switch between **MobileNetV2** (1,000 ImageNet classes), a local **10-class Vehicle Vision CNN** (`public/models/custom_cnn/model.json`, which also works offline), and **COCO-SSD** bounding-box detection—using uploaded images, built-in samples, or live webcam video.
- **Explainable AI (XAI) Lab:** Generate **Grad-CAM** thermal heatmaps showing which regions influenced a prediction, inspect the 4-stage CNN feature pipeline (normalized tensor, spatial filters, activation map, dense activations), and test background blur/removal effects.
- **Teachable Studio & Similarity Search:** Collect custom class examples in the browser with KNN transfer learning and compare image embeddings.
- **Batch Processing & Augmentation Testing:** Run bulk image inference with CSV/JSON export and test how brightness, contrast, noise, blur, or rotation affect model confidence.
- **Telemetry Backend (`backend/`) & Python Training (`python_pipeline/`):** FastAPI + SQLAlchemy + SQLite API for logging inference metrics (`/api/log-inference`, `/api/analytics`, with automatic `localStorage` fallback when offline), plus Keras training and TF.js export scripts.

## Running locally

Clone the repository and start the Vite frontend:

```bash
git clone https://github.com/aleezaumer46/neurovision-studio.git
cd neurovision-studio
npm install
npm run dev
```

Open `http://localhost:5173/` in your browser. To test a production build:

```bash
npm run build
npm run preview
```

If you also want to run the FastAPI telemetry server locally:

```bash
pip install -r backend/requirements.txt
uvicorn backend.app:app --host 127.0.0.1 --port 8000 --reload
```

## Tests

```bash
npm run build
pytest -v
```
