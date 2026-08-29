"""
Smart Belt Conveyor Project — Backend API
============================================
Serves the trained models (Random Forest / XGBoost sensor classifier +
regressor, and the ResNet18 CV damage classifier) over HTTP so the
React dashboard (or any client) can get real predictions instead of
simulated ones.

ENDPOINTS
---------
GET  /health
    Simple liveness check.

POST /predict/sensors
    Body: { "belt_id": "CV-01", "vibration_mm_s": 3.2, "temperature_C": 41.0,
             "belt_speed_m_s": 1.18, "load_kg": 44.0, "misalignment_deg": 2.1,
             "tension_pct": 88.0, "acoustic_dB": 63.0 }
    Returns: predicted health_status, per-class probabilities, and
             estimated days_to_failure.
    NOTE: the model was trained on ROLLING features (trend over the last
    ~6 readings), not raw snapshots. This endpoint keeps a small
    in-memory history buffer PER belt_id and computes those rolling
    features automatically -- send readings periodically (e.g. every
    few seconds) for the same belt_id and accuracy will match training.

POST /predict/vision
    multipart/form-data with an image file field named "file".
    Returns: predicted damage class + confidence, for each class.
    Requires cv_belt_damage_model.pt (see ml/cv/README.md for how
    to train it). Falls back to a clear error message if not found --
    this endpoint is fully wired but needs YOUR trained CV weights to
    return real predictions.

WS   /simulate/stream
    WebSocket that emits one simulated sensor reading + live model
    prediction per message, for demo purposes when no real IoT hardware
    is connected yet. Uses the SAME degradation physics as
    generate_dataset.py so it's consistent with your training data.

RUNNING LOCALLY
----------------
    pip install fastapi "uvicorn[standard]" python-multipart joblib \
                scikit-learn xgboost torch torchvision pandas numpy
    python3 app.py
    -> API docs at http://localhost:8000/docs
    -> Dashboard should point its fetch/WebSocket calls at http://localhost:8000
"""

import os
import time
import random
import asyncio
from collections import deque, defaultdict
from typing import Optional

import numpy as np
import pandas as pd
import joblib
from fastapi import FastAPI, File, UploadFile, WebSocket, WebSocketDisconnect, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

# ------------------------------------------------------------------
# APP SETUP
# ------------------------------------------------------------------
app = FastAPI(title="Smart Belt Conveyor API", version="1.0")

# Allow the React dashboard (running on any origin/port during dev) to call this API.
# For production, restrict allow_origins to your actual dashboard domain.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

MODEL_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "ml", "models")  # ml/models/, where .joblib files live
CV_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "ml", "cv")

RAW_FEATURES = [
    "vibration_mm_s", "temperature_C", "belt_speed_m_s",
    "load_kg", "misalignment_deg", "tension_pct", "acoustic_dB",
]
ROLL_WINDOW = 6  # must match train_model.py's WINDOW

# ------------------------------------------------------------------
# LOAD SENSOR MODELS AT STARTUP
# ------------------------------------------------------------------
_sensor_models_loaded = False
classifier = regressor = scaler = label_encoder = feature_cols = None

def load_sensor_models():
    global classifier, regressor, scaler, label_encoder, feature_cols, _sensor_models_loaded
    try:
        classifier = joblib.load(os.path.join(MODEL_DIR, "conveyor_model_classifier.joblib"))
        regressor = joblib.load(os.path.join(MODEL_DIR, "conveyor_model_regressor.joblib"))
        scaler = joblib.load(os.path.join(MODEL_DIR, "scaler.joblib"))
        label_encoder = joblib.load(os.path.join(MODEL_DIR, "label_encoder.joblib"))
        feature_cols = joblib.load(os.path.join(MODEL_DIR, "feature_columns.joblib"))
        _sensor_models_loaded = True
        print(f"[startup] Sensor models loaded. Classes: {list(label_encoder.classes_)}")
    except FileNotFoundError as e:
        print(f"[startup] WARNING: sensor model files not found ({e}). "
              f"Run train_model.py first. /predict/sensors will return an error until then.")

load_sensor_models()

# ------------------------------------------------------------------
# LOAD CV MODEL AT STARTUP (optional -- only if trained)
# ------------------------------------------------------------------
_cv_model = None
_cv_classes = None
_cv_transform = None

def load_cv_model():
    global _cv_model, _cv_classes, _cv_transform
    cv_path = os.path.join(CV_DIR, "cv_belt_damage_model.pt")
    if not os.path.exists(cv_path):
        print(f"[startup] CV model not found at {cv_path}. "
              f"Train it with ml/cv/train_cv_model.py -- /predict/vision will error until then.")
        return
    try:
        import torch
        import torch.nn as nn
        from torchvision import models, transforms

        checkpoint = torch.load(cv_path, map_location="cpu")
        class_names = checkpoint["class_names"]

        model = models.resnet18(weights=None)
        model.fc = nn.Linear(model.fc.in_features, len(class_names))
        model.load_state_dict(checkpoint["model_state_dict"])
        model.eval()

        transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])

        _cv_model, _cv_classes, _cv_transform = model, class_names, transform
        print(f"[startup] CV model loaded. Classes: {class_names}")
    except Exception as e:
        print(f"[startup] Failed to load CV model: {e}")

load_cv_model()

# ------------------------------------------------------------------
# ROLLING HISTORY BUFFER (per belt_id) -- reconstructs the same
# rolling_mean / rate-of-change features the model was trained on.
# ------------------------------------------------------------------
history_buffers = defaultdict(lambda: deque(maxlen=ROLL_WINDOW))


def compute_features(belt_id: str, raw: dict) -> pd.DataFrame:
    """Append the new reading to this belt's history and compute the
    same 21 features (raw + rolling_mean + rate) the model expects."""
    buf = history_buffers[belt_id]
    buf.append(raw)

    df = pd.DataFrame(list(buf))
    row = {}
    for col in RAW_FEATURES:
        row[col] = df[col].iloc[-1]
        row[f"{col}_roll_mean"] = df[col].mean()
        if len(df) > 1:
            row[f"{col}_rate"] = df[col].diff().mean()
        else:
            row[f"{col}_rate"] = 0.0

    return pd.DataFrame([row])[feature_cols]


# ------------------------------------------------------------------
# REQUEST / RESPONSE SCHEMAS
# ------------------------------------------------------------------
class SensorReading(BaseModel):
    belt_id: str = Field(..., json_schema_extra={"example": "CV-01"})
    vibration_mm_s: float = Field(..., json_schema_extra={"example": 3.2})
    temperature_C: float = Field(..., json_schema_extra={"example": 41.0})
    belt_speed_m_s: float = Field(..., json_schema_extra={"example": 1.18})
    load_kg: float = Field(..., json_schema_extra={"example": 44.0})
    misalignment_deg: float = Field(..., json_schema_extra={"example": 2.1})
    tension_pct: float = Field(..., json_schema_extra={"example": 88.0})
    acoustic_dB: float = Field(..., json_schema_extra={"example": 63.0})


class SensorPrediction(BaseModel):
    belt_id: str
    health_status: str
    confidence: float
    probabilities: dict
    days_to_failure: float
    readings_buffered: int
    note: Optional[str] = None


# ------------------------------------------------------------------
# ROUTES
# ------------------------------------------------------------------
@app.get("/health")
def health():
    return {
        "status": "ok",
        "sensor_models_loaded": _sensor_models_loaded,
        "cv_model_loaded": _cv_model is not None,
    }


@app.post("/predict/sensors", response_model=SensorPrediction)
def predict_sensors(reading: SensorReading):
    if not _sensor_models_loaded:
        raise HTTPException(
            status_code=503,
            detail="Sensor models not loaded. Run train_model.py to generate the .joblib files first."
        )

    raw = reading.dict()
    belt_id = raw.pop("belt_id")
    X = compute_features(belt_id, raw)

    pred_idx = classifier.predict(X)[0]
    proba = classifier.predict_proba(X)[0]
    health_status = label_encoder.inverse_transform([pred_idx])[0]
    probabilities = {cls: round(float(p), 4) for cls, p in zip(label_encoder.classes_, proba)}

    days_to_failure = max(0.0, float(regressor.predict(X)[0]))

    n_buffered = len(history_buffers[belt_id])
    note = None
    if n_buffered < ROLL_WINDOW:
        note = (f"Only {n_buffered}/{ROLL_WINDOW} readings buffered for trend features -- "
                f"send a few more readings for this belt_id to reach full accuracy.")

    return SensorPrediction(
        belt_id=belt_id,
        health_status=health_status,
        confidence=round(float(max(proba)), 4),
        probabilities=probabilities,
        days_to_failure=round(days_to_failure, 3),
        readings_buffered=n_buffered,
        note=note,
    )


@app.post("/predict/vision")
async def predict_vision(file: UploadFile = File(...)):
    if _cv_model is None:
        raise HTTPException(
            status_code=503,
            detail="CV model not loaded. Train it with ml/cv/train_cv_model.py and place "
                   "cv_belt_damage_model.pt in the ml/cv/ folder next to this API."
        )
    import torch
    from PIL import Image
    import io

    contents = await file.read()
    image = Image.open(io.BytesIO(contents)).convert("RGB")
    tensor = _cv_transform(image).unsqueeze(0)

    with torch.no_grad():
        outputs = _cv_model(tensor)
        probs = torch.softmax(outputs, dim=1)[0]
        pred_idx = int(probs.argmax())

    return {
        "predicted_class": _cv_classes[pred_idx],
        "confidence": round(float(probs[pred_idx]), 4),
        "probabilities": {cls: round(float(p), 4) for cls, p in zip(_cv_classes, probs)},
    }


@app.websocket("/simulate/stream")
async def simulate_stream(websocket: WebSocket):
    """Streams simulated sensor readings + live model predictions,
    for demoing the dashboard without real IoT hardware connected.
    Uses the same degradation physics as generate_dataset.py."""
    await websocket.accept()
    belt_id = "SIM-01"
    BASELINE = {"vibration_mm_s": 1.5, "temperature_C": 28, "belt_speed_m_s": 1.25,
                "load_kg": 40, "misalignment_deg": 0, "tension_pct": 95, "acoustic_dB": 55}
    FAILURE = {"vibration_mm_s": 7.0, "temperature_C": 65, "misalignment_deg": 8,
               "tension_pct": 55, "acoustic_dB": 90}
    CYCLE_LEN = 240
    tick = 0

    try:
        while True:
            t = (tick % CYCLE_LEN) / CYCLE_LEN
            degradation = t ** 2.2

            raw = {
                "vibration_mm_s": BASELINE["vibration_mm_s"] + degradation * (FAILURE["vibration_mm_s"] - BASELINE["vibration_mm_s"]) + random.gauss(0, 0.25),
                "temperature_C": BASELINE["temperature_C"] + degradation * (FAILURE["temperature_C"] - BASELINE["temperature_C"]) + random.gauss(0, 0.8),
                "belt_speed_m_s": BASELINE["belt_speed_m_s"] - degradation * 0.15 + random.gauss(0, 0.02),
                "load_kg": BASELINE["load_kg"] + random.gauss(0, 4) + (random.uniform(15, 30) if random.random() < 0.04 else 0),
                "misalignment_deg": max(0.0, degradation * FAILURE["misalignment_deg"] + random.gauss(0, 0.3)),
                "tension_pct": BASELINE["tension_pct"] - degradation * (BASELINE["tension_pct"] - FAILURE["tension_pct"]) + random.gauss(0, 1.2),
                "acoustic_dB": BASELINE["acoustic_dB"] + degradation * (FAILURE["acoustic_dB"] - BASELINE["acoustic_dB"]) + random.gauss(0, 1.2),
            }

            payload = {"belt_id": belt_id, "tick": tick, "raw": raw}

            if _sensor_models_loaded:
                X = compute_features(belt_id, raw)
                pred_idx = classifier.predict(X)[0]
                proba = classifier.predict_proba(X)[0]
                payload["health_status"] = label_encoder.inverse_transform([pred_idx])[0]
                payload["confidence"] = round(float(max(proba)), 4)
                payload["days_to_failure"] = round(max(0.0, float(regressor.predict(X)[0])), 3)

            await websocket.send_json(payload)
            tick += 1
            await asyncio.sleep(1.0)
    except WebSocketDisconnect:
        pass


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
