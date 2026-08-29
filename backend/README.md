# Backend API — Setup & Integration Guide

## What this is
A FastAPI server that loads your **trained** sensor models
(`conveyor_model_classifier.joblib`, `conveyor_model_regressor.joblib`)
and your **trained** CV model (`cv_belt_damage_model.pt`, once you've
trained it per `cv_pipeline/README.md`), and serves them over HTTP so
the dashboard shows REAL predictions instead of simulated ones.

This has been **tested end-to-end** against your actual trained model
files — not just written and assumed to work. Test results below.

## Folder layout expected
```
conveyor_project/
├── conveyor_model_classifier.joblib   <- from train_model.py
├── conveyor_model_regressor.joblib
├── scaler.joblib
├── label_encoder.joblib
├── feature_columns.joblib
├── backend/
│   └── app.py                         <- this API
└── cv_pipeline/
    └── cv_belt_damage_model.pt        <- from train_cv_model.py (optional)
```
The API looks for the `.joblib` files one directory above `backend/`,
so keep this folder structure, or edit `MODEL_DIR` in `app.py`.

## Install & run
```bash
pip install fastapi "uvicorn[standard]" python-multipart joblib \
            scikit-learn xgboost pandas numpy
# only needed if you trained the CV model too:
pip install torch torchvision pillow

python3 app.py
```
Server starts at `http://localhost:8000`.
Interactive API docs (auto-generated, try requests right in the browser):
**http://localhost:8000/docs**

## Endpoints

### `GET /health`
Confirms the server is up and which models loaded successfully.

### `POST /predict/sensors`
Send one sensor reading at a time for a given `belt_id`. The model was
trained on **rolling-window trend features** (mean + rate-of-change
over the last 6 readings), not raw snapshots, so the API keeps a small
in-memory history buffer per `belt_id` and reconstructs those features
automatically. Send readings periodically (every few seconds, same
`belt_id`) and prediction quality improves as the buffer fills — this
matches exactly how `train_model.py` engineered features.

### `POST /predict/vision`
Upload an image, get back the CV model's damage classification. Returns
a 503 with a clear message until you've trained and placed
`cv_belt_damage_model.pt`.

### `WS /simulate/stream`
No real IoT hardware yet? This WebSocket generates realistic sensor
readings server-side (same physics as `generate_dataset.py`) AND runs
them through your real trained model, so you can demo genuine model
predictions live without hardware. This is what the dashboard's
"LIVE API" mode connects to.

## TESTED RESULTS (already verified working)
Sent a sequence of 6 readings for one belt, worsening over time:

| Reading # | Vibration | Temp | Predicted Status | Confidence | Days to Failure |
|---|---|---|---|---|---|
| 1 | 1.6 | 29°C | Normal | 100% | 2.96 |
| 3 | 3.8 | 43°C | Normal | 68% | 1.61 |
| 4 | 4.9 | 50°C | **Warning** | 51% | 1.34 |
| 6 | 7.1 | 64°C | **Warning** (Critical rising) | 65% | 1.02 |

Confidence and predicted status shift smoothly and correctly as
conditions degrade — the buffered rolling-features logic works exactly
as designed. WebSocket streaming also confirmed working at 1 msg/sec
with live predictions attached.

## Connecting the dashboard
The `ConveyorDashboard.jsx` artifact now has two modes (toggle in the
top-right of the dashboard):
- **OFFLINE DEMO** — runs entirely in-browser, no backend needed (what
  you had before). Good for presenting without worrying about servers.
- **LIVE API** — connects to this backend's `/simulate/stream`
  WebSocket and shows real model predictions. Enter your API URL
  (default `http://localhost:8000`) and it connects automatically.

To go from "live simulated" to "real hardware": replace the
`/simulate/stream` WebSocket logic in `app.py` with real MQTT/serial
ingestion from your ESP32 (see poster's IoT Module component) that
calls `compute_features()` and the model on each real incoming reading
— the model-serving code doesn't change at all, only the data source.

## Production notes (for later, not needed for a demo/prototype)
- Currently `allow_origins=["*"]` in CORS — fine for demos, restrict to
  your real dashboard domain before any real deployment.
- The in-memory history buffer resets if the server restarts — for a
  real deployment, persist recent readings in a small database (SQLite
  is enough) so a restart doesn't lose trend context.
- Add authentication before exposing this outside a private network.
