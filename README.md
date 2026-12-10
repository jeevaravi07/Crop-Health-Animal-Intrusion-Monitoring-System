# AgroGuard: Crop Health & Animal Intrusion Monitoring System

An AI-powered smart agriculture and perimeter protection system combining **ESP32-CAM** live video streaming, **Dual-YOLO (YOLOv5/v8/v11)** object detection, and a **Flask** web dashboard with real-time IoT sensor telemetry logging.

---

## Key Features

- **Dual-Model Exclusive Inference:** Sequentially runs `leaf_best.pt` for crop leaf inspection and `animal_best.pt` for wildlife intrusion detection (`dog`, `cat`, `horse`, `deer`, `sheep`, `elephant`), skipping redundant passes once a target is detected.
- **Smart YOLO Loader:** Automatically detects and loads both Ultralytics YOLOv8/v11 weights and legacy YOLOv5 weights via PyTorch Hub.
- **ESP32-CAM MJPEG Streaming:** Auto-discovers active camera stream endpoints (`:81/stream`, `/stream`, `/mjpeg/1`) and renders live annotated frames at `/video_feed`.
- **Automated Deterrence & Watchdog:** Dispatches real-time animal intrusion alerts to remote IoT endpoints and automatically resets state after a configurable timeout (`NO_DETECTION_TIMEOUT_SEC`).
- **IoT Sensor Telemetry & SQLite Logging:** Polls environmental sensor data (temperature, humidity, light, ultrasonic distance, motion, soil moisture, and pump status) and stores historical records in SQLite (`project_data.db`).
- **Session-Protected Dashboard:** Includes user registration/login authentication protecting live camera controls (`/stream`) and telemetry analytics (`/analysis`).

---

## Project Structure

```text
Crop-Health-Animal-Intrusion-Monitoring-System/
├── app.py               # Main Flask application, YOLO inference & IoT API sync
├── train.py             # Custom YOLO training pipeline for leaf & animal datasets
├── requirements.txt     # Python package dependencies
├── leaf_best.pt         # Trained YOLO weights for leaf detection
├── animal_best.pt       # Trained YOLO weights for animal detection
├── templates/           # HTML templates (index, auth, stream, analysis)
└── .gitignore           # Excludes local SQLite DB, cache, and raw datasets