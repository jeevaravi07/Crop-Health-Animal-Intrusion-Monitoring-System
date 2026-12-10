from __future__ import annotations

import os
import time
import json
import sqlite3
import threading
from datetime import datetime
from typing import Optional, Tuple

import cv2
import torch
import requests
from ultralytics import YOLO
from flask import (
    Flask,
    render_template,
    request,
    redirect,
    url_for,
    session,
    Response,
    jsonify,
)

# ==========================================
# CONFIGURATION - ESP32-CAM ONLY
# ==========================================
ESP32_IP = "http://192.168.1.2"
ESP32_STREAM_CANDIDATES = [
    f"{ESP32_IP}:81/stream",
    f"{ESP32_IP}/stream",
    f"{ESP32_IP}/mjpeg/1",
    ESP32_IP,
]

GET_API_URL = "https://aislyntech.com/Asy/49-get.php"
UPDATE_API_URL = "https://aislyntech.com/Asy/51-update.php"

LEAF_MODEL_PATH = "leaf_best.pt"
ANIMAL_MODEL_PATH = "animal_best.pt"
CONF_THRESHOLD = 0.55

TARGET_ANIMALS = {"dog", "cat", "horse", "deer", "sheep", "elephant"}
NO_DETECTION_TIMEOUT_SEC = 2.0
ANIMAL_REFRESH_INTERVAL_SEC = 3.0

DB_PATH = "project_data.db"

# ==========================================
# FLASK & SESSION SETUP
# ==========================================
app = Flask(__name__)
app.secret_key = "agroguard-super-secret-session-key"
os.makedirs("templates", exist_ok=True)


# ==========================================
# DATABASE INITIALIZATION (SQLite)
# ==========================================
def init_db():
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    cur.execute("""
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT UNIQUE NOT NULL,
            password TEXT NOT NULL
        )
    """)
    cur.execute("""
        CREATE TABLE IF NOT EXISTS telemetry_logs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            record_id TEXT,
            temp TEXT,
            hum TEXT,
            light TEXT,
            ultrasonic1 TEXT,
            ultrasonic2 TEXT,
            motion TEXT,
            moisture TEXT,
            pump_status TEXT,
            object_status TEXT,
            created_at TEXT
        )
    """)
    conn.commit()
    conn.close()


init_db()


# ==========================================
# SMART YOLO LOADER
# ==========================================
def load_smart_yolo(model_path: str, conf_thresh: float):
    try:
        model = YOLO(model_path)
        print(f"[INFO] {model_path} loaded as YOLOv8/v11.")
        return ("v8", model)
    except TypeError as e:
        if "YOLOv5" in str(e):
            print(f"[INFO] {model_path} detected as YOLOv5. Loading via torch.hub...")
            model = torch.hub.load(
                "ultralytics/yolov5",
                "custom",
                path=model_path,
                trust_repo=True,
            )
            model.conf = conf_thresh
            return ("v5", model)
        raise e


LEAF_MODEL = load_smart_yolo(LEAF_MODEL_PATH, CONF_THRESHOLD)
ANIMAL_MODEL = load_smart_yolo(ANIMAL_MODEL_PATH, CONF_THRESHOLD)
print("[INFO] Both models loaded successfully.")


def run_single_model(model_tuple, frame, conf_thresh: float):
    version, model = model_tuple

    if version == "v8":
        results = model.predict(frame, conf=conf_thresh, verbose=False)
        boxes = results[0].boxes
        if boxes is not None and len(boxes) > 0:
            annotated = results[0].plot()
            best_idx = int(boxes.conf.argmax())
            top_cls = int(boxes.cls[best_idx])
            top_conf = float(boxes.conf[best_idx])
            label_name = str(model.names[top_cls])
            return True, annotated, label_name, top_conf
        return False, frame, None, 0.0

    elif version == "v5":
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = model(rgb)
        detections = results.xyxy[0]

        if len(detections) > 0:
            results.render()
            annotated_bgr = cv2.cvtColor(results.ims[0], cv2.COLOR_RGB2BGR)
            best_idx = int(detections[:, 4].argmax())
            top_conf = float(detections[best_idx][4])
            top_cls = int(detections[best_idx][5])
            label_name = str(model.names[top_cls])
            return True, annotated_bgr, label_name, top_conf
        return False, frame, None, 0.0


# ==========================================
# GLOBAL ESP32-CAM & DETECTION STATE
# ==========================================
class CameraManager:
    def __init__(self):
        self.cap: Optional[cv2.VideoCapture] = None
        self.is_streaming: bool = False
        self.connected_url: str = ""
        self.status_text: str = "Camera Idle"
        self.detected_category: str = "None"
        self.detected_label: str = "None"
        self.detected_conf: float = 0.0

        self.current_remote_state: Optional[str] = None
        self.last_animal_seen_time: float = 0.0
        self.last_animal_sent_time: float = 0.0
        self.last_api_response: str = "Initializing remote state as 'none'..."
        self.lock = threading.Lock()
        self.api_lock = threading.Lock()

    def start(self) -> Tuple[bool, str]:
        with self.lock:
            if self.is_streaming and self.cap is not None and self.cap.isOpened():
                return True, f"Already connected to {self.connected_url}"

            for url in ESP32_STREAM_CANDIDATES:
                cap = cv2.VideoCapture(url, cv2.CAP_FFMPEG)
                cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                if cap.isOpened():
                    ret, frame = cap.read()
                    if ret and frame is not None:
                        self.cap = cap
                        self.is_streaming = True
                        self.connected_url = url
                        self.status_text = f"Connected to {url}"
                        return True, self.status_text
                cap.release()

            self.is_streaming = False
            self.status_text = f"Failed to connect to ESP32-CAM ({ESP32_IP})"
            send_remote_status_async("none", "none")
            return False, self.status_text

    def read_frame(self):
        with self.lock:
            if not self.is_streaming or self.cap is None or not self.cap.isOpened():
                return False, None
            self.cap.grab()
            return self.cap.retrieve()

    def stop(self):
        with self.lock:
            self.is_streaming = False
            if self.cap is not None:
                self.cap.release()
                self.cap = None
            self.connected_url = ""
            self.status_text = "Camera Stopped"
            self.detected_category = "None"
            self.detected_label = "None"
            self.detected_conf = 0.0
            self.last_animal_seen_time = 0.0

        send_remote_status_async("none", "none")


cam_manager = CameraManager()


def send_remote_status_async(status_value: str, species_value: str = "none"):
    def _worker():
        with cam_manager.api_lock:
            try:
                params = {"animal": status_value, "species": species_value}
                resp = requests.get(UPDATE_API_URL, params=params, timeout=5)
                if resp.status_code == 200:
                    cam_manager.current_remote_state = status_value
                cam_manager.last_api_response = (
                    f"[{datetime.now().strftime('%H:%M:%S')}] Updated 51-update.php "
                    f"as '{status_value}' ({species_value}) -> HTTP {resp.status_code}"
                )
                print("[API UPDATE]", cam_manager.last_api_response)
            except Exception as e:
                cam_manager.last_api_response = f"Update failed ({status_value}): {str(e)}"
                print("[API ERROR]", e)

    threading.Thread(target=_worker, daemon=True).start()


def remote_state_watchdog():
    while True:
        try:
            now = time.time()
            if not cam_manager.is_streaming:
                if cam_manager.current_remote_state != "none":
                    send_remote_status_async("none", "none")
            else:
                if (
                    cam_manager.current_remote_state == "animal"
                    and (now - cam_manager.last_animal_seen_time) >= NO_DETECTION_TIMEOUT_SEC
                ):
                    send_remote_status_async("none", "none")
                elif cam_manager.current_remote_state is None:
                    send_remote_status_async("none", "none")
        except Exception as e:
            print("[WATCHDOG WARNING]", e)

        time.sleep(0.25)


send_remote_status_async("none", "none")
threading.Thread(target=remote_state_watchdog, daemon=True).start()


def process_exclusive_frame(frame):
    now = time.time()

    # 1. Check Leaf Model first
    leaf_found, annotated, label, conf = run_single_model(
        LEAF_MODEL, frame, CONF_THRESHOLD
    )
    if leaf_found:
        cam_manager.detected_category = "Leaf"
        cam_manager.detected_label = label
        cam_manager.detected_conf = round(conf * 100, 1)
        cam_manager.status_text = f"LEAF DETECTED: {label} ({conf:.0%}) | Animal Model Skipped"

        if (
            cam_manager.current_remote_state == "animal"
            and (now - cam_manager.last_animal_seen_time) >= NO_DETECTION_TIMEOUT_SEC
        ):
            send_remote_status_async("none", "none")
        return annotated

    # 2. Check Animal Model
    animal_found, annotated, label, conf = run_single_model(
        ANIMAL_MODEL, frame, CONF_THRESHOLD
    )
    if animal_found:
        cam_manager.detected_category = "Animal"
        cam_manager.detected_label = label
        cam_manager.detected_conf = round(conf * 100, 1)
        cam_manager.status_text = f"ANIMAL DETECTED: {label} ({conf:.0%}) | Leaf Model Skipped"

        clean_label = label.strip().lower()
        if any(target in clean_label for target in TARGET_ANIMALS):
            cam_manager.last_animal_seen_time = now
            if (
                cam_manager.current_remote_state != "animal"
                or (now - cam_manager.last_animal_sent_time) >= ANIMAL_REFRESH_INTERVAL_SEC
            ):
                cam_manager.last_animal_sent_time = now
                send_remote_status_async("animal", clean_label)
        else:
            if (
                cam_manager.current_remote_state == "animal"
                and (now - cam_manager.last_animal_seen_time) >= NO_DETECTION_TIMEOUT_SEC
            ):
                send_remote_status_async("none", "none")

        return annotated

    # 3. Neither detected
    cam_manager.detected_category = "Scanning"
    cam_manager.detected_label = "None"
    cam_manager.detected_conf = 0.0
    cam_manager.status_text = "ESP32-CAM Active — Scanning for Leaf or Animal..."

    if (
        cam_manager.current_remote_state == "animal"
        and (now - cam_manager.last_animal_seen_time) >= NO_DETECTION_TIMEOUT_SEC
    ):
        send_remote_status_async("none", "none")

    return frame


def generate_mjpeg():
    while cam_manager.is_streaming:
        try:
            ret, frame = cam_manager.read_frame()
            if not ret or frame is None:
                if not cam_manager.is_streaming:
                    break
                time.sleep(0.03)
                continue

            frame = cv2.resize(frame, (720, 480))
            annotated_frame = process_exclusive_frame(frame)

            ok, buffer = cv2.imencode(
                ".jpg", annotated_frame, [int(cv2.IMWRITE_JPEG_QUALITY), 85]
            )
            if not ok:
                continue

            yield (
                b"--frame\r\n"
                b"Content-Type: image/jpeg\r\n\r\n" + buffer.tobytes() + b"\r\n"
            )
            time.sleep(0.02)
        except Exception as e:
            if not cam_manager.is_streaming:
                break
            print(f"[STREAM WARNING] Frame error: {e}")
            time.sleep(0.05)


# ==========================================
# AUTHENTICATION HELPER
# ==========================================
def get_current_user() -> Optional[str]:
    return session.get("user")


def get_all_telemetry_logs():
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    cur.execute("""
        SELECT id, record_id, temp, hum, light, ultrasonic1, ultrasonic2,
               motion, moisture, pump_status, object_status, created_at
        FROM telemetry_logs
        ORDER BY id DESC
    """)
    rows = cur.fetchall()
    conn.close()
    return [
        {
            "row_num": r[0],
            "id": r[1],
            "temp": r[2],
            "hum": r[3],
            "light": r[4],
            "ultrasonic1": r[5],
            "ultrasonic2": r[6],
            "motion": r[7],
            "moisture": r[8],
            "pump_status": r[9],
            "object_status": r[10],
            "created_at": r[11],
        }
        for r in rows
    ]


# ==========================================
# PAGE ROUTES
# ==========================================
@app.route("/", methods=["GET"])
def index_page():
    return render_template("index.html", user=get_current_user())


@app.route("/auth", methods=["GET"])
def auth_page():
    if get_current_user():
        return redirect(url_for("stream_page"))
    return render_template("auth.html", error=None, success=None)


@app.route("/login", methods=["POST"])
def login_submit():
    username = request.form.get("username", "").strip()
    password = request.form.get("password", "")

    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    cur.execute(
        "SELECT id, username FROM users WHERE username = ? AND password = ?",
        (username, password),
    )
    user = cur.fetchone()
    conn.close()

    if user:
        session["user"] = user[1]
        return redirect(url_for("stream_page"))

    return render_template(
        "auth.html",
        error="Invalid username or password.",
        success=None,
    )


@app.route("/register", methods=["POST"])
def register_submit():
    clean_user = request.form.get("username", "").strip()
    password = request.form.get("password", "")

    if not clean_user or not password:
        return render_template(
            "auth.html",
            error="Username and password are required.",
            success=None,
        )

    try:
        conn = sqlite3.connect(DB_PATH)
        cur = conn.cursor()
        cur.execute(
            "INSERT INTO users (username, password) VALUES (?, ?)",
            (clean_user, password),
        )
        conn.commit()
        conn.close()
        return render_template(
            "auth.html",
            error=None,
            success="Registration successful! Please log in.",
        )
    except sqlite3.IntegrityError:
        return render_template(
            "auth.html",
            error="Username already exists.",
            success=None,
        )


@app.route("/logout", methods=["GET"])
def logout():
    cam_manager.stop()
    session.clear()
    return redirect(url_for("auth_page"))


@app.route("/stream", methods=["GET"])
def stream_page():
    user = get_current_user()
    if not user:
        return redirect(url_for("auth_page"))

    return render_template(
        "stream.html",
        user=user,
        esp32_ip=ESP32_IP,
        is_streaming=cam_manager.is_streaming,
        target_animals=sorted(list(TARGET_ANIMALS)),
    )


@app.route("/analysis", methods=["GET"])
def analysis_page():
    user = get_current_user()
    if not user:
        return redirect(url_for("auth_page"))

    logs = get_all_telemetry_logs()
    latest = logs[0] if logs else None

    return render_template(
        "analysis.html",
        user=user,
        get_api_url=GET_API_URL,
        logs=logs,
        latest=latest,
    )


# ==========================================
# STREAM & API CONTROL ENDPOINTS (PROTECTED)
# ==========================================
@app.route("/api/stream/start", methods=["POST"])
def api_start_stream():
    if not get_current_user():
        return jsonify({"ok": False, "message": "Unauthorized"}), 401
    ok, msg = cam_manager.start()
    return jsonify({"ok": ok, "message": msg, "is_streaming": cam_manager.is_streaming})


@app.route("/api/stream/stop", methods=["POST"])
def api_stop_stream():
    if not get_current_user():
        return jsonify({"ok": False, "message": "Unauthorized"}), 401
    cam_manager.stop()
    return jsonify({"ok": True, "message": "ESP32-CAM disconnected.", "is_streaming": False})


@app.route("/api/stream/status", methods=["GET"])
def api_stream_status():
    if not get_current_user():
        return jsonify({"ok": False}), 401
    return jsonify({
        "is_streaming": cam_manager.is_streaming,
        "status_text": cam_manager.status_text,
        "category": cam_manager.detected_category,
        "label": cam_manager.detected_label,
        "confidence": cam_manager.detected_conf,
        "remote_state": cam_manager.current_remote_state or "none",
        "last_api_response": cam_manager.last_api_response,
    })


@app.route("/video_feed", methods=["GET"])
def video_feed():
    if not get_current_user():
        return redirect(url_for("auth_page"))
    return Response(
        generate_mjpeg(),
        mimetype="multipart/x-mixed-replace; boundary=frame",
    )


@app.route("/api/fetch_remote", methods=["GET"])
def api_fetch_remote():
    if not get_current_user():
        return jsonify({"ok": False, "message": "Unauthorized"}), 401

    try:
        # Cache-bust query param ensures fresh response every 2 seconds
        resp = requests.get(GET_API_URL, params={"_t": int(time.time() * 1000)}, timeout=5)
        payload = resp.json()

        data_obj = payload.get("data", payload) if isinstance(payload, dict) else {}
        if isinstance(data_obj, list) and len(data_obj) > 0:
            data_obj = data_obj[0]

        parsed_record = {
            "id": str(data_obj.get("id", "-")),
            "temp": str(data_obj.get("temp", "-")),
            "hum": str(data_obj.get("hum", "-")),
            "light": str(data_obj.get("light", "-")),
            "ultrasonic1": str(data_obj.get("ultrasonic1", "-")),
            "ultrasonic2": str(data_obj.get("ultrasonic2", "-")),
            "motion": str(data_obj.get("motion", "-")),
            "moisture": str(data_obj.get("moisture", "-")),
            "pump_status": str(data_obj.get("pump_status", "-")),
            "object_status": str(data_obj.get("object_status", "-")),
            "created_at": str(data_obj.get("created_at", datetime.now().strftime("%Y-%m-%d %H:%M:%S"))),
        }

        conn = sqlite3.connect(DB_PATH)
        cur = conn.cursor()

        # Compare against the most recently stored row to detect any new record or changed value
        cur.execute("""
            SELECT record_id, temp, hum, light, ultrasonic1, ultrasonic2,
                   motion, moisture, pump_status, object_status, created_at
            FROM telemetry_logs
            ORDER BY id DESC
            LIMIT 1
        """)
        last_row = cur.fetchone()

        current_tuple = (
            parsed_record["id"],
            parsed_record["temp"],
            parsed_record["hum"],
            parsed_record["light"],
            parsed_record["ultrasonic1"],
            parsed_record["ultrasonic2"],
            parsed_record["motion"],
            parsed_record["moisture"],
            parsed_record["pump_status"],
            parsed_record["object_status"],
            parsed_record["created_at"],
        )

        is_new = last_row != current_tuple
        if is_new:
            cur.execute(
                """
                INSERT INTO telemetry_logs (
                    record_id, temp, hum, light, ultrasonic1, ultrasonic2,
                    motion, moisture, pump_status, object_status, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                current_tuple,
            )
            conn.commit()

        conn.close()

        all_logs = get_all_telemetry_logs()
        return jsonify({
            "ok": True,
            "is_new": is_new,
            "latest": parsed_record,
            "logs": all_logs,
        })
    except Exception as e:
        return jsonify({"ok": False, "error": str(e)}), 500


@app.route("/api/delete_logs", methods=["POST"])
def api_delete_logs():
    if not get_current_user():
        return jsonify({"ok": False, "message": "Unauthorized"}), 401

    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    cur.execute("DELETE FROM telemetry_logs")
    conn.commit()
    conn.close()
    return jsonify({"ok": True, "message": "All fetched records deleted."})


if __name__ == "__main__":
    print("\n====================================================")
    print("  Open in browser: http://127.0.0.1:8000")
    print("====================================================\n")
    app.run(host="127.0.0.1", port=8000, debug=False, threaded=True, use_reloader=False)