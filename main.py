"""
main.py
Server real-time Gesture Synth (YOLO + MediaPipe Hands + OpenCV)
dengan antarmuka identik seperti gesture-synth-weld.vercel.app.

Cara menjalankan:
  ..\\.venv\\Scripts\\python.exe main.py
Aplikasi akan otomatis membuka http://127.0.0.1:5000 di browser Anda.
"""

from dataclasses import asdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
import platform
import sys
import threading
import time
import webbrowser
import cv2
import numpy as np

from config import (
    BASE_DIR,
    CAMERA_INDEX,
    FRAME_HEIGHT,
    FRAME_WIDTH,
    MIRROR_FRAME,
)
from gesture_recognition import GestureRecognizer, SynthGestureTelemetry
from hand_detection import HandDetector


WEB_DIR = os.path.join(BASE_DIR, "web")
SERVER_HOST = "127.0.0.1"
SERVER_PORT = 5000


class VisionState:
    """Menyimpan frame JPEG terbaru & telemetri gesture secara thread-safe."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.jpeg_bytes: bytes = b""
        self.telemetry_json: str = json.dumps(asdict(SynthGestureTelemetry()))
        self.running: bool = True
        self.detector: HandDetector | None = None

    def set_frame_and_telemetry(self, jpeg: bytes, telemetry_dict: dict) -> None:
        payload = json.dumps(telemetry_dict)
        with self.lock:
            self.jpeg_bytes = jpeg
            self.telemetry_json = payload

    def get_jpeg(self) -> bytes:
        with self.lock:
            return self.jpeg_bytes

    def get_telemetry_json(self) -> str:
        with self.lock:
            return self.telemetry_json


VISION = VisionState()


def open_webcam(camera_index: int = CAMERA_INDEX) -> cv2.VideoCapture:
    """Membuka webcam dengan penanganan error ramah pengguna."""
    if platform.system() == "Windows":
        cap = cv2.VideoCapture(camera_index, cv2.CAP_DSHOW)
        if not cap.isOpened():
            cap = cv2.VideoCapture(camera_index)
    else:
        cap = cv2.VideoCapture(camera_index)

    if not cap.isOpened():
        print("\n[ERROR] Webcam tidak terdeteksi atau sedang dipakai aplikasi lain!")
        print("Solusi:")
        print("  1. Pastikan webcam laptop aktif & diizinkan di Windows Privacy Settings.")
        print("  2. Tutup Zoom/OBS/tab browser lain yang memakai kamera.")
        print("  3. Jika memakai webcam eksternal, ubah CAMERA_INDEX = 1 di config.py.")
        sys.exit(1)

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    return cap


def vision_worker(cap: cv2.VideoCapture, detector: HandDetector, recognizer: GestureRecognizer) -> None:
    """Loop kamera + YOLO + MediaPipe di thread terpisah agar streaming selalu mulus."""
    prev_t = time.monotonic()
    fps_smooth = 0.0

    while VISION.running:
        ret, frame = cap.read()
        if not ret or frame is None:
            time.sleep(0.02)
            continue

        if MIRROR_FRAME:
            frame = cv2.flip(frame, 1)

        # 1. Jalankan YOLO + MediaPipe Hands
        yolo_boxes, detected_hands = detector.detect(frame)

        # 2. Analisis gesture untuk Gesture Synth
        tel = recognizer.analyze_hands(detected_hands)

        # 3. Gambar bounding box YOLO langsung di frame jika YOLO aktif
        if detector.use_yolo and yolo_boxes:
            detector.draw_yolo_detections(frame, yolo_boxes)

        # 4. Hitung FPS
        now_t = time.monotonic()
        dt = max(1e-6, now_t - prev_t)
        prev_t = now_t
        inst_fps = 1.0 / dt
        fps_smooth = inst_fps if fps_smooth == 0.0 else (0.85 * fps_smooth + 0.15 * inst_fps)

        # 5. Encode JPEG cepat untuk MJPEG stream
        ok, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 78])
        if ok:
            tel_dict = asdict(tel)
            tel_dict["fps"] = round(fps_smooth, 1)
            tel_dict["yolo_enabled"] = detector.use_yolo
            VISION.set_frame_and_telemetry(buf.tobytes(), tel_dict)


class SynthRequestHandler(BaseHTTPRequestHandler):
    """Menyajikan file Web UI, MJPEG video stream, SSE telemetry, dan API YOLO."""

    def log_message(self, format: str, *args) -> None:
        # Matikan log HTTP per-request agar terminal tetap bersih
        return

    def _serve_static(self, filename: str, content_type: str) -> None:
        filepath = os.path.join(WEB_DIR, filename)
        if not os.path.exists(filepath):
            self.send_error(404, "File not found")
            return
        with open(filepath, "rb") as f:
            data = f.read()
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self) -> None:
        path = self.path.split("?", 1)[0]

        if path in ("/", "/index.html"):
            self._serve_static("index.html", "text/html; charset=utf-8")
            return
        if path == "/style.css":
            self._serve_static("style.css", "text/css; charset=utf-8")
            return
        if path == "/app.js":
            self._serve_static("app.js", "application/javascript; charset=utf-8")
            return

        if path == "/video_feed":
            self.send_response(200)
            self.send_header("Cache-Control", "no-cache, private")
            self.send_header("Pragma", "no-cache")
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
            self.end_headers()
            try:
                while VISION.running:
                    jpg = VISION.get_jpeg()
                    if not jpg:
                        time.sleep(0.03)
                        continue
                    self.wfile.write(b"--frame\r\n")
                    self.wfile.write(b"Content-Type: image/jpeg\r\n")
                    self.wfile.write(f"Content-Length: {len(jpg)}\r\n\r\n".encode("ascii"))
                    self.wfile.write(jpg)
                    self.wfile.write(b"\r\n")
                    time.sleep(0.03)
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                return
            return

        if path == "/events":
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "keep-alive")
            self.end_headers()
            try:
                while VISION.running:
                    payload = VISION.get_telemetry_json()
                    self.wfile.write(f"data: {payload}\n\n".encode("utf-8"))
                    self.wfile.flush()
                    time.sleep(0.033)
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                return
            return

        self.send_error(404, "Not Found")

    def do_POST(self) -> None:
        path = self.path.split("?", 1)[0]
        if path == "/api/yolo-toggle":
            enabled = False
            if VISION.detector is not None:
                enabled = VISION.detector.toggle_yolo()
            body = json.dumps({"yolo_enabled": enabled}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return

        self.send_error(404, "Not Found")


def main() -> None:
    print("=" * 64)
    print("  GESTURE SYNTH (YOLO + MediaPipe + Real-Time Web Synth)")
    print("=" * 64)

    detector = HandDetector()
    recognizer = GestureRecognizer()
    cap = open_webcam(CAMERA_INDEX)
    VISION.detector = detector

    worker = threading.Thread(
        target=vision_worker,
        args=(cap, detector, recognizer),
        daemon=True,
    )
    worker.start()

    server = ThreadingHTTPServer((SERVER_HOST, SERVER_PORT), SynthRequestHandler)
    url = f"http://{SERVER_HOST}:{SERVER_PORT}"
    print(f"[INFO] Server aktif di {url}")
    print("[INFO] Membuka Gesture Synth di browser... (Tekan Ctrl+C di terminal untuk berhenti)")

    # Buka browser otomatis setelah 0.8 detik
    threading.Timer(0.8, lambda: webbrowser.open(url)).start()

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[INFO] Menghentikan Gesture Synth...")
    finally:
        VISION.running = False
        server.shutdown()
        server.server_close()
        cap.release()
        detector.close()
        print("[INFO] Semua resource berhasil dilepaskan. Sampai jumpa!")


if __name__ == "__main__":
    main()
