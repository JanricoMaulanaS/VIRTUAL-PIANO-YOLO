"""
hand_detection.py
Modul deteksi tangan real-time menggunakan arsitektur Hybrid:
  - Stage 1: YOLO (Ultralytics YOLOv8 atau OpenCV DNN YOLOv4-tiny bebas PyTorch)
             untuk deteksi objek/tangan & bounding box real-time.
  - Stage 2: MediaPipe Hands untuk ekstraksi 21 landmark jari tangan kiri & kanan.
"""

from dataclasses import dataclass
import os
from typing import List, Optional, Tuple
import cv2
import mediapipe as mp
import numpy as np

from config import (
    COLOR_LEFT_HAND,
    COLOR_RIGHT_HAND,
    COLOR_TEXT_WHITE,
    COLOR_YOLO_BOX,
    MAX_NUM_HANDS,
    MIN_DETECTION_CONFIDENCE,
    MIN_TRACKING_CONFIDENCE,
    MIRROR_FRAME,
    YOLO_CONFIDENCE,
    YOLO_CUSTOM_HAND_MODEL,
    YOLO_DNN_CFG,
    YOLO_DNN_WEIGHTS,
    YOLO_ENABLED,
    YOLO_FRAME_SKIP,
    YOLO_IMAGE_SIZE,
    YOLO_MODEL_PATH,
)

# Impor Ultralytics YOLO dengan fallback aman (termasuk OSError WinError 4551
# jika Windows Smart App Control memblokir torch_python.dll).
try:
    from ultralytics import YOLO
    ULTRALYTICS_AVAILABLE = True
    ULTRALYTICS_IMPORT_ERROR = ""
except Exception as _exc:
    YOLO = None
    ULTRALYTICS_AVAILABLE = False
    ULTRALYTICS_IMPORT_ERROR = str(_exc)


@dataclass
class YoloDetection:
    """Menyimpan satu hasil bounding box dari model YOLO."""
    bbox: Tuple[int, int, int, int]  # (x1, y1, x2, y2)
    label: str
    confidence: float


@dataclass
class DetectedHand:
    """Menyimpan data lengkap satu tangan yang terdeteksi oleh MediaPipe."""
    label: str                                        # "Left" atau "Right"
    confidence: float
    bbox: Tuple[int, int, int, int]                   # (x1, y1, x2, y2)
    landmarks_px: List[Tuple[int, int]]               # 21 titik (x, y) dalam piksel
    landmarks_norm: List[Tuple[float, float, float]]  # 21 titik (x, y, z) ternormalisasi


# Koneksi tulang jari untuk menggambar skeleton tangan secara kustom & tajam
HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),          # Ibu jari
    (0, 5), (5, 6), (6, 7), (7, 8),          # Telunjuk
    (5, 9), (9, 10), (10, 11), (11, 12),     # Jari tengah
    (9, 13), (13, 14), (14, 15), (15, 16),   # Jari manis
    (13, 17), (17, 18), (18, 19), (19, 20),  # Kelingking
    (0, 17),                                 # Telapak bawah
]
FINGERTIP_IDS = {4, 8, 12, 16, 20}


class HandDetector:
    """
    Menggabungkan YOLO (real-time object/hand detector) dan MediaPipe Hands
    (21-point finger landmark tracker) dalam satu pipeline yang ringan.
    """

    def __init__(self, use_yolo: bool = YOLO_ENABLED) -> None:
        self.use_yolo = use_yolo
        self.yolo_backend: str = "none"  # "ultralytics", "opencv_dnn", atau "none"
        self.yolo_model: Optional[object] = None
        self.dnn_model: Optional[cv2.dnn_DetectionModel] = None
        self._frame_counter: int = 0
        self._cached_yolo_boxes: List[YoloDetection] = []

        # 1. Inisialisasi YOLO (Prioritas: Ultralytics -> OpenCV DNN YOLOv4-tiny)
        if self.use_yolo:
            self._init_yolo()

        # 2. Inisialisasi MediaPipe Hands
        self._mp_hands = mp.solutions.hands
        self.hands_engine = self._mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=MAX_NUM_HANDS,
            model_complexity=1,
            min_detection_confidence=MIN_DETECTION_CONFIDENCE,
            min_tracking_confidence=MIN_TRACKING_CONFIDENCE,
        )
        print("[HandDetector] MediaPipe Hands (2 tangan, 21 landmark) siap digunakan.")

    def _init_yolo(self) -> None:
        """Memuat YOLO via Ultralytics atau fallback ke OpenCV DNN (bebas PyTorch)."""
        if ULTRALYTICS_AVAILABLE and YOLO is not None:
            try:
                print(f"[HandDetector] Memuat model YOLO (Ultralytics): {YOLO_MODEL_PATH} ...")
                self.yolo_model = YOLO(YOLO_MODEL_PATH)
                self.yolo_backend = "ultralytics"
                print("[HandDetector] YOLO (Ultralytics) siap digunakan.")
                return
            except Exception as exc:
                print(f"[WARNING] Ultralytics gagal dimuat ({exc}). Mencoba OpenCV DNN YOLO...")
        elif ULTRALYTICS_IMPORT_ERROR:
            print(
                "[INFO] PyTorch/Ultralytics tidak dapat dimuat (terblokir kebijakan Windows/belum terpasang). "
                "Menggunakan backend OpenCV DNN YOLO."
            )

        # Fallback: OpenCV DNN YOLOv4-tiny (ringan, cepat di CPU, tanpa PyTorch!)
        if os.path.exists(YOLO_DNN_WEIGHTS) and os.path.exists(YOLO_DNN_CFG):
            try:
                net = cv2.dnn.readNetFromDarknet(YOLO_DNN_CFG, YOLO_DNN_WEIGHTS)
                net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
                net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
                model = cv2.dnn_DetectionModel(net)
                model.setInputParams(
                    size=(YOLO_IMAGE_SIZE, YOLO_IMAGE_SIZE),
                    scale=1.0 / 255.0,
                    swapRB=True,
                )
                self.dnn_model = model
                self.yolo_backend = "opencv_dnn"
                print("[HandDetector] YOLO (OpenCV DNN YOLOv4-tiny) siap digunakan.")
                return
            except Exception as exc:
                print(f"[WARNING] Gagal memuat OpenCV DNN YOLO ({exc}).")

        print("[WARNING] Model YOLO tidak tersedia. Aplikasi tetap berjalan dengan MediaPipe Hands.")
        self.use_yolo = False
        self.yolo_backend = "none"

    def toggle_yolo(self) -> bool:
        """Mengaktifkan/menonaktifkan deteksi YOLO saat runtime (tombol 'Y')."""
        if self.yolo_backend == "none":
            return False
        self.use_yolo = not self.use_yolo
        if not self.use_yolo:
            self._cached_yolo_boxes = []
        return self.use_yolo

    def detect(self, frame_bgr: np.ndarray) -> Tuple[List[YoloDetection], List[DetectedHand]]:
        """
        Menjalankan deteksi YOLO + MediaPipe pada satu frame BGR dari webcam.
        Mengembalikan:
            - yolo_boxes: Daftar bounding box dari YOLO
            - detected_hands: Daftar tangan (Left/Right) lengkap dengan 21 landmark
        """
        self._frame_counter += 1
        h, w, _ = frame_bgr.shape

        # --- STAGE 1: YOLO (dengan frame skipping agar FPS stabil di laptop) ---
        if self.use_yolo and self.yolo_backend != "none":
            if self._frame_counter % max(1, YOLO_FRAME_SKIP) == 1 or YOLO_FRAME_SKIP <= 1:
                self._cached_yolo_boxes = self._run_yolo(frame_bgr)
        yolo_boxes = self._cached_yolo_boxes if self.use_yolo else []

        # --- STAGE 2: MediaPipe Hands (21 landmark presisi tinggi setiap frame) ---
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        frame_rgb.flags.writeable = False
        results = self.hands_engine.process(frame_rgb)
        frame_rgb.flags.writeable = True

        detected_hands: List[DetectedHand] = []
        if results.multi_hand_landmarks and results.multi_handedness:
            for hand_lms, handedness in zip(
                results.multi_hand_landmarks, results.multi_handedness
            ):
                raw_label = handedness.classification[0].label  # "Left" atau "Right"
                score = float(handedness.classification[0].score)

                if MIRROR_FRAME:
                    label = raw_label
                else:
                    label = "Right" if raw_label == "Left" else "Left"

                landmarks_px: List[Tuple[int, int]] = []
                landmarks_norm: List[Tuple[float, float, float]] = []
                xs, ys = [], []

                for lm in hand_lms.landmark:
                    px = int(lm.x * w)
                    py = int(lm.y * h)
                    landmarks_px.append((px, py))
                    landmarks_norm.append((lm.x, lm.y, lm.z))
                    xs.append(px)
                    ys.append(py)

                pad = 20
                bbox = (
                    max(0, min(xs) - pad),
                    max(0, min(ys) - pad),
                    min(w - 1, max(xs) + pad),
                    min(h - 1, max(ys) + pad),
                )

                detected_hands.append(
                    DetectedHand(
                        label=label,
                        confidence=score,
                        bbox=bbox,
                        landmarks_px=landmarks_px,
                        landmarks_norm=landmarks_norm,
                    )
                )

        # Pastikan urutan konsisten: Left dulu baru Right
        detected_hands.sort(key=lambda hand: 0 if hand.label == "Left" else 1)
        return yolo_boxes, detected_hands

    def _run_yolo(self, frame_bgr: np.ndarray) -> List[YoloDetection]:
        """Menjalankan inferensi YOLO melalui backend yang aktif."""
        detections: List[YoloDetection] = []

        if self.yolo_backend == "ultralytics" and self.yolo_model is not None:
            classes_filter = None if YOLO_CUSTOM_HAND_MODEL else [0]
            results = self.yolo_model.predict(
                source=frame_bgr,
                imgsz=YOLO_IMAGE_SIZE,
                conf=YOLO_CONFIDENCE,
                classes=classes_filter,
                verbose=False,
            )
            if not results:
                return detections
            res = results[0]
            names = res.names if hasattr(res, "names") else {}
            if res.boxes is None:
                return detections
            for box in res.boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                conf = float(box.conf[0].item())
                cls_id = int(box.cls[0].item())
                cls_name = names.get(cls_id, "hand" if YOLO_CUSTOM_HAND_MODEL else "person")
                detections.append(
                    YoloDetection(
                        bbox=(x1, y1, x2, y2),
                        label=f"YOLO:{cls_name}",
                        confidence=conf,
                    )
                )
            return detections

        if self.yolo_backend == "opencv_dnn" and self.dnn_model is not None:
            class_ids, scores, boxes = self.dnn_model.detect(
                frame_bgr, confThreshold=YOLO_CONFIDENCE, nmsThreshold=0.45
            )
            if len(class_ids) == 0:
                return detections
            for cls_id, score, box in zip(
                np.array(class_ids).flatten(),
                np.array(scores).flatten(),
                boxes,
            ):
                if not YOLO_CUSTOM_HAND_MODEL and int(cls_id) != 0:
                    continue
                x, y, bw, bh = map(int, box)
                label_name = "hand" if YOLO_CUSTOM_HAND_MODEL else "person"
                detections.append(
                    YoloDetection(
                        bbox=(x, y, x + bw, y + bh),
                        label=f"YOLO:{label_name}",
                        confidence=float(score),
                    )
                )
            return detections

        return detections

    @staticmethod
    def draw_yolo_detections(frame: np.ndarray, yolo_boxes: List[YoloDetection]) -> None:
        """Menggambar bounding box YOLO secara halus di latar belakang."""
        for det in yolo_boxes:
            x1, y1, x2, y2 = det.bbox
            cv2.rectangle(frame, (x1, y1), (x2, y2), COLOR_YOLO_BOX, 1, cv2.LINE_AA)
            tag = f"{det.label} {det.confidence:.0%}"
            (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            cv2.rectangle(frame, (x1, max(0, y1 - th - 10)), (x1 + tw + 10, y1), COLOR_YOLO_BOX, -1)
            cv2.putText(
                frame,
                tag,
                (x1 + 5, max(14, y1 - 5)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (15, 20, 15),
                1,
                cv2.LINE_AA,
            )

    @staticmethod
    def draw_hands(
        frame: np.ndarray,
        hands: List[DetectedHand],
        active_fingers_by_hand: Optional[dict] = None,
    ) -> None:
        """Menggambar bounding box tangan (corner style) + 21 landmark + sorotan ujung jari aktif."""
        tip_map = {
            "thumb": 4,
            "index": 8,
            "middle": 12,
            "ring": 16,
            "pinky": 20,
        }

        for hand in hands:
            color = COLOR_LEFT_HAND if hand.label == "Left" else COLOR_RIGHT_HAND
            role = "BASS" if hand.label == "Left" else "MELODI"
            x1, y1, x2, y2 = hand.bbox

            # Gambar sudut bounding box (modern HUD corner brackets)
            corner_len = 22
            thickness = 2
            cv2.line(frame, (x1, y1), (x1 + corner_len, y1), color, thickness, cv2.LINE_AA)
            cv2.line(frame, (x1, y1), (x1, y1 + corner_len), color, thickness, cv2.LINE_AA)
            cv2.line(frame, (x2, y1), (x2 - corner_len, y1), color, thickness, cv2.LINE_AA)
            cv2.line(frame, (x2, y1), (x2, y1 + corner_len), color, thickness, cv2.LINE_AA)
            cv2.line(frame, (x1, y2), (x1 + corner_len, y2), color, thickness, cv2.LINE_AA)
            cv2.line(frame, (x1, y2), (x1, y2 - corner_len), color, thickness, cv2.LINE_AA)
            cv2.line(frame, (x2, y2), (x2 - corner_len, y2), color, thickness, cv2.LINE_AA)
            cv2.line(frame, (x2, y2), (x2, y2 - corner_len), color, thickness, cv2.LINE_AA)

            # Label tangan
            label_text = f"{hand.label.upper()} HAND [{role}] {hand.confidence:.0%}"
            (tw, th), _ = cv2.getTextSize(label_text, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
            ly = max(th + 10, y1 - 8)
            cv2.rectangle(frame, (x1, ly - th - 8), (x1 + tw + 12, ly + 4), color, -1)
            cv2.putText(
                frame,
                label_text,
                (x1 + 6, ly - 2),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (15, 18, 25),
                2,
                cv2.LINE_AA,
            )

            # Gambar koneksi tulang jari
            pts = hand.landmarks_px
            for start_idx, end_idx in HAND_CONNECTIONS:
                cv2.line(frame, pts[start_idx], pts[end_idx], color, 2, cv2.LINE_AA)

            # Tentukan ujung jari mana yang sedang aktif terangkat
            raised_tip_ids = set()
            if active_fingers_by_hand and hand.label in active_fingers_by_hand:
                for fname in active_fingers_by_hand[hand.label]:
                    if fname in tip_map:
                        raised_tip_ids.add(tip_map[fname])

            # Gambar 21 titik landmark
            for idx, (px, py) in enumerate(pts):
                if idx in raised_tip_ids:
                    cv2.circle(frame, (px, py), 12, color, 2, cv2.LINE_AA)
                    cv2.circle(frame, (px, py), 6, COLOR_TEXT_WHITE, -1, cv2.LINE_AA)
                elif idx in FINGERTIP_IDS:
                    cv2.circle(frame, (px, py), 6, color, -1, cv2.LINE_AA)
                    cv2.circle(frame, (px, py), 6, COLOR_TEXT_WHITE, 1, cv2.LINE_AA)
                else:
                    cv2.circle(frame, (px, py), 3, COLOR_TEXT_WHITE, -1, cv2.LINE_AA)

    def close(self) -> None:
        """Melepaskan resource MediaPipe."""
        self.hands_engine.close()
