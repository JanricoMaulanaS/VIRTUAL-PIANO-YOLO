"""
config.py
Pusat konfigurasi untuk aplikasi Hand Gesture Virtual Piano (YOLO + MediaPipe).
"""

import os

# =============================================================================
# 1. PATH & DIREKTORI
# =============================================================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
SOUNDS_DIR = os.path.join(BASE_DIR, "sounds")

# =============================================================================
# 2. KONFIGURASI WEBCAM & TAMPILAN
# =============================================================================
CAMERA_INDEX = 0          # 0 = webcam bawaan laptop, 1 = webcam eksternal
FRAME_WIDTH = 1280        # Resolusi lebar kamera
FRAME_HEIGHT = 720        # Resolusi tinggi kamera
WINDOW_NAME = "Virtual Piano - YOLO + Hand Gesture (Real-Time)"
MIRROR_FRAME = True       # Flip horizontal agar seperti cermin (lebih natural)

# =============================================================================
# 3. KONFIGURASI YOLO (Stage 1: Real-Time Object / Hand Detection)
# =============================================================================
# Mendukung dua backend YOLO otomatis:
#   1) Ultralytics YOLOv8 (.pt) jika PyTorch diizinkan oleh Windows.
#   2) OpenCV DNN YOLOv4-tiny (.weights + .cfg) sebagai fallback bebas PyTorch
#      apabila Windows Smart App Control memblokir torch_python.dll (WinError 4551).
# Jika Anda memiliki model YOLO khusus deteksi tangan (misal: "hand_yolov8n.pt"),
# cukup ganti nilai YOLO_MODEL_PATH di bawah dan set YOLO_CUSTOM_HAND_MODEL = True.
YOLO_ENABLED = True
YOLO_MODEL_PATH = "yolov8n.pt"
YOLO_DNN_WEIGHTS = os.path.join(BASE_DIR, "models", "yolov4-tiny.weights")
YOLO_DNN_CFG = os.path.join(BASE_DIR, "models", "yolov4-tiny.cfg")
YOLO_CUSTOM_HAND_MODEL = False  # False = pakai kelas 'person' (COCO class 0)
YOLO_CONFIDENCE = 0.40
YOLO_IMAGE_SIZE = 320           # Ukuran input kecil agar FPS tetap tinggi di laptop
YOLO_FRAME_SKIP = 3             # Jalankan YOLO setiap N frame (menghemat CPU)

# =============================================================================
# 4. KONFIGURASI MEDIAPIPE HANDS (Stage 2: 21 Landmark Jari Tangan)
# =============================================================================
MAX_NUM_HANDS = 2
MIN_DETECTION_CONFIDENCE = 0.65
MIN_TRACKING_CONFIDENCE = 0.60

# =============================================================================
# 5. KONFIGURASI AUDIO & ANTI-REPEAT (COOLDOWN + DEBOUNCE)
# =============================================================================
AUDIO_SAMPLE_RATE = 44100
AUDIO_BUFFER_SIZE = 512         # Buffer kecil = latency rendah (tidak delay)
AUDIO_NUM_CHANNELS = 24         # Mendukung polifoni (2 tangan + chord bersamaan)
AUDIO_VOLUME = 0.85

# Cooldown (detik) sebelum jari yang sama boleh memicu suara lagi setelah turun
FINGER_COOLDOWN_SEC = 0.18
# Jumlah frame berturut-turut untuk memastikan jari benar-benar terangkat (stabilizer)
DEBOUNCE_FRAMES = 2
# Lama indikator visual tuts piano menyala (detik)
KEY_HIGHLIGHT_DURATION = 0.35

# =============================================================================
# 6. PEMETAAN JARI KE NADA PIANO (DUA TANGAN)
# =============================================================================
# Urutan jari: ["index", "middle", "ring", "pinky", "thumb"]
# Sesuai spesifikasi:
#   Telunjuk   = Do (C)
#   Jari Tengah = Re (D)
#   Jari Manis  = Mi (E)
#   Kelingking  = Fa (F)
#   Ibu Jari    = Sol (G)

FINGER_NAMES_ID = {
    "index": "Telunjuk",
    "middle": "Jari Tengah",
    "ring": "Jari Manis",
    "pinky": "Kelingking",
    "thumb": "Ibu Jari",
}

# Tangan Kiri = Nada Rendah (Bass - Oktaf 3)
LEFT_HAND_NOTES = {
    "index":  {"note": "C3", "solfege": "Do (Bass)",  "file": "C3.wav", "freq": 130.81},
    "middle": {"note": "D3", "solfege": "Re (Bass)",  "file": "D3.wav", "freq": 146.83},
    "ring":   {"note": "E3", "solfege": "Mi (Bass)",  "file": "E3.wav", "freq": 164.81},
    "pinky":  {"note": "F3", "solfege": "Fa (Bass)",  "file": "F3.wav", "freq": 174.61},
    "thumb":  {"note": "G3", "solfege": "Sol (Bass)", "file": "G3.wav", "freq": 196.00},
}

# Tangan Kanan = Nada Tinggi (Melodi - Oktaf 4)
RIGHT_HAND_NOTES = {
    "index":  {"note": "C4", "solfege": "Do (Melodi)",  "file": "C.wav", "freq": 261.63},
    "middle": {"note": "D4", "solfege": "Re (Melodi)",  "file": "D.wav", "freq": 293.66},
    "ring":   {"note": "E4", "solfege": "Mi (Melodi)",  "file": "E.wav", "freq": 329.63},
    "pinky":  {"note": "F4", "solfege": "Fa (Melodi)",  "file": "F.wav", "freq": 349.23},
    "thumb":  {"note": "G4", "solfege": "Sol (Melodi)", "file": "G.wav", "freq": 392.00},
}

# Urutan tuts untuk tampilan Virtual Piano di layar (kiri ke kanan)
PIANO_KEYS_LAYOUT = [
    ("Left",  "index",  "C3", "Do"),
    ("Left",  "middle", "D3", "Re"),
    ("Left",  "ring",   "E3", "Mi"),
    ("Left",  "pinky",  "F3", "Fa"),
    ("Left",  "thumb",  "G3", "Sol"),
    ("Right", "index",  "C4", "Do"),
    ("Right", "middle", "D4", "Re"),
    ("Right", "ring",   "E4", "Mi"),
    ("Right", "pinky",  "F4", "Fa"),
    ("Right", "thumb",  "G4", "Sol"),
]

# Kombinasi gesture (Chord) yang dikenali namanya di layar
CHORD_PATTERNS = {
    frozenset(["index", "ring", "thumb"]):  "C Major (Do-Mi-Sol)",
    frozenset(["middle", "pinky"]):         "D Minor Interval (Re-Fa)",
    frozenset(["index", "middle"]):         "Do-Re Harmony",
    frozenset(["index", "thumb"]):          "Power Chord (Do-Sol)",
    frozenset(["index", "middle", "ring", "pinky", "thumb"]): "Full Scale (5 Jari)",
}

# =============================================================================
# 7. PALET WARNA UI (BGR untuk OpenCV)
# =============================================================================
COLOR_LEFT_HAND = (255, 210, 0)     # Cyan terang (Tangan Kiri / Bass)
COLOR_RIGHT_HAND = (180, 90, 255)   # Magenta / Ungu terang (Tangan Kanan / Melodi)
COLOR_YOLO_BOX = (80, 220, 120)     # Hijau neon untuk Bounding Box YOLO
COLOR_TEXT_WHITE = (245, 245, 245)
COLOR_TEXT_MUTED = (180, 185, 195)
COLOR_PANEL_BG = (22, 24, 32)
COLOR_ACTIVE_KEY_LEFT = (255, 200, 30)
COLOR_ACTIVE_KEY_RIGHT = (170, 80, 255)
