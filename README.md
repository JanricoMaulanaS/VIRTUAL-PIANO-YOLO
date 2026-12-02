# Hand Gesture Virtual Piano — Gesture Synth (YOLO + MediaPipe Real-Time)

Aplikasi Computer Vision real-time berbasis Python yang mendeteksi kedua tangan melalui webcam menggunakan arsitektur **Hybrid YOLO + MediaPipe Hands**, mengenali gesture jari tangan kiri & kanan, lalu memainkannya sebagai **Virtual Piano & Polyphonic Synthesizer** interaktif di browser secara real-time.

- **Nama:** Janrico Maulana Sofyan
- **Kelas:** 3E
- **Program Studi:** Teknik Informatika
- **Mata Kuliah:** Pengolahan Citra Digital / Computer Vision

## Fitur Utama
- **Deteksi Hybrid Real-Time (YOLO + MediaPipe Hands):**
  - **Stage 1 (YOLO):** Deteksi objek real-time dengan dukungan Dual-Backend (**Ultralytics YOLOv8** dan **OpenCV DNN YOLOv4-tiny** sebagai fallback bebas PyTorch untuk Windows Smart App Control).
  - **Stage 2 (MediaPipe Hands):** Ekstraksi 21 titik landmark jari untuk kedua tangan secara presisi.
- **Kontrol Dua Tangan (Gesture Synth):**
  - **Tangan Kiri:** Memilih derajat tangga nada `I–VII` (`1–5 jari`, `Telunjuk + Kelingking` = VI, `Telunjuk + Kelingking + Ibu Jari` = VII), kemiringan **Major (`↗️`) vs Minor (`↖️`)**, dan **Pitch Shift** (`+1/-1` semitone).
  - **Tangan Kanan:** Memilih variasi voicing chord (`Root`, `1st Inversion`, `Maj 7 / Min 7`, `Dom 7 / Dim 7`), **Low/High Octave** (ibu jari), **Volume 8-Bar** (ketinggian tangan), dan **Lowpass Filter Sweep** (kemiringan tangan).
- **Web Audio Synth & Visualizer:** 5 preset suara (`Warm Synth`, `Bright Synth`, `Retro Synth`, `Dreamy ✨` dengan reverb, dan `Grand Piano 🎹`), 12 tangga nada, serta **Symmetrical Dual Sine-Wave Visualizer**.
- **Guided Songs & Interactive Tutorial:** Mode latihan lagu (*Twinkle, Twinkle, Little Star* & *Amazing Grace*) dengan mode `My Pace` dan `Auto-play` + pengaturan `BPM`.

## Struktur Project
```text
Virtual_Piano_YOLO/
├── main.py                  # Server lokal Python (OpenCV + YOLO + MediaPipe + SSE/MJPEG)
├── hand_detection.py        # Pipeline deteksi Hybrid YOLO (Ultralytics / OpenCV DNN) + MediaPipe Hands
├── gesture_recognition.py   # Analisis 21 landmark, kemiringan Major/Minor, voicing, & debouncing 100ms
├── piano_sound.py           # Engine audio Pygame low-latency (polifoni)
├── generate_sounds.py       # Generator otomatis file audio piano (.wav)
├── config.py                # Pusat konfigurasi webcam, YOLO, MediaPipe, dan warna
├── run_piano.bat            # Launcher sekali klik untuk Windows
├── requirements.txt         # Daftar library Python
├── models/                  # Bobot model YOLOv4-tiny (.cfg & .weights)
├── sounds/                  # File suara piano (.wav)
└── web/                     # Antarmuka Gesture Synth (index.html, style.css, app.js)
```

## Cara Menjalankan
1. Buat dan aktifkan virtual environment Python 3.10:
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```
2. Instal library yang dibutuhkan:
   ```powershell
   python -m pip install -r requirements.txt
   ```
3. Jalankan aplikasi:
   ```powershell
   python main.py
   ```
4. Browser akan otomatis terbuka ke `http://127.0.0.1:5000`. Klik **`🤘 play now`** untuk mulai bermain!
