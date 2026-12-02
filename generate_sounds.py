"""
generate_sounds.py
Generator file audio .wav piano sintetis berkualitas tinggi (additive synthesis)
untuk folder sounds/. Menggunakan NumPy + modul wave bawaan Python.
"""

import os
import wave
import numpy as np

from config import (
    AUDIO_SAMPLE_RATE,
    LEFT_HAND_NOTES,
    RIGHT_HAND_NOTES,
    SOUNDS_DIR,
)


def synthesize_piano_note(
    freq: float,
    duration: float = 1.6,
    sample_rate: int = AUDIO_SAMPLE_RATE,
    is_bass: bool = False,
) -> np.ndarray:
    """
    Menghasilkan gelombang suara mirip piano akustik menggunakan additive synthesis:
    - Frekuensi fundamental + harmonik (2x, 3x, 4x, 5x, 6x)
    - Sedikit detuning untuk karakter senar piano (chorus alami)
    - Attack cepat (ketukan hammer) + decay eksponensial lembut
    """
    t = np.linspace(0.0, duration, int(sample_rate * duration), endpoint=False)

    # Harmonik piano (amplitudo & kecepatan peluruhan berbeda tiap harmonik)
    if is_bass:
        harmonics = [
            (1.0, 1.00, 1.8),
            (2.0, 0.55, 2.4),
            (3.0, 0.30, 3.2),
            (4.0, 0.18, 4.5),
            (5.0, 0.10, 6.0),
            (6.0, 0.05, 7.5),
        ]
    else:
        harmonics = [
            (1.0, 1.00, 2.4),
            (2.0, 0.45, 3.4),
            (3.0, 0.22, 4.8),
            (4.0, 0.12, 6.5),
            (5.0, 0.06, 8.5),
        ]

    signal = np.zeros_like(t, dtype=np.float64)
    for mult, amp, decay in harmonics:
        # Sedikit detune 0.15% agar suara lebih hangat seperti senar ganda piano
        wave_main = np.sin(2.0 * np.pi * (freq * mult) * t)
        wave_detune = 0.25 * np.sin(2.0 * np.pi * (freq * mult * 1.0012) * t)
        env = np.exp(-decay * t)
        signal += amp * (wave_main + wave_detune) * env

    # Tambahkan attack cepat (5 ms) agar tidak ada bunyi 'klik' di awal
    attack_samples = max(1, int(0.006 * sample_rate))
    attack_env = np.linspace(0.0, 1.0, attack_samples)
    signal[:attack_samples] *= attack_env

    # Tambahkan fade-out lembut di 60 ms terakhir agar tidak ada 'pop' di akhir
    release_samples = max(1, int(0.06 * sample_rate))
    release_env = np.linspace(1.0, 0.0, release_samples)
    signal[-release_samples:] *= release_env

    # Normalisasi ke 16-bit PCM stereo
    peak = np.max(np.abs(signal))
    if peak > 0:
        signal = signal / peak * 0.85

    pcm_mono = (signal * 32767.0).astype(np.int16)
    # Stereo (2 channel) agar kompatibel optimal dengan pygame.mixer
    pcm_stereo = np.column_stack((pcm_mono, pcm_mono))
    return pcm_stereo


def save_wav(filepath: str, pcm_stereo: np.ndarray, sample_rate: int = AUDIO_SAMPLE_RATE) -> None:
    """Menyimpan array PCM 16-bit stereo ke file .wav."""
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    with wave.open(filepath, "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)  # 16-bit = 2 bytes
        wf.setframerate(sample_rate)
        wf.writeframes(pcm_stereo.tobytes())


def generate_all_piano_sounds(force: bool = False) -> None:
    """
    Membuat semua file .wav yang dibutuhkan di folder sounds/:
    - Tangan Kiri (Bass): C3.wav, D3.wav, E3.wav, F3.wav, G3.wav
    - Tangan Kanan (Melodi): C.wav, D.wav, E.wav, F.wav, G.wav
    """
    os.makedirs(SOUNDS_DIR, exist_ok=True)

    all_specs = []
    for info in LEFT_HAND_NOTES.values():
        all_specs.append((info["file"], info["freq"], True))
    for info in RIGHT_HAND_NOTES.values():
        all_specs.append((info["file"], info["freq"], False))

    created_count = 0
    for filename, freq, is_bass in all_specs:
        filepath = os.path.join(SOUNDS_DIR, filename)
        if not force and os.path.exists(filepath):
            continue
        duration = 1.9 if is_bass else 1.5
        pcm = synthesize_piano_note(freq=freq, duration=duration, is_bass=is_bass)
        save_wav(filepath, pcm)
        created_count += 1
        print(f"[Audio Generator] Dibuat: {filename} ({freq:.2f} Hz)")

    if created_count == 0:
        print("[Audio Generator] Semua file suara piano sudah tersedia di folder sounds/.")
    else:
        print(f"[Audio Generator] Selesai! {created_count} file .wav berhasil dibuat.")


if __name__ == "__main__":
    generate_all_piano_sounds(force=True)
