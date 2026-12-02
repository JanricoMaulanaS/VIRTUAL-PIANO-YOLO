"""
piano_sound.py
Modul pemutar audio piano real-time dengan latency rendah menggunakan Pygame.
Mendukung polifoni (dua tangan & chord bersamaan) dan auto-generate file .wav
apabila folder sounds/ masih kosong.
"""

import os
from typing import Dict, List, Optional
import pygame

from config import (
    AUDIO_BUFFER_SIZE,
    AUDIO_NUM_CHANNELS,
    AUDIO_SAMPLE_RATE,
    AUDIO_VOLUME,
    LEFT_HAND_NOTES,
    RIGHT_HAND_NOTES,
    SOUNDS_DIR,
)
from generate_sounds import generate_all_piano_sounds


class PianoSoundEngine:
    """Mengelola pemuatan dan pemutaran nada piano dengan delay minimal."""

    def __init__(self, auto_generate: bool = True) -> None:
        self.muted: bool = False
        self.sounds: Dict[str, pygame.mixer.Sound] = {}
        self._initialized: bool = False

        if auto_generate:
            generate_all_piano_sounds(force=False)

        self._init_mixer()
        self._load_all_sounds()

    def _init_mixer(self) -> None:
        """Inisialisasi pygame.mixer dengan buffer kecil agar suara tidak delay."""
        try:
            # pre_init HARUS dipanggil sebelum pygame.init() untuk kontrol buffer
            pygame.mixer.pre_init(
                frequency=AUDIO_SAMPLE_RATE,
                size=-16,
                channels=2,
                buffer=AUDIO_BUFFER_SIZE,
            )
            pygame.mixer.init()
            pygame.mixer.set_num_channels(AUDIO_NUM_CHANNELS)
            self._initialized = True
        except pygame.error as exc:
            print(f"[WARNING] Gagal menginisialisasi audio Pygame: {exc}")
            print("[WARNING] Aplikasi tetap berjalan tanpa suara.")
            self._initialized = False

    def _load_all_sounds(self) -> None:
        """Memuat seluruh file .wav untuk tangan kiri (Bass) dan tangan kanan (Melodi)."""
        if not self._initialized:
            return

        note_groups = [
            ("Left", LEFT_HAND_NOTES),
            ("Right", RIGHT_HAND_NOTES),
        ]

        for hand_label, mapping in note_groups:
            for finger_name, info in mapping.items():
                note_key = f"{hand_label}_{finger_name}"
                filepath = os.path.join(SOUNDS_DIR, info["file"])
                if not os.path.exists(filepath):
                    print(f"[WARNING] File audio tidak ditemukan: {filepath}")
                    continue
                try:
                    sound = pygame.mixer.Sound(filepath)
                    sound.set_volume(AUDIO_VOLUME)
                    self.sounds[note_key] = sound
                except pygame.error as exc:
                    print(f"[WARNING] Gagal memuat {filepath}: {exc}")

        print(f"[PianoSoundEngine] {len(self.sounds)} nada piano siap dimainkan.")

    def play_note(self, hand_label: str, finger_name: str) -> Optional[dict]:
        """
        Memainkan satu nada piano berdasarkan tangan ('Left'/'Right') dan jari.
        Mengembalikan metadata nada yang dimainkan agar bisa ditampilkan di UI.
        """
        mapping = LEFT_HAND_NOTES if hand_label == "Left" else RIGHT_HAND_NOTES
        note_info = mapping.get(finger_name)
        if note_info is None:
            return None

        if self._initialized and not self.muted:
            note_key = f"{hand_label}_{finger_name}"
            sound = self.sounds.get(note_key)
            if sound is not None:
                # Cari channel kosong agar nada sebelumnya tidak terpotong (polifoni)
                channel = pygame.mixer.find_channel(force=True)
                if channel is not None:
                    channel.play(sound)

        return note_info

    def play_notes(self, hand_label: str, finger_names: List[str]) -> List[dict]:
        """Memainkan beberapa nada sekaligus (untuk kombinasi jari / chord)."""
        played = []
        for finger in finger_names:
            info = self.play_note(hand_label, finger)
            if info is not None:
                played.append(info)
        return played

    def toggle_mute(self) -> bool:
        """Mengaktifkan atau menonaktifkan mode bisu (mute)."""
        self.muted = not self.muted
        return self.muted

    def close(self) -> None:
        """Menutup audio mixer dengan rapi saat aplikasi keluar."""
        if self._initialized:
            pygame.mixer.quit()
            self._initialized = False
