"""
gesture_recognition.py
Modul pengenalan gesture tangan untuk Gesture Synth (YOLO + MediaPipe).
Mengimplementasikan pemetaan presisi tinggi seperti Gesture Synth:
  - Tangan Kiri:
      * Scale Degree 1..7 (1..5 jari, Index+Pinky = 6/VI, Index+Pinky+Thumb = 7/VII)
      * Major vs Minor (kemiringan pergelangan tangan: masuk = Major, keluar = Minor)
      * Pitch Shift (posisi vertikal tangan: atas < 0.5 = +1 semitone, bawah >= 0.8 = -1 semitone)
  - Tangan Kanan:
      * Chord Quality 1..4 (jumlah jari telunjuk..kelingking: Root, 1st, Maj7/Min7, Dom7/Dim7)
      * Octave Low/High (ibu jari terbuka keluar = Low, terlipat = High)
      * Volume 0.0..1.0 (ketinggian pergelangan tangan kanan)
      * Filter Sweep -1.0..1.0 (kemiringan tangan kanan)
  - Stabilisasi debounce 100ms + dropout tolerance 50ms agar perpindahan chord halus.
"""

from dataclasses import dataclass, field
import time
from typing import Dict, List, Optional, Tuple

from hand_detection import DetectedHand


@dataclass
class SynthGestureTelemetry:
    """Data telemetri real-time yang dikirim ke UI & Audio Synth."""
    left_detected: bool = False
    right_detected: bool = False

    # Tangan Kiri
    left_degree: int = 0             # 0 = diam, 1..7 = scale degree (I..VII)
    left_is_major: bool = True       # True = Major (tilt >= 0), False = Minor (tilt < 0)
    left_tilt: float = 0.0           # -1.0 .. 1.0
    left_pitch_zone: str = "off"     # "raise" (<0.5), "off" (0.5..0.8), "lower" (>=0.8)

    # Tangan Kanan
    right_quality: int = 0           # 0 = diam, 1=Root, 2=1st, 3=Maj7/Min7, 4=Dom7/Dim7
    right_thumb_low: bool = True     # True = Low octave, False = High octave
    right_volume: float = 0.75       # 0.0 .. 1.0 (dipetakan dari tinggi pergelangan tangan)
    right_filter_tilt: float = 0.0   # -1.0 .. 1.0 (sweep filter lowpass)

    # Landmark ternormalisasi untuk digambar di canvas web (x, y dalam 0..1)
    landmarks: List[List[Tuple[float, float]]] = field(default_factory=list)


class _Debouncer:
    """Debounce 100ms + dropout tolerance 50ms seperti Gesture Synth."""

    def __init__(self, hold_sec: float = 0.10, dropout_sec: float = 0.05) -> None:
        self.hold_sec = hold_sec
        self.dropout_sec = dropout_sec
        self.stable_val = None
        self.candidate_val = None
        self.candidate_since: float = 0.0
        self.zero_since: Optional[float] = None

    def update(self, raw_val, now: float):
        # Toleransi dropout singkat (misal kehilangan deteksi 1 frame)
        if raw_val == 0 and self.stable_val not in (None, 0):
            if self.zero_since is None:
                self.zero_since = now
            if (now - self.zero_since) < self.dropout_sec:
                return self.stable_val
        else:
            self.zero_since = None

        if raw_val == self.stable_val:
            self.candidate_val = raw_val
            self.candidate_since = now
            return self.stable_val

        if raw_val != self.candidate_val:
            self.candidate_val = raw_val
            self.candidate_since = now
            return self.stable_val if self.stable_val is not None else raw_val

        if (now - self.candidate_since) >= self.hold_sec:
            self.stable_val = raw_val
        return self.stable_val if self.stable_val is not None else raw_val


class GestureRecognizer:
    """Menganalisis 21 landmark MediaPipe menjadi parameter Gesture Synth real-time."""

    def __init__(self) -> None:
        self._left_deg_db = _Debouncer(hold_sec=0.09, dropout_sec=0.06)
        self._left_maj_db = _Debouncer(hold_sec=0.08, dropout_sec=0.05)
        self._right_qual_db = _Debouncer(hold_sec=0.09, dropout_sec=0.06)
        self._right_oct_db = _Debouncer(hold_sec=0.08, dropout_sec=0.05)
        self._smooth_vol: float = 0.65
        self._smooth_filter: float = 0.0

    def analyze_hands(self, hands: List[DetectedHand]) -> SynthGestureTelemetry:
        """Menghasilkan SynthGestureTelemetry dari daftar tangan pada frame saat ini."""
        now = time.monotonic()
        tel = SynthGestureTelemetry()

        by_label: Dict[str, DetectedHand] = {}
        for h in hands:
            by_label[h.label] = h
            tel.landmarks.append([(round(pt[0], 4), round(pt[1], 4)) for pt in h.landmarks_norm])

        # --- TANGAN KIRI ---
        left_hand = by_label.get("Left")
        if left_hand is not None:
            tel.left_detected = True
            lm = left_hand.landmarks_norm
            raw_deg = self._compute_left_degree(lm)
            tilt = self._compute_hand_tilt(lm, "Left")
            raw_major = 1 if tilt >= -0.02 else 0

            tel.left_degree = int(self._left_deg_db.update(raw_deg, now) or 0)
            tel.left_is_major = bool(self._left_maj_db.update(raw_major, now))
            tel.left_tilt = round(tilt, 3)

            max_y = max(pt[1] for pt in lm)
            if max_y < 0.50:
                tel.left_pitch_zone = "raise"
            elif max_y >= 0.80:
                tel.left_pitch_zone = "lower"
            else:
                tel.left_pitch_zone = "off"
        else:
            tel.left_degree = int(self._left_deg_db.update(0, now) or 0)

        # --- TANGAN KANAN ---
        right_hand = by_label.get("Right")
        if right_hand is not None:
            tel.right_detected = True
            lm = right_hand.landmarks_norm
            raw_qual = self._compute_right_quality(lm)
            raw_thumb_out = 1 if self._is_thumb_extended(lm, "Right") else 0

            tel.right_quality = int(self._right_qual_db.update(raw_qual, now) or 0)
            tel.right_thumb_low = bool(self._right_oct_db.update(raw_thumb_out, now))

            # Volume dari ketinggian pergelangan tangan kanan (0.05 = max 1.0, 0.95 = 0.0)
            wrist_y = lm[0][1]
            clamped_y = max(0.05, min(0.95, wrist_y))
            raw_vol = (0.95 - clamped_y) / 0.90
            self._smooth_vol = 0.72 * self._smooth_vol + 0.28 * raw_vol
            tel.right_volume = round(self._smooth_vol, 3)

            # Filter sweep dari kemiringan tangan kanan (-1..1)
            raw_filter = self._compute_hand_tilt(lm, "Right")
            self._smooth_filter = 0.75 * self._smooth_filter + 0.25 * raw_filter
            tel.right_filter_tilt = round(self._smooth_filter, 3)
        else:
            tel.right_quality = int(self._right_qual_db.update(0, now) or 0)
            tel.right_volume = round(self._smooth_vol, 3)
            tel.right_filter_tilt = round(self._smooth_filter, 3)

        return tel

    @staticmethod
    def _finger_flags(lm: List[Tuple[float, float, float]], label: str) -> Dict[str, bool]:
        """Status 5 jari (tip.y < pip.y untuk 4 jari, x comparison untuk ibu jari)."""
        return {
            "thumb": GestureRecognizer._is_thumb_extended(lm, label),
            "index": lm[8][1] < lm[6][1],
            "middle": lm[12][1] < lm[10][1],
            "ring": lm[16][1] < lm[14][1],
            "pinky": lm[20][1] < lm[18][1],
        }

    @staticmethod
    def _is_thumb_extended(lm: List[Tuple[float, float, float]], label: str) -> bool:
        """
        Pada frame cermin (mirrored):
          - Tangan Kiri (di sisi kiri layar): ibu jari mengarah ke kanan (+x) saat terbuka.
          - Tangan Kanan (di sisi kanan layar): ibu jari mengarah ke kiri (-x) saat terbuka.
        """
        if label == "Left":
            return (lm[4][0] - lm[3][0]) > 0.015
        return (lm[3][0] - lm[4][0]) > 0.015

    @staticmethod
    def _compute_left_degree(lm: List[Tuple[float, float, float]]) -> int:
        """
        Pemetaan derajat tangga nada (1..7) untuk Tangan Kiri:
          - Telunjuk + Kelingking saja (rock sign)        -> 6 (VI)
          - Telunjuk + Kelingking + Ibu Jari (ILY sign)   -> 7 (VII)
          - Selain itu: total jari terangkat (1..5)       -> 1..5 (I..V)
        """
        f = GestureRecognizer._finger_flags(lm, "Left")
        if f["index"] and f["pinky"] and not f["middle"] and not f["ring"] and not f["thumb"]:
            return 6
        if f["index"] and f["pinky"] and f["thumb"] and not f["middle"] and not f["ring"]:
            return 7
        count = sum(1 for v in f.values() if v)
        return min(5, count)

    @staticmethod
    def _compute_right_quality(lm: List[Tuple[float, float, float]]) -> int:
        """Menghitung 4 jari non-ibu-jari pada Tangan Kanan (1..4)."""
        f = GestureRecognizer._finger_flags(lm, "Right")
        return int(f["index"]) + int(f["middle"]) + int(f["ring"]) + int(f["pinky"])

    @staticmethod
    def _compute_hand_tilt(lm: List[Tuple[float, float, float]], label: str) -> float:
        """
        Mengukur kemiringan tangan (-1.0 = miring keluar, +1.0 = miring ke dalam)
        dengan membandingkan posisi x sendi tengah (MCP 9 & 13) terhadap pergelangan (0).
        """
        wrist_x = lm[0][0]
        mid_mcp_x = 0.5 * (lm[9][0] + lm[13][0])
        dx = mid_mcp_x - wrist_x
        # Pada tampilan cermin:
        # Tangan Kiri miring ke dalam (menuju tengah layar) -> dx > 0
        # Tangan Kanan miring ke dalam (menuju tengah layar) -> dx < 0
        signed = dx if label == "Left" else -dx
        normalized = signed / 0.12
        return max(-1.0, min(1.0, normalized))
