"""Original anime-inspired pentatonic synth BGM for the setup wizard (zero copyright).

Synthesizes a warm, loopable music-box / soft-synth melody in pure Python (``math`` +
``wave``) and plays it asynchronously on Windows via ``winsound`` with mute support.
"""

from __future__ import annotations

import math
import struct
import sys
import tempfile
import wave
from pathlib import Path

SAMPLE_RATE = 22050

# Original 32-step (16 s) Japanese Yo-pentatonic melody (D5-E5-G5-A5-B5-D6) with soft pad bass.
_NOTE_HZ: dict[str, float] = {
    "R": 0.0,
    "G3": 196.00,
    "A3": 220.00,
    "B3": 246.94,
    "D4": 293.66,
    "E4": 329.63,
    "G4": 392.00,
    "A4": 440.00,
    "B4": 493.88,
    "D5": 587.33,
    "E5": 659.25,
    "G5": 783.99,
    "A5": 880.00,
    "B5": 987.77,
    "D6": 1174.66,
}

# (melody_note, bass_root, beats) at 120 BPM (0.5 s per beat -> 16.0 s seamless loop)
_SCORE: tuple[tuple[str, str, float], ...] = (
    ("D5", "G3", 1.0),
    ("E5", "G3", 1.0),
    ("G5", "G3", 1.5),
    ("A5", "G3", 0.5),
    ("B5", "A3", 1.0),
    ("A5", "A3", 1.0),
    ("G5", "A3", 1.5),
    ("E5", "A3", 0.5),
    ("D5", "B3", 1.0),
    ("G5", "B3", 1.0),
    ("A5", "B3", 1.5),
    ("B5", "B3", 0.5),
    ("D6", "D4", 1.5),
    ("B5", "D4", 0.5),
    ("A5", "D4", 2.0),
    ("B5", "G3", 1.0),
    ("A5", "G3", 1.0),
    ("G5", "G3", 1.0),
    ("E5", "G3", 1.0),
    ("G5", "A3", 1.0),
    ("A5", "A3", 1.0),
    ("B5", "A3", 1.5),
    ("A5", "A3", 0.5),
    ("G5", "B3", 1.0),
    ("E5", "B3", 1.0),
    ("D5", "B3", 1.5),
    ("E5", "B3", 0.5),
    ("G5", "D4", 1.0),
    ("A5", "D4", 1.0),
    ("D5", "D4", 2.0),
)


def synthesize_sakura_loop_wav(output_path: Path, *, volume: float = 0.28) -> Path:
    """Write an original ~16-second loopable anime-style music-box WAV to ``output_path``."""
    beat_s = 0.5
    pcm = bytearray()
    for lead_name, bass_name, beats in _SCORE:
        lead_hz = _NOTE_HZ[lead_name]
        bass_hz = _NOTE_HZ[bass_name]
        n_samples = int(SAMPLE_RATE * beats * beat_s)
        for i in range(n_samples):
            t = i / SAMPLE_RATE
            progress = i / max(n_samples, 1)
            # Soft bell/koto attack + smooth exponential decay
            env = min(1.0, t / 0.015) * math.exp(-3.2 * progress)
            lead = (
                (
                    math.sin(2.0 * math.pi * lead_hz * t)
                    + 0.35 * math.sin(4.0 * math.pi * lead_hz * t)
                    + 0.12 * math.sin(6.0 * math.pi * lead_hz * t)
                )
                * env
                if lead_hz > 0
                else 0.0
            )
            pad_env = min(1.0, t / 0.04) * (1.0 - 0.35 * progress)
            bass = (
                0.30
                * (
                    math.sin(2.0 * math.pi * bass_hz * t)
                    + 0.4 * math.sin(3.0 * math.pi * bass_hz * t)
                )
                * pad_env
                if bass_hz > 0
                else 0.0
            )
            sample = max(-1.0, min(1.0, (lead + bass) * volume))
            pcm += struct.pack("<h", int(sample * 32767))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(output_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(SAMPLE_RATE)
        wf.writeframes(bytes(pcm))
    return output_path


class BgmPlayer:
    """Plays the original setup BGM loop on Windows (safe no-op elsewhere or when muted)."""

    def __init__(self) -> None:
        self._playing = False
        self._muted = False
        self._wav_path: Path | None = None

    @property
    def is_playing(self) -> bool:
        return self._playing and not self._muted

    @property
    def is_muted(self) -> bool:
        return self._muted

    def start(self) -> None:
        if self._muted:
            return
        if self._wav_path is None or not self._wav_path.is_file():
            self._wav_path = Path(tempfile.gettempdir()) / "reescale_free_sakura_bgm.wav"
            synthesize_sakura_loop_wav(self._wav_path)
        self._play_file(self._wav_path)
        self._playing = True

    def stop(self) -> None:
        self._stop_playback()
        self._playing = False

    def toggle_mute(self) -> bool:
        self._muted = not self._muted
        if self._muted:
            self.stop()
        else:
            self.start()
        return self._muted

    @staticmethod
    def _play_file(path: Path) -> None:
        if sys.platform != "win32":
            return
        try:
            import winsound

            winsound.PlaySound(
                str(path),
                winsound.SND_FILENAME | winsound.SND_ASYNC | winsound.SND_LOOP,
            )
        except (ImportError, RuntimeError):
            pass

    @staticmethod
    def _stop_playback() -> None:
        if sys.platform != "win32":
            return
        try:
            import winsound

            winsound.PlaySound(None, winsound.SND_PURGE)
        except (ImportError, RuntimeError):
            pass
