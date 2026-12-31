"""Developer tool: make the warning tones. Four of them, so that the ear knows how bad it is before the first word is said.

    python tools/make_tones.py
"""

from __future__ import annotations

import sys
import wave
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]
RATE = 22050                                          # like the spoken words, which are mixed with them


def note(frequency: float, seconds: float, partials: dict[float, float], fade: float, attack: float = 0.003, bend: float = 0.0) -> np.ndarray:
    """One struck or blown note. `partials` are the overtones and how loud they are; high ones die away sooner."""
    t = np.arange(int(RATE * seconds)) / RATE
    out = np.zeros_like(t)
    pitch = 1 + bend * np.exp(-t / 0.03)
    for k, loud in partials.items():
        if frequency * k < 0.45 * RATE:
            out += loud * np.sin(2 * np.pi * np.cumsum(frequency * k * pitch) / RATE) * np.exp(-t / fade * (1 + 0.25 * (k - 1)))
    return out * np.minimum(1, t / attack) * np.minimum(1, (seconds - t) / 0.012)


def together(length: float, *parts: tuple[float, np.ndarray]) -> np.ndarray:
    out = np.zeros(int(RATE * length))
    for start, sound in parts:
        i = int(RATE * start)
        out[i : i + len(sound)] += sound[: len(out) - i]
    return out


BELL = {1: 1.0, 2.0: 0.55, 2.76: 0.35, 4.1: 0.18, 5.4: 0.10}
BRIGHT = {1: 1.0, 2: 0.6, 3: 0.45, 4: 0.25, 5: 0.15, 6: 0.08}
HORN = {n: 1.0 / n**0.8 for n in range(1, 12)}

TONES = {                                             # name: (sound, loudness in dB(A))
    # whoever misses this one is dead: a horn, short and long
    "deadly": (together(0.52, *((at, note(f, long, HORN, 0.5, 0.008, -0.04)) for at, long in ((0.0, 0.11), (0.15, 0.36)) for f in (311.1, 392.0, 466.2))), -15.0),
    # deflect, dodge, jump: two bright notes going up
    "danger": (together(0.34, (0.0, note(740.0, 0.10, BRIGHT, 0.10)), (0.075, note(1108.7, 0.26, BRIGHT, 0.11))), -16.5),
    # you are the one: the two strokes of a bell
    "mark": (together(0.50, (0.0, note(987.8, 0.20, BELL, 0.12)), (0.11, note(1318.5, 0.38, BELL, 0.16))), -16.5),
    # a task, no hurry: one soft bell
    "notice": (together(0.40, (0.0, note(880.0, 0.40, BELL, 0.13))), -20.0),
    # three, two, one where numbers are spoken as well
    "tick": (together(0.06, (0.0, note(1046.5, 0.06, {1: 1.0, 2: 0.2}, 0.03))), -19.0),
}

if __name__ == "__main__":
    from make_voice import _level

    folder = ROOT / "assets" / "voice"
    for name, (sound, target) in TONES.items():
        for _ in range(4):
            sound = sound * min(10 ** ((target - _level(sound, RATE)) / 20), 0.95 / np.abs(sound).max())
        with wave.open(str(folder / f"tone_{name}.wav"), "wb") as f:
            f.setnchannels(1)
            f.setsampwidth(2)
            f.setframerate(RATE)
            f.writeframes((sound * 32767).round().astype("<i2").tobytes())
        print(f"{name}  {len(sound) / RATE:.2f} s  {_level(sound, RATE):.1f} dB  peak {np.abs(sound).max():.2f}")
