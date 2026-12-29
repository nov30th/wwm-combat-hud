"""Developer tool: make the voice files that are still missing, bring all of them to the same loudness and cut the
silence around the words.

    python tools/make_voice.py
"""

from __future__ import annotations

import sys
import wave
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
TARGET = -18.0          # dB(A) of the spoken parts: as loud as the low tone, well above the game


def _load(path: Path) -> tuple[object, np.ndarray]:
    with wave.open(str(path)) as f:
        return f.getparams(), np.frombuffer(f.readframes(f.getnframes()), "<i2").astype(np.float64) / 32768


def _level(x: np.ndarray, rate: int) -> float:
    spectrum, f = np.fft.rfft(x), np.fft.rfftfreq(len(x), 1 / rate)
    f2 = f * f
    weight = 1.2589 * 12194**2 * f2 * f2 / ((f2 + 20.6**2) * np.sqrt((f2 + 107.7**2) * (f2 + 737.9**2)) * (f2 + 12194**2))
    y = np.fft.irfft(spectrum * weight, len(x))
    step = rate // 50
    power = np.array([np.mean(y[i : i + step] ** 2) for i in range(0, max(1, len(y) - step), step)])
    spoken = power[power > power.max() / 100]
    return float(10 * np.log10(spoken.mean() + 1e-12))


def loudness(path: Path) -> float:
    shape, x = _load(path)
    return _level(x, shape.framerate)


def finish(path: Path) -> tuple[float, float]:
    """Same loudness for all, then nothing but the words. Returns length and loudness."""
    shape, x = _load(path)
    for _ in range(3):
        x = x * min(10 ** ((TARGET - _level(x, shape.framerate)) / 20), 0.95 / np.abs(x).max())
    loud = np.flatnonzero(np.abs(x) > 500 / 32768)
    x = x[max(0, loud[0] - int(0.008 * shape.framerate)) : loud[-1] + int(0.06 * shape.framerate)]
    with wave.open(str(path), "wb") as f:
        f.setparams(shape)
        f.writeframes((x * 32767).round().astype("<i2").tobytes())
    return len(x) / shape.framerate, _level(x, shape.framerate)


if __name__ == "__main__":
    from wwmhud.prompts import PromptBook
    from wwmhud.voice import FIXED, file_name, synthesise

    folder = ROOT / "assets" / "voice"
    phrases = list(dict.fromkeys(FIXED + PromptBook(ROOT / "assets" / "prompts.json").phrases()))
    synthesise([p for p in phrases if not (folder / file_name(p)).exists()], folder)
    levels = []
    for phrase in phrases:
        before = loudness(folder / file_name(phrase))
        length, after = finish(folder / file_name(phrase))
        levels.append((before, after))
        print(f"{phrase}  {length:.2f} s  {before:.1f} -> {after:.1f} dB")
    print("spread before %.1f, after %.1f dB" % tuple(max(v) - min(v) for v in zip(*levels)))
