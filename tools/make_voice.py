"""Developer tool: make the voice files that are still missing, bring all of them to the same loudness and cut the
silence around the words.

    python tools/make_voice.py          only what is missing
    python tools/make_voice.py all      the others too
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


# The sound of a raid under the words, dB in the bands 100 Hz wide at the bottom and a quarter of their pitch further up;
# measured on the seconds before 77 spoken numbers of a recording.
_EDGES = np.array([100, 200, 300, 400, 510, 630, 770, 920, 1080, 1270, 1480, 1720, 2000, 2320, 2700, 3150, 3700, 4400, 5300, 6400, 7700, 9500])
_FIGHT = np.interp(np.arange(21), [0, 2, 6, 11, 15, 20], [-38.0, -42.0, -45.0, -48.0, -51.0, -60.0])


def heard(x: np.ndarray, rate: int) -> float:
    """How loud a word seems in a fight, in dB of a sound with the energy of all its parts. A sound that is spread over many
    bands is heard louder than one of the same energy in a few, and what the fight covers does not count. By dB(A) alone 三 and
    二 were as loud as 一, and to the player they were much too quiet."""
    n = max(len(x), rate // 5)
    power, f = np.abs(np.fft.rfft(x, n)) ** 2 / n**2 * 2 * n / len(x), np.fft.rfftfreq(n, 1 / rate)
    band = np.array([power[(f >= a) & (f < b)].sum() for a, b in zip(_EDGES, _EDGES[1:])]) + 1e-12
    fight = 10 ** (_FIGHT / 10)
    return float(10 / 0.23 * np.log10((((band + fight) ** 0.23) - fight**0.23).sum() + 1e-9))


def match(path: Path, like: float) -> float:
    """Makes a word as loud as another one seems. What does not fit is pressed together, not cut off."""
    shape, x = _load(path)
    low, high = -12.0, 24.0
    for _ in range(24):
        gain = (low + high) / 2
        y = np.tanh(x * 10 ** (gain / 20) / 0.93) * 0.93
        low, high = (gain, high) if heard(y, shape.framerate) < like else (low, gain)
    with wave.open(str(path), "wb") as f:
        f.setparams(shape)
        f.writeframes((y * 32767).round().astype("<i2").tobytes())
    return gain


if __name__ == "__main__":
    from wwmhud.prompts import PromptBook
    from wwmhud.voice import FIXED, file_name, synthesise

    folder = ROOT / "assets" / "voice"
    book = PromptBook(ROOT / "assets" / "prompts.json", ROOT / "assets" / "english.json")
    book.speak(True)                                # with the bosses that only the global server has so far
    phrases = list(dict.fromkeys(FIXED + book.phrases()))
    new = [p for p in phrases if not (folder / file_name(p)).exists()]
    synthesise(new, folder)
    levels = []
    for phrase in phrases if "all" in sys.argv[1:] else new:             # what is finished already would only lose by it
        before = loudness(folder / file_name(phrase))
        length, after = finish(folder / file_name(phrase))
        levels.append((before, after))
        print(f"{phrase}  {length:.2f} s  {before:.1f} -> {after:.1f} dB")
    if not levels:
        sys.exit("nothing was missing")
    print("spread before %.1f, after %.1f dB" % tuple(max(v) - min(v) for v in zip(*levels)))
    if "all" in sys.argv[1:] or {"一", "二", "三"} & set(new):
        shape, one = _load(folder / file_name("一"))
        for number in "二三":                             # they come one second apart, so every difference is heard
            print(f"{number}  {match(folder / file_name(number), heard(one, shape.framerate)):+.1f} dB to be heard like 一")
