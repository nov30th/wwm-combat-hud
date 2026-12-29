"""Developer tool: make the voice files that are still missing, and cut the silence around the words.

    python tools/make_voice.py
"""

from __future__ import annotations

import sys
import wave
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def trim(path: Path) -> float:
    with wave.open(str(path)) as f:
        shape, data = f.getparams(), np.frombuffer(f.readframes(f.getnframes()), "<i2")
    loud = np.flatnonzero(np.abs(data.astype(int)) > 500)
    keep = data[max(0, loud[0] - int(0.008 * shape.framerate)) : loud[-1] + int(0.06 * shape.framerate)]
    with wave.open(str(path), "wb") as f:
        f.setparams(shape)
        f.writeframes(keep.tobytes())
    return len(keep) / shape.framerate


if __name__ == "__main__":
    from wwmhud.prompts import PromptBook
    from wwmhud.voice import FIXED, file_name, synthesise

    folder = ROOT / "assets" / "voice"
    wanted = [p for p in FIXED + PromptBook(ROOT / "assets" / "prompts.json").phrases() if not (folder / file_name(p)).exists()]
    synthesise(wanted, folder)
    for phrase in wanted:
        print(phrase, f"{trim(folder / file_name(phrase)):.2f} s")
