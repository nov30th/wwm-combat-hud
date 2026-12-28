"""Developer tool: run the real readers over the cut HUD clips once, then replay the tracker on them in seconds.

    python tools/replay_clips.py read  <clip folder>     (parallel, cached in work/readings)
    python tools/replay_clips.py check                    (timeline, sounds and accuracy)
"""

from __future__ import annotations

import pickle
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
START, LENGTH, FPS, PARTS = 171.0, 97, 10, 8
CACHE = ROOT / "work" / "readings"
NAMES = {"skill": "skills", "buff": "buffs", "prompt": "prompt", "boss": "boss", "party": "party"}


def read_part(job: tuple[str, int]) -> str:
    from wwmhud.reader import HudReader

    folder, part = job
    cv2.setNumThreads(1)
    reader = HudReader(ROOT / "assets")
    clips = {name: cv2.VideoCapture(f"{folder}/{file}_{part}.mkv") for file, name in NAMES.items()}
    out, k = [], 0
    while True:
        frames = {}
        for name, clip in clips.items():
            ok, frame = clip.read()
            if not ok:
                break
            frames[name] = frame
        if len(frames) < len(clips):
            break
        r = reader.read(frames, START + part * LENGTH + k / FPS)
        for b in r.buffs or []:
            pass
        out.append(r)
        k += 1
    CACHE.mkdir(parents=True, exist_ok=True)
    (CACHE / f"{part}.pkl").write_bytes(pickle.dumps(out, protocol=5))
    return f"part {part}: {len(out)} frames"


def load() -> list:
    return [r for p in range(PARTS) for r in pickle.loads((CACHE / f"{p}.pkl").read_bytes())]


def main() -> None:
    if sys.argv[1] == "read":
        with ProcessPoolExecutor(PARTS) as pool:
            for line in pool.map(read_part, [(sys.argv[2], p) for p in range(PARTS)]):
                print(line)


if __name__ == "__main__":
    main()
