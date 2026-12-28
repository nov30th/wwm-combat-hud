"""The boss banner: title, one line of instruction, and the timer line between them.

The line grows from the centre to both ends while the attack winds up. For some
attacks it then burns white and shrinks back while the attack is going on.
Nothing here knows any boss: position, colour and length are all that is read.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from . import darkest
from ..layout import LINE_CX, LINE_HALF, LINE_Y

SWAY = 26            # the banner moves a little with the camera
MATCH = 0.62
START = 44           # the ornament hides the line up to here


@dataclass(frozen=True)
class PromptReading:
    colour: str              # "red" or "gold"
    reach: float             # how far the line has grown, 0..1
    burning: bool            # white-hot: the attack is going on
    line_image: np.ndarray   # the instruction
    title_image: np.ndarray


class PromptReader:
    def __init__(self, ornament: np.ndarray):
        self.ornament = ornament.astype(np.uint8)
        self.half = ornament.shape[0] // 2

    def _centre(self, frame: np.ndarray) -> tuple[int, int] | None:
        h = self.half
        y0, x0 = LINE_Y - SWAY - h, LINE_CX - SWAY - h
        area = frame[y0 : LINE_Y + SWAY + h + 1, x0 : LINE_CX + SWAY + h + 1]
        area = darkest(area)
        scores = cv2.matchTemplate(area, self.ornament, cv2.TM_CCOEFF_NORMED)
        _, best, _, (x, y) = cv2.minMaxLoc(scores)
        return (x0 + x + h, y0 + y + h) if best >= MATCH else None

    def read(self, frame: np.ndarray) -> PromptReading | None:
        centre = self._centre(frame)
        if centre is None:
            return None
        cx, cy = centre
        rows = frame[cy - 2 : cy + 3].astype(np.int16)
        b, r = rows[..., 0], rows[..., 2]
        white = rows.min(axis=2) > 185
        coloured = (r > 145) & (r - b > 45)
        lit = (white | coloured).any(axis=0)

        def walk(step: int) -> int:
            x, last, gap = START, START - 1, 0
            while x < LINE_HALF + 14 and 0 <= cx + step * x < frame.shape[1]:
                if lit[cx + step * x]:
                    last, gap = x, 0
                else:
                    gap += 1
                    if gap > 7:
                        break
                x += 1
            return last

        ends = walk(-1), walk(1)
        # something bright behind one side can stretch it; the shorter side is the honest one
        length = min(ends) if abs(ends[0] - ends[1]) > 16 else sum(ends) / 2
        sample = np.concatenate([rows[1:4, cx - 70 : cx - 46].reshape(-1, 3), rows[1:4, cx + 47 : cx + 71].reshape(-1, 3)])
        strong = sample[sample[:, 2] > 145]
        green_over_blue = float(np.median(strong[:, 1] - strong[:, 0])) if len(strong) else 40.0
        n = int(length)
        tips = [frame[cy - 1 : cy + 2, cx + s * n - 45 : cx + s * n + 46] for s in (-1, 1)]
        burning = n > START + 12 and min(float((t.min(axis=2) > 200).any(axis=0).mean()) if t.size else 0.0 for t in tips) > 0.25
        return PromptReading(
            colour="red" if green_over_blue < 20 else "gold",
            reach=float(np.clip((length - START) / (LINE_HALF - START), 0, 1)),
            burning=bool(burning),
            line_image=frame[cy + 70 : cy + 140, max(0, cx - 470) : cx + 471].copy(),
            title_image=frame[cy - 106 : cy - 24, max(0, cx - 240) : cx + 241].copy(),
        )
