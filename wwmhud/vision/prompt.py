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
KEEP = 0.42          # enough where the banner was a moment ago; without a banner it is about 0.15
START = 44           # the ornament hides the line up to here


@dataclass(frozen=True)
class PromptReading:
    colour: str              # "red" or "gold"
    reach: float             # how far the line has grown, 0..1
    burning: bool            # white-hot: the attack is going on
    line_image: np.ndarray   # the instruction
    title_image: np.ndarray
    low: int = 0             # so much lower than usual it stands, under something of the boss's own


class PromptReader:
    def __init__(self, ornament: np.ndarray):
        self.ornament = ornament.astype(np.uint8)
        self.half = ornament.shape[0] // 2
        self._last: tuple[int, int] | None = None
        self._line = LINE_Y[0]               # the one of its places where it was found
        self._misses = 0
        self.wide = False                    # the titles of the global client are twice as long

    def _centre(self, frame: np.ndarray) -> tuple[int, int] | None:
        # while a prompt is up only its own place is looked at; two of them are so near that it may be seen from both
        found = {y: at for y in ((self._line,) if self._last else LINE_Y) if (at := self._at(frame, y)) is not None}
        if found:
            self._line = min(found, key=lambda y: abs(found[y][1] - y))
            self._last, self._misses = found[self._line], 0
            return self._last
        self._misses += 1
        if self._misses > 6:
            self._last = None
        return None

    def _at(self, frame: np.ndarray, line_y: int) -> tuple[int, int] | None:
        h = self.half
        y0, x0 = line_y - SWAY - h, LINE_CX - SWAY - h
        area = frame[y0 : line_y + SWAY + h + 1, x0 : LINE_CX + SWAY + h + 1]
        if area.shape[0] < 2 * (SWAY + h) + 1:
            return None
        scores = cv2.matchTemplate(darkest(area), self.ornament, cv2.TM_CCOEFF_NORMED)
        _, best, _, (x, y) = cv2.minMaxLoc(scores)
        if best < MATCH:
            # a flash washes the ornament out in the very moment the line is full
            if self._last is None:
                return None
            left, top = max(0, self._last[0] - x0 - h - 5), max(0, self._last[1] - y0 - h - 5)
            near = scores[top : top + 11, left : left + 11]
            if not near.size or near.max() < KEEP:
                return None
            row, column = np.unravel_index(int(np.argmax(near)), near.shape)
            x, y = left + int(column), top + int(row)
        return x0 + x + h, y0 + y + h

    @staticmethod
    def _length(frame: np.ndarray, cx: int, cy: int) -> int:
        """How far the line reaches from the centre. It is brighter than what lies above and below it, the empty
        track is darker, and both halves are equally long: the length that agrees best with all of that wins, so
        an icon or a spell over part of it does no harm, and a thin line in a small window is enough."""
        far = LINE_HALF + 14
        left, right = max(0, cx - far), min(frame.shape[1], cx + far + 1)
        light = frame[cy - 13 : cy + 14, left:right].max(axis=2).astype(np.int16)
        if light.shape[0] < 27:
            return 0
        rise = light[11:16].max(axis=0) - np.maximum(light[0:6].mean(axis=0), light[21:27].mean(axis=0))
        votes = np.where(rise > 22, 1, np.where(rise < 6, -1, 0))
        both = np.zeros(far + 1, np.int64)
        for half in (votes[cx - left :], votes[: cx - left + 1][::-1]):
            both[: len(half)] += half
        both[:START] = 0
        filled = np.cumsum(both)
        return int(np.argmax(2 * filled - filled[-1]))

    def read(self, frame: np.ndarray) -> PromptReading | None:
        centre = self._centre(frame)
        if centre is None:
            return None
        cx, cy = centre
        rows = frame[cy - 2 : cy + 3].astype(np.int16)
        side = LINE_CX if self.wide else 240
        length = self._length(frame, cx, cy)
        sample = np.concatenate([rows[1:4, cx - 70 : cx - 46].reshape(-1, 3), rows[1:4, cx + 47 : cx + 71].reshape(-1, 3)])
        strong = sample[sample[:, 2] > 145]
        # gold falls off evenly from red to green to blue, red has next to no green
        fall = np.median(strong[:, 2] - strong[:, 1]) if len(strong) else 0.0, np.median(strong[:, 1] - strong[:, 0]) if len(strong) else 0.0
        n = length
        tips = [frame[cy - 1 : cy + 2, cx + s * n - 45 : cx + s * n + 46] for s in (-1, 1)]
        burning = n > START + 12 and min(float((t.min(axis=2) > 200).any(axis=0).mean()) if t.size else 0.0 for t in tips) > 0.25
        return PromptReading(
            colour="red" if fall[0] > 35 and fall[1] < 0.25 * fall[0] else "gold",
            reach=float(np.clip((length - START) / (LINE_HALF - START), 0, 1)),
            burning=bool(burning),
            line_image=frame[cy + 70 : cy + 140, max(0, cx - 470) : cx + 471].copy(),
            title_image=frame[cy - 106 : cy - 24, max(0, cx - side) : cx + side + 1].copy(),
            low=self._line - LINE_Y[0],
        )
