"""The boss bars: health, and the stamina bar under it (气). An empty stamina bar glows orange while the boss is exhausted.

Red things in the scenery are everywhere, so the bar is first found by what no scenery has: the diamond with the
boss's level left of it, or a red block with exactly the edges of the bar. Everything is read from that place."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

BAR_WIDTH = 1366
LEFT, MIDDLE = range(116, 143), range(100, 120)     # where the bar starts and its middle row; it sways with the camera
SURE = 0.75                                         # real bars reach 0.94 and more, scenery stays below 0.5
EMPTY = 8                                           # an empty stamina bar still shows its mark, 4 to 7 pixels wide
EMBLEM = slice(644, 728)                            # 天禄 wears a round badge over the middle of both bars


@dataclass(frozen=True)
class BossReading:
    health: float | None    # None while something else is drawn in its place: ropes or a golden shield
    stamina: float | None   # None when it cannot be known
    exhausted: bool
    locked: bool = False    # wrapped in ropes: the boss cannot be hurt just now
    hits: int = 0           # of the thrown umbrella, up to ten: each makes the break 0.2 s longer


class BossReader:
    def __init__(self, diamond: np.ndarray, clock: np.ndarray | None = None, numbers: np.ndarray | None = None):
        self.diamond = diamond.astype(np.float32)
        self.clock, self.numbers = clock, numbers    # the golden clock among the boss's icons, and 2 to 10 under it
        rows, columns = np.mgrid[0 : diamond.shape[0], 0 : diamond.shape[1]]
        out = np.abs(rows - 43)
        # only its upper and lower corner: the number in the middle differs from boss to boss
        self.corners = ((out > 17) & (out + np.abs(columns - 43) < 42)).astype(np.float32)

    def _by_diamond(self, frame: np.ndarray) -> tuple[float, int, int]:
        h, w = self.diamond.shape
        top, left = MIDDLE[0] - 26, LEFT[0] - 90
        area = cv2.cvtColor(frame[top : MIDDLE[-1] - 26 + h, left : LEFT[-1] - 90 + w], cv2.COLOR_BGR2GRAY).astype(np.float32)
        scores = cv2.matchTemplate(area, self.diamond, cv2.TM_CCOEFF_NORMED, mask=self.corners)
        _, best, _, (x, y) = cv2.minMaxLoc(np.nan_to_num(scores, nan=-1.0, posinf=-1.0, neginf=-1.0))
        return best, LEFT[0] + x, MIDDLE[0] + y

    @staticmethod
    def _by_edges(frame: np.ndarray) -> tuple[float, int, int]:
        """Red inside, and nothing red above, below and left of it."""
        top, left = MIDDLE[0] - 14, LEFT[0] - 8
        sums = cv2.integral(_red(frame[top : MIDDLE[-1] + 15, left : LEFT[-1] + 24].astype(np.int16)).astype(np.uint8))
        y, x = np.array(MIDDLE)[:, None] - top, np.array(LEFT)[None, :] - left

        def share(y0: int, y1: int, x0: int, x1: int) -> np.ndarray:
            return (sums[y + y1, x + x1] - sums[y + y0, x + x1] - sums[y + y1, x + x0] + sums[y + y0, x + x0]) / ((y1 - y0) * (x1 - x0))

        scores = share(-7, 8, 3, 23) - share(-14, -11, 3, 23) - share(12, 14, 3, 23) - share(-7, 8, -8, -2)
        row, column = np.unravel_index(int(scores.argmax()), scores.shape)
        return float(scores[row, column]), LEFT[column], MIDDLE[row]

    def _hits(self, frame: np.ndarray, x0: int, y: int) -> int:
        if self.clock is None:
            return 0
        icons = cv2.cvtColor(frame[y + 56 : y + 156, x0 : x0 + 800], cv2.COLOR_BGR2GRAY)
        _, score, _, (x, row) = cv2.minMaxLoc(cv2.matchTemplate(icons[:62, :738], self.clock, cv2.TM_CCOEFF_NORMED))
        h, w = self.numbers.shape[1:]
        patch = icons[row + 38 : row + 38 + h, max(0, x - 12) : max(0, x - 12) + w]
        if score < 0.75 or patch.shape != (h, w):
            return 0
        white = (patch > 165).astype(np.float32)
        errors = np.abs(self.numbers - white).mean(axis=(1, 2))
        if white.mean() < 0.135 or errors.min() > 0.12:
            return 1                                 # the first hit has no number
        return int(errors.argmin()) + 2

    def read(self, frame: np.ndarray) -> BossReading | None:
        score, x0, y = self._by_diamond(frame)
        if score < SURE:
            score, x0, y = self._by_edges(frame)
            if score < SURE:
                return None

        def rows(first: int, last: int) -> np.ndarray:
            return frame[y + first : y + last, x0 : x0 + BAR_WIDTH].astype(np.int16)

        locked = all(_rope(rows(*edge)).any(axis=0).mean() > 0.6 for edge in ((-19, -13), (32, 40)))
        shield = _gold(rows(-6, 7)).mean() > 0.08                  # it shrinks towards the middle
        health = None
        if not locked and not shield:
            row = _under_badge(_red(rows(-3, 4)).mean(axis=0) > 0.5)
            # some bosses have two bars side by side, and one of them empties towards the left
            health = min(1.0, (_length(row, 12) or int(row.sum())) / BAR_WIDTH)

        bar = rows(24, 33)
        # orange, not the pink of the ropes: green clearly above blue. It pulses, so the limits are low.
        glow = bar[:, 40:260]
        warm = (glow[..., 1] - glow[..., 0] >= 12) & (glow[..., 2] - glow[..., 1] >= 20) & (glow[..., 2] > 85)
        cool = (bar.min(axis=2) > 95) & (bar[..., 0] >= bar[..., 2] - 12)
        n = _length(_under_badge(cool.mean(axis=0) > 0.5), 10)
        # with one or two percent left, or hardly any health, the empty track glows the same way
        exhausted = not locked and bool(warm.any(axis=0).mean() > 0.70) and n <= EMPTY
        stamina = None if locked else 0.0 if exhausted else min(1.0, n / BAR_WIDTH)
        return BossReading(health, stamina, exhausted, locked, self._hits(frame, x0, y) if exhausted else 0)


def _red(f: np.ndarray) -> np.ndarray:
    b, g, r = f[..., 0], f[..., 1], f[..., 2]
    return (r > 165) & (g < 125) & (b < 130) & (r - g > 75)


def _rope(f: np.ndarray) -> np.ndarray:
    b, g, r = f[..., 0], f[..., 1], f[..., 2]
    return (r > 175) & (g > 85) & (np.abs(g - b) < 24) & (r - g > 55)


def _gold(f: np.ndarray) -> np.ndarray:
    b, g, r = f[..., 0], f[..., 1], f[..., 2]
    return (r > 200) & (g > 180) & (b > 130) & (r - b > 25)


def _under_badge(on: np.ndarray) -> np.ndarray:
    """A bar that goes on behind the badge is full under it as well."""
    if on[EMBLEM.stop : EMBLEM.stop + 12].mean() > 0.7 and on[EMBLEM.start - 12 : EMBLEM.start].mean() > 0.7:
        on[EMBLEM] = True
    return on


def _length(on: np.ndarray, bridge: int) -> int:
    """How far it reaches from the left; short interruptions do not count."""
    n = gap = 0
    for lit in on:
        if lit:
            n += 1 + gap
            gap = 0
        else:
            gap += 1
            if gap > bridge:
                break
    return n
