"""The buff row: which icons are up, how much of each is left, and how many stacks.

The game shows no seconds. It darkens each icon to half brightness, counter-
clockwise from 12 o'clock, so the lit share clockwise from 12 is the share of
time left. Every icon sits on one of three plates (blue buff, red debuff, gold
item) whose brightness is known, so the sweep is read against the plate and
works on icons nobody has catalogued.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from . import darkest
from ..layout import BUFF_CENTRE_X, BUFF_HALF_PITCH

ICON_W, ICON_H = 50, 74
TOP_NORMAL = 90      # first row of a normal icon's crop inside BUFFS
TOP_DEBUFF = 108     # debuffs point down and hang lower
# Calibrated on buffs of known length (12, 20, 30 s): with these the sweep moves evenly.
PIVOT_X, PIVOT_Y = 24.5, 135.5
SWEEP_ASPECT = 1.6
WHITE_STACK = 200


@dataclass(frozen=True)
class BuffReading:
    shape: np.ndarray       # identity of the artwork, independent of the sweep
    left: float             # share of the duration left, 0..1
    mismatch: float         # share of pixels that disagree with the sweep; high = covered or fading
    stacks: int | None
    plate: str              # "blue", "gold" or "red"
    x: int                  # centre column inside BUFFS
    picture: np.ndarray     # 50x74 BGR with the sweep removed


def _angles(top: int) -> np.ndarray:
    yy, xx = np.mgrid[0:ICON_H, 0:ICON_W].astype(np.float32)
    turn = np.arctan2((xx - PIVOT_X) * SWEEP_ASPECT, -(yy - (PIVOT_Y - top)))
    return np.mod(turn, 2 * np.pi) / (2 * np.pi)


_USABLE = np.zeros((ICON_H, ICON_W), bool)
_USABLE[7:66, 3:47] = True
_NUMBER = np.zeros_like(_USABLE)
_NUMBER[52:, 9:41] = True    # where the stack number covers the icon


def _gold_mask(frame: np.ndarray) -> np.ndarray:
    f = frame.astype(np.int16)
    b, g, r = f[..., 0], f[..., 1], f[..., 2]
    return (r > 150) & (g > 110) & (r - b > 45) & (r - g > 8) & (r - g < 75) & (g > b)


def _tint(crop: np.ndarray) -> np.ndarray:
    f = crop.astype(np.float32)
    return (f[..., 0] - f[..., 2]) / (f.sum(axis=2) + 1)


def shape_of(crop: np.ndarray) -> np.ndarray:
    """Artwork is neutral white on a tinted plate, and the tint share is the same lit or dark: the sweep drops out."""
    tint = np.clip(np.abs(_tint(crop)) / 0.09, 0, 1.3)
    tint = cv2.GaussianBlur(tint, (0, 0), 1.0)[4:56, 3:47]
    v = cv2.resize(tint, (22, 26), interpolation=cv2.INTER_AREA).ravel()
    v = v - v.mean()
    return v / (np.linalg.norm(v) + 1e-6)


class _Sweep:
    """Pixels ordered by angle for one icon height, so the best edge is found with two running sums."""

    def __init__(self, top: int, numbered: bool):
        self.angles = _angles(top)
        use = _USABLE & ~_NUMBER if numbered else _USABLE
        self.order = np.flatnonzero(use)[np.argsort(self.angles[use])]
        self.sorted = np.append(self.angles.ravel()[self.order], 1.0)

    def fit(self, lit: np.ndarray, dark: np.ndarray) -> tuple[float, float]:
        lit_o = lit.ravel()[self.order]
        dark_o = dark.ravel()[self.order]
        used = int(lit_o.sum() + dark_o.sum())
        if used < 200:
            return 1.0, 1.0
        dark_before = np.concatenate([[0], np.cumsum(dark_o)])
        lit_before = np.concatenate([[0], np.cumsum(lit_o)])
        cost = dark_before + lit_before[-1] - lit_before
        first = int(cost.argmin())
        last = len(cost) - 1 - int(cost[::-1].argmin())
        return float((self.sorted[first] + self.sorted[last]) / 2), float(cost[first] / used)


class BuffReader:
    def __init__(self, plates: dict[str, np.ndarray], stack_font: np.ndarray, stack_labels: str):
        self.plates = {k: np.maximum(v.astype(np.float32).mean(axis=2), 1) for k, v in plates.items()}
        self.font = stack_font.reshape(len(stack_labels), -1).astype(np.float32)
        self.font_labels = stack_labels
        self.sweeps = {(top, numbered): _Sweep(top, numbered) for top in (TOP_NORMAL, TOP_DEBUFF) for numbered in (False, True)}

    def _evidence(self, crop: np.ndarray, plate: str) -> tuple[np.ndarray, np.ndarray]:
        tint = _tint(crop)
        light = crop.astype(np.float32).mean(axis=2)
        ratio = light / self.plates[plate]
        on_plate = tint > 0.05 if plate == "blue" else tint < -0.09
        artwork = (np.abs(tint) < 0.02) & (light > 85)
        lit = (on_plate & (ratio > 0.80) & (ratio < 1.25)) | (artwork & (light > 185))
        dark = (on_plate & (ratio > 0.38) & (ratio < 0.62)) | (artwork & (light < 140))
        return lit, dark

    def _is_plate(self, frame: np.ndarray, c: float) -> bool:
        x = round(c)
        crop = frame[TOP_NORMAL : TOP_NORMAL + ICON_H, x - 25 : x + 25]
        if x < 25 or crop.shape[:2] != (ICON_H, ICON_W):
            return False
        lit, dark = self._evidence(crop, "blue")
        return bool((lit | dark)[_USABLE & ~_NUMBER].mean() > 0.80)

    def positions(self, frame: np.ndarray, gold: np.ndarray) -> list[float]:
        """Icon centres. Icons touch and the row is centred on the screen, so the leftmost one gives them all."""
        found: list[int] = []
        for k in range(-11, 12):
            c = BUFF_CENTRE_X + BUFF_HALF_PITCH * k
            left, right = round(c - 27), round(c + 27)
            if left < 3 or right > gold.shape[1] - 4:
                continue
            if min(gold[118:160, x - 2 : x + 3].any(axis=1).mean() for x in (left, right)) > 0.62:
                found.append(k)
        row = max(([k for k in found if (k - parity) % 2 == 0] for parity in (0, 1)), key=len)
        if not row:
            return []
        reach = max(-min(row), max(row))            # icons without a frame can hide either end
        # borderless icons can sit at both ends
        while reach < 10 and all(self._is_plate(frame, BUFF_CENTRE_X + BUFF_HALF_PITCH * k) for k in (-(reach + 2), reach + 2)):
            reach += 2
        return [BUFF_CENTRE_X + BUFF_HALF_PITCH * k for k in range(-reach, reach + 1, 2)]

    def _stacks(self, frame: np.ndarray, x: int) -> int | None:
        patch = frame[146:206, max(0, x - 26) : x + 27]
        white = (darkest(patch) > WHITE_STACK).astype(np.uint8)
        count, labels, stats, _ = cv2.connectedComponentsWithStats(white, connectivity=8)
        best: tuple[float, int] | None = None
        for i in range(1, count):
            gx, gy, w, h, area = (int(v) for v in stats[i])
            if not (36 <= h <= 42 and 8 <= w <= 30 and area > 90 and 4 <= gy <= 13):
                continue
            glyph = (labels[gy : gy + h, gx : gx + w] == i).astype(np.float32)
            glyph = cv2.resize(glyph, (16, 24), interpolation=cv2.INTER_AREA).ravel()
            errors = np.abs(self.font - glyph).mean(1)
            j = int(errors.argmin())
            if errors[j] < 0.13 and (best is None or errors[j] < best[0]):
                best = (float(errors[j]), int(self.font_labels[j]))
        return best[1] if best else None

    def read(self, frame: np.ndarray) -> list[BuffReading]:
        gold = np.zeros(frame.shape[:2], bool)
        gold[80:166] = _gold_mask(frame[80:166])
        out: list[BuffReading] = []
        for c in self.positions(frame, gold):
            x = round(c)
            flat_top = gold[100:108, x - 18 : x + 19].any(axis=0).mean() > 0.8
            nothing_above = gold[84:98, x - 18 : x + 19].any(axis=0).mean() < 0.5
            hangs = bool(flat_top and nothing_above)
            top = TOP_DEBUFF if hangs else TOP_NORMAL
            crop = frame[top : top + ICON_H, x - 25 : x + 25]
            if crop.shape[:2] != (ICON_H, ICON_W):
                continue
            if hangs:
                plate = "red"
            else:
                plate = "blue" if np.median(_tint(crop)[12:28, 6:44]) > 0 else "gold"
            stacks = self._stacks(frame, x)
            sweep = self.sweeps[top, stacks is not None]
            left, mismatch = sweep.fit(*self._evidence(crop, plate))
            if plate == "gold" and mismatch > 0.12:
                # a red debuff without a frame: red plates have no more green than blue
                middle = np.median(frame[TOP_DEBUFF + 12 : TOP_DEBUFF + 28, x - 19 : x + 19].reshape(-1, 3).astype(np.float32), axis=0)
                if middle[2] > 40 and (middle[1] - middle[0]) / middle[2] < 0.15:
                    other = frame[TOP_DEBUFF : TOP_DEBUFF + ICON_H, x - 25 : x + 25]
                    if other.shape[:2] == (ICON_H, ICON_W):
                        again = self.sweeps[TOP_DEBUFF, stacks is not None]
                        left2, mismatch2 = again.fit(*self._evidence(other, "red"))
                        if mismatch2 < mismatch:
                            crop, plate, sweep, left, mismatch = other, "red", again, left2, mismatch2
            picture = crop.astype(np.float32)
            picture[sweep.angles > left] *= 2
            out.append(
                BuffReading(shape_of(crop), left, mismatch, stacks, plate, x, np.clip(picture, 0, 255).astype(np.uint8))
            )
        return out
