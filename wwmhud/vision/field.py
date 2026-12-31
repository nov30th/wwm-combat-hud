"""Marks the game draws into the scene itself, wherever the player happens to look: dice over heads, and red discs with a
number that goes down. Looked for only while a prompt asks for them. Input: the middle of the screen, half as large as on
a 4K screen."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from . import darkest

DIE = 27, 58                 # size of a die: larger the nearer its owner is; the ones in the round pointers have 24
PIPS = {(0.27, 0.25): 1, (0.73, 0.25): 2, (0.27, 0.5): 4, (0.73, 0.5): 8, (0.27, 0.75): 16, (0.73, 0.75): 32, (0.5, 0.5): 64}
FACES = {64: 1, 1 | 32: 2, 2 | 16: 2, 1 | 64 | 32: 3, 2 | 64 | 16: 3, 1 | 2 | 16 | 32: 4, 1 | 2 | 16 | 32 | 64: 5, 1 | 2 | 4 | 8 | 16 | 32: 6}
_RING = np.array([(round(7.5 * np.cos(a)), round(7.5 * np.sin(a))) for a in np.arange(12) * np.pi / 6]).T
DISC = 20, 46                # size of a red disc
GLYPH = 16, 24
GLYPH_ERROR = 0.14
METRE = 0.72                 # how alike 米 has to be


@dataclass(frozen=True)
class Dice:
    """Dice side by side over one head, from left to right."""

    pips: tuple[int, ...]    # 0 for one that is there but cannot be read
    owner: str               # "me", "other", or "" when no name can be made out under them
    size: int = 0            # of one die


class FieldReader:
    def __init__(self, digits: np.ndarray, labels: str, bead: np.ndarray, metre: np.ndarray):
        self.digits, self.labels = digits.reshape(len(labels), -1).astype(np.float32), labels
        self.bead = bead                             # 算珠, written under its disc
        self.metre = metre                           # 米, behind the distance under every marker of the game

    # ---- dice ------------------------------------------------------------------------------------

    @staticmethod
    def _face(low: np.ndarray, x: int, y: int, w: int, h: int, sure: bool = False) -> int:
        """How many pips a die has; 0 when that cannot be told. A pip is a round hole that shows what is behind the die, with
        white all round it. The letters of a prompt may cover some of the places: those count for nothing, and the rest
        often still leaves only one number. `sure`: it is a die, so with nothing in the corners it is a one, even when
        something covers the middle."""
        die = cv2.resize(low[y : y + h, x : x + w], (48, 48), interpolation=cv2.INTER_AREA if w > 48 else cv2.INTER_LINEAR).astype(np.int16)
        white, holes, blank = float(np.percentile(die[5:43, 5:43], 80)), 0, 0
        for (px, py), bit in PIPS.items():
            cx, cy = round(px * 48), round(py * 48)
            depth = white - float(np.median(die[cy - 2 : cy + 3, cx - 2 : cx + 3]))
            ring = float((die[cy + _RING[1], cx + _RING[0]] > white - 34).mean())
            if depth < 14 and ring > 0.8:
                blank |= bit
            elif depth > 38 and ring > 0.65:
                holes |= bit
        fits = {n for bits, n in FACES.items() if not holes & ~bits and not blank & bits}
        return fits.pop() if len(fits) == 1 and (holes or sure) else 0

    def _beside(self, low: np.ndarray, die: tuple, step: int) -> tuple | None:
        """The next die of a row when its outline is not clean. There has to be a gap before it: a flash has none."""
        x, y, w, h, _ = die
        best = None
        for far in np.arange(1.22, 1.44, 0.03):
            left = round(x + step * far * w)
            if left < 2 or left + w > low.shape[1] - 2:
                continue
            tile = low[y : y + h, left : left + w] > 190
            gap = low[y + 4 : y + h - 4, left + w + 2 : x - 2] if step < 0 else low[y + 4 : y + h - 4, x + w + 2 : left - 2]
            if gap.shape[1] and tile[3:-3, 3:-3].mean() > 0.5 and (gap > 190).mean() < 0.35:
                best = max(best or (0.0, 0), (float(tile.mean()), left))
        return (best[1], y, w, h, self._face(low, best[1], y, w, h, sure=True)) if best else None

    @staticmethod
    def _owner(f: np.ndarray, left: int, right: int, bottom: int) -> str:
        """Whose name stands under the dice: the player's own is orange, those of the others are blue."""
        middle = (left + right) // 2
        under = f[bottom + 3 : bottom + 34, max(0, middle - 70) : middle + 70].astype(np.int16)
        b, g, r = under[..., 0], under[..., 1], under[..., 2]
        orange = int(((r > 135) & (r - b > 65) & (g > 0.52 * r) & (g < 0.9 * r)).sum())
        blue = int(((b > 115) & (b - r > 45)).sum())
        return "" if max(orange, blue) <= 90 else "me" if orange > blue else "other"

    def dice(self, f: np.ndarray) -> list[Dice]:
        low = darkest(f)
        count, _, stats, _ = cv2.connectedComponentsWithStats((low > 205).astype(np.uint8), connectivity=8)
        found = []
        for x, y, w, h, area in stats[1:count].tolist():
            if DIE[0] <= w <= DIE[1] and DIE[0] <= h <= DIE[1] and abs(w - h) <= 0.14 * max(w, h) and area > 0.6 * w * h:
                face = self._face(low, x, y, w, h)
                if face:
                    found.append((x, y, w, h, face))
        rows: list[list] = []
        for die in sorted(found):
            row = next((r for r in rows if abs(r[-1][1] - die[1]) <= 4 and abs(r[-1][2] - die[2]) <= 5 and 1.1 * die[2] < die[0] - r[-1][0] < 1.6 * die[2]), None)
            row.append(die) if row is not None else rows.append([die])
        out = []
        for r in rows:
            for step in (-1, 1):
                while len(r) < 4 and (more := self._beside(low, r[0] if step < 0 else r[-1], step)) is not None:
                    r.insert(0, more) if step < 0 else r.append(more)
            out.append(Dice(tuple(d[4] for d in r), self._owner(f, r[0][0], r[-1][0] + r[-1][2], r[0][1] + r[0][3]), max(d[2] for d in r)))
        return out

    # ---- red discs -------------------------------------------------------------------------------

    def _number(self, disc: np.ndarray) -> int | None:
        """The white number in the middle of a disc. Its size follows that of the disc."""
        size = disc.shape[0]
        big = darkest(cv2.resize(disc, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC))
        count, parts, stats, _ = cv2.connectedComponentsWithStats((big > 150).astype(np.uint8), connectivity=8)
        glyphs = []
        for i, (x, y, w, h, area) in enumerate(stats[1:count].tolist(), 1):
            if not 0.36 * size < h / 3 < 0.68 * size or area < 40 or x < 2 or y < 2 or x + w > big.shape[1] - 2:
                continue
            glyph = cv2.resize((parts[y : y + h, x : x + w] == i).astype(np.float32), GLYPH, interpolation=cv2.INTER_AREA).ravel()
            errors = np.abs(self.digits - glyph).mean(1)
            best = int(errors.argmin())
            if errors[best] > GLYPH_ERROR:
                return None
            glyphs.append((x, x + w, self.labels[best]))
        if not 1 <= len(glyphs) <= 2:
            return None
        glyphs.sort()
        off = (glyphs[0][0] + glyphs[-1][1]) / 2 - big.shape[1] / 2
        return int("".join(g[2] for g in glyphs)) if abs(off) < 0.5 * size else None       # half a number stands beside the middle

    def beads(self, f: np.ndarray) -> list[int]:
        """The numbers on the discs that have 算珠 under them. Other things carry such discs as well."""
        b, g, r = cv2.split(f)
        red = ((cv2.subtract(r, g) > 55) & (cv2.subtract(r, b) > 45) & (r > 110)).astype(np.uint8)
        red = cv2.morphologyEx(red, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        count, _, stats, _ = cv2.connectedComponentsWithStats(red, connectivity=4)
        numbers = []
        for x, y, w, h, area in stats[1:count].tolist():
            if not (DISC[0] <= w <= DISC[1] and DISC[0] <= h <= DISC[1] and abs(w - h) <= 6 and 0.55 * w * h < area < 0.92 * w * h):
                continue
            number = self._number(f[y : y + h, x : x + w])
            if number is not None and self._is_bead(f, x + w // 2, y + h // 2, (w + h) / 2):
                numbers.append(number)
        return numbers

    def _is_bead(self, f: np.ndarray, cx: int, cy: int, size: float) -> bool:
        """The words get smaller with the disc, but not quite as fast."""
        top, left = int(cy + 1.1 * size), int(cx - 1.4 * size)
        area = f[max(0, top) : int(cy + 2.9 * size), max(0, left) : int(cx + 1.4 * size)]
        if area.shape[0] < 20 or area.shape[1] < 36:
            return False
        light = darkest(area)
        best = 0.0
        for scale in (0.8, 0.9, 1.0, 1.12):
            h, w = (round(v * scale * size / 32) for v in self.bead.shape)
            if h < area.shape[0] and w < area.shape[1]:
                best = max(best, float(cv2.matchTemplate(light, cv2.resize(self.bead, (w, h), interpolation=cv2.INTER_AREA), cv2.TM_CCOEFF_NORMED).max()))
        return best > 0.5

    # ---- markers ---------------------------------------------------------------------------------

    def markers(self, f: np.ndarray, left: int, top: int, right: int, bottom: int) -> int:
        """How many of the game's markers lie in this part of the picture. Whatever they show, a plank, a coffin or where to
        deliver, their distance stands under them, always in the same size. 米 is its last letter; 未 looks much the same, but
        other words go on after it."""
        area = darkest(f[top + 48 : bottom + 60, left : right + 48])
        scores = cv2.matchTemplate(area[:, : right + 30 - left], self.metre, cv2.TM_CCOEFF_NORMED)
        found = 0
        for _ in range(4):
            _, best, _, (x, y) = cv2.minMaxLoc(scores)
            if best < METRE:
                break
            found += bool(area[y + 8 : y + 13, x + 8 : x + 13].mean() > 100 and (area[y + 2 : y + 19, x + 23 : x + 37] > 170).mean() < 0.12)
            scores[max(0, y - 10) : y + 11, max(0, x - 10) : x + 11] = 0
        return found
