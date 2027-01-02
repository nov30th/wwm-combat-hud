"""Cooldown numbers.

The game draws them in one fixed font, pure white, always the same size, so a
glyph is recognised by comparing it with ten templates mined from real frames.
The number is rounded DOWN by the game, and shows one decimal below 1 second.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from . import darkest
GLYPH_W, GLYPH_H = 16, 24
WHITE = 200
MAX_GLYPH_ERROR = 0.13


@dataclass(frozen=True)
class Number:
    value: float
    decimal: bool

    @property
    def low(self) -> float:
        """Smallest remaining time this display can mean."""
        return self.value

    @property
    def high(self) -> float:
        """Largest remaining time this display can mean (exclusive)."""
        return self.value + (0.1 if self.decimal else 1.0)


class DigitReader:
    def __init__(self, templates: np.ndarray, labels: str):
        self.templates = templates.reshape(len(labels), -1).astype(np.float32)
        self.labels = labels

    def _classify(self, mask: np.ndarray) -> str | None:
        glyph = cv2.resize(mask.astype(np.float32), (GLYPH_W, GLYPH_H), interpolation=cv2.INTER_AREA).ravel()
        errors = np.abs(self.templates - glyph).mean(1)
        best = int(errors.argmin())
        return self.labels[best] if errors[best] < MAX_GLYPH_ERROR else None

    def read(self, patch: np.ndarray, soft: bool = False) -> Number | None:
        """Read the number centred in a 120x120 slot patch (4K scale), or None. `soft` is for a picture that came as a video,
        where the letters are no longer pure white."""
        dark = darkest(patch)
        limit = WHITE
        if soft:
            limit = 0.7 * float(dark[36:84, 24:96].max())
            if limit < 110:
                return None
        white = (dark > limit).astype(np.uint8)
        count, labels, stats, _ = cv2.connectedComponentsWithStats(white, connectivity=8)
        glyphs: list[tuple[int, int, int, str]] = []
        dots: list[int] = []
        for i in range(1, count):
            x, y, w, h, area = (int(v) for v in stats[i])
            middle = y + h / 2
            if 38 <= h <= 46 and 10 <= w <= 36 and area > 150 and 40 < middle < 78:
                char = self._classify(labels[y : y + h, x : x + w] == i)
                if char is not None:
                    glyphs.append((x, x + w, y, char))
            elif 4 <= w <= 9 and 5 <= h <= 11 and 25 <= area <= 70 and 62 < middle < 88:
                dots.append(x)
        glyphs.sort()
        if len(glyphs) == 1:
            left, right, _, char = glyphs[0]
            # one digit is centred; an off-centre one is half of a number whose other half was lost
            return Number(float(char), False) if abs((left + right) / 2 - 60) <= 9 else None
        if len(glyphs) != 2:
            return None
        (_, right_a, top_a, a), (left_b, _, top_b, b) = glyphs
        gap = left_b - right_a
        if abs(top_a - top_b) > 3 or gap > 32:
            return None
        # "10" has a gap of 8, "1.0" one of 23: spacing settles it, the dot only confirms
        if gap >= 15 and any(right_a - 8 <= x <= left_b + 8 for x in dots):
            return Number(float(f"{a}.{b}"), True)
        if gap >= 21 or a == "0":
            return None
        return Number(float(a + b), False)
