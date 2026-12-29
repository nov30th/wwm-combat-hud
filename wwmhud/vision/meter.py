"""The panel at the upper right that ranks the party by damage or healing. The player turns its pages with K.

Its rows are sorted, so reading the names from top to bottom gives the ranking. Names longer than four letters
are cut off there after the third."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from . import darkest

TITLE = (30, 10)                    # where the title stands inside the region
ROWS = (145, 232, 320, 407, 494)    # middle of each row
SWAY = 6


@dataclass(frozen=True)
class MeterReading:
    title: np.ndarray               # says which page this is
    names: list[np.ndarray]         # first place first


class MeterReader:
    def __init__(self, title: np.ndarray):
        self.title = title.astype(np.float32)
        # the icon, 总量 and the arrow; the two characters before them change from page to page
        self.mask = np.zeros_like(self.title)
        for a, b in ((5, 60), (200, 335), (405, 475)):
            self.mask[:, a:b] = 1

    def read(self, frame: np.ndarray) -> MeterReading | None:
        h, w = self.title.shape
        y0, x0 = TITLE[0] - SWAY, TITLE[1] - SWAY
        area = cv2.cvtColor(frame[y0 : y0 + h + 2 * SWAY, x0 : x0 + w + 2 * SWAY], cv2.COLOR_BGR2GRAY).astype(np.float32)
        scores = np.nan_to_num(cv2.matchTemplate(area, self.title, cv2.TM_CCOEFF_NORMED, mask=self.mask), nan=-1.0, posinf=-1.0, neginf=-1.0)
        _, best, _, (dx, dy) = cv2.minMaxLoc(scores)
        if best < 0.7:
            return None
        dx, dy = dx - SWAY, dy - SWAY
        names = []
        for y in ROWS:
            name = frame[y + dy - 30 : y + dy + 24, 26 + dx : 262 + dx]
            if (darkest(name) > 165).sum() < 60:
                break                                # fewer players than rows
            names.append(name.copy())
        return MeterReading(frame[TITLE[0] + dy : TITLE[0] + dy + h, 110 + dx : 340 + dx].copy(), names)
