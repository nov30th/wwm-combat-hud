"""Skill slots: ready, cooling down, or not usable. Works on any weapon pair.

Weapon skills are ink drawings on a diamond tile. A usable tile is bright; on
cooldown it is dark with a white number; without the resource it is dark and
has no number. Mystic arts are white drawings straight on the scene.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from . import darkest
from ..layout import DEW_X, DEW_Y, PAGE_DOTS, SLOTS
from .digits import DigitReader, Number

HALF = 60
WEAPON_SLOTS = ("Q", "E", "Z")
MYSTIC_SLOTS = ("1", "2", "3", "4")
# The key label covers the bottom of each mystic drawing.
_MYSTIC_ROWS = {"1": (14, 96), "2": (14, 80), "3": (14, 96), "4": (18, 92)}


@dataclass(frozen=True)
class SlotReading:
    state: str                       # "ready", "cooldown", "blocked" or "unknown"
    number: Number | None = None
    drawing: np.ndarray | None = None
    picture: np.ndarray | None = None


@dataclass(frozen=True)
class SkillsReading:
    visible: bool
    hand: np.ndarray | None = None   # drawing on the swap tile; tells which weapon is held
    slots: dict[str, SlotReading] = field(default_factory=dict)
    page: int | None = None
    dew: float | None = None         # 0..5, only when the green drops are on screen
    sure: bool = True                # the swap tile stands out from what is round it


def drawing_of(patch: np.ndarray) -> np.ndarray:
    grey = cv2.resize(patch[20:100, 20:100], (20, 20), interpolation=cv2.INTER_AREA).astype(np.float32).mean(axis=2).ravel()
    grey -= grey.mean()
    return grey / (np.linalg.norm(grey) + 1e-6)


def _tips(patch: np.ndarray) -> np.ndarray:
    """Brightness of the tile at its bottom, left and right corners, clear of the drawing."""
    corners = patch[92:102, 50:70], patch[55:65, 8:18], patch[55:65, 102:112]
    return np.array([np.median(c.astype(np.float32).mean(axis=2)) for c in corners])


def _stands_out(patch: np.ndarray, tips: np.ndarray) -> bool:
    """A tile is a diamond, darker past its corners. A loading bar or a light menu page is just as bright there."""
    corners = [np.median(patch[y : y + 16, x : x + 16].astype(np.float32).mean(axis=2)) for y in (2, 102) for x in (2, 102)]
    return sum(c <= tips.min() - 25 for c in corners) >= 3


class SlotReader:
    def __init__(self, digits: DigitReader):
        self.digits = digits

    @staticmethod
    def _patch(frame: np.ndarray, name: str) -> np.ndarray:
        x, y = SLOTS[name]
        return frame[y - HALF : y + HALF, x - HALF : x + HALF]

    def _weapon_slot(self, patch: np.ndarray) -> SlotReading:
        number = self.digits.read(patch)
        if number is not None:
            return SlotReading("cooldown", number)
        tips = _tips(patch)
        if tips.min() > 140 and np.ptp(tips) < 70:
            if darkest(patch[30:90, 30:90]).mean() > 205:
                return SlotReading("unknown")      # white flash while the tile changes
            return SlotReading("ready", None, drawing_of(patch), patch.copy())
        if tips.max() < 105:
            return SlotReading("blocked", None, drawing_of(patch))
        return SlotReading("unknown")

    def _mystic_slot(self, patch: np.ndarray, name: str) -> SlotReading:
        number = self.digits.read(patch)
        if number is not None:
            return SlotReading("cooldown", number)
        top, bottom = _MYSTIC_ROWS[name]
        inner = patch[top:bottom, 16:104]
        white = float((darkest(inner) > 225).mean())
        if white > 0.45:
            return SlotReading("unknown")          # bright spell effect behind the slot
        if white > 0.02:
            return SlotReading("ready", None, drawing_of(patch), patch.copy())
        return SlotReading("blocked")

    @staticmethod
    def _dew(frame: np.ndarray) -> float | None:
        total, seen = 0.0, 0
        for x in DEW_X:
            p = frame[DEW_Y - 16 : DEW_Y + 17, x - 10 : x + 11].astype(np.int16)
            green = (p[..., 1] > 95) & (p[..., 1] - p[..., 2] > 35) & (p[..., 1] - p[..., 0] > 8)
            dark = p.max(axis=2) < 60
            fill = float(green.mean())
            # a drop is either green or near black inside its outline
            seen += fill > 0.15 or float(dark.mean()) > 0.35
            total += min(fill / 0.70, 1.0)
        return total if seen >= 4 else None

    def read(self, frame: np.ndarray) -> SkillsReading:
        tab = self._patch(frame, "TAB")
        tips = _tips(tab)
        tint = tab[55:65, 8:18].reshape(-1, 3).mean(axis=0)
        if tips.min() < 120 or np.ptp(tint) > 30:
            return SkillsReading(False)
        slots = {name: self._weapon_slot(self._patch(frame, name)) for name in WEAPON_SLOTS}
        slots |= {name: self._mystic_slot(self._patch(frame, name), name) for name in MYSTIC_SLOTS}
        dots = [float(frame[y - 5 : y + 5, x - 5 : x + 5].mean()) for x, y in PAGE_DOTS]
        page = None if abs(dots[0] - dots[1]) < 40 else int(dots[1] > dots[0])
        return SkillsReading(True, drawing_of(tab), slots, page, self._dew(frame), _stands_out(tab, tips))
