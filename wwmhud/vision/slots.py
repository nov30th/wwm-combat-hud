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
from ..layout import DEW_X, DEW_Y, LABELS, PAGE_DOTS, ROW, ROW_KEYS, ROW_SIZE, SLOTS, WHEEL_STEP
from .digits import DigitReader, Number

HALF = 60
ROOM = 3                         # see emblems_near
SWAP = 12                        # pictures; a swap of weapons takes 8 of them at most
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
    again: bool = False              # drawn in red: the game itself says that it can be pressed once more


@dataclass(frozen=True)
class SkillsReading:
    visible: bool
    hand: np.ndarray | None = None   # weapon on the swap tile, the one that is not held; tells the two apart
    slots: dict[str, SlotReading] = field(default_factory=dict)
    page: int | None = None
    dew: float | None = None         # 0..5, only when the green drops are on screen
    sure: bool = True                # the swap tile stands out from what is round it
    tab: np.ndarray | None = None    # that tile with some room on each side, for emblems_near
    first_page: dict[str, SlotReading] = field(default_factory=dict)     # mystic arts, when both pages are on the screen
    labels: dict[str, np.ndarray] = field(default_factory=dict)          # the plates with the keys; "<" marks the first page


def drawing_of(patch: np.ndarray) -> np.ndarray:
    grey = cv2.resize(patch[20:100, 20:100], (20, 20), interpolation=cv2.INTER_AREA).astype(np.float32).mean(axis=2).ravel()
    grey -= grey.mean()
    return grey / (np.linalg.norm(grey) + 1e-6)


def emblem_of(patch: np.ndarray) -> np.ndarray:
    """The weapon on the swap tile without the two arrows round it. Those are the same for every weapon, and with them a
    spear, a sword and a closed umbrella look alike (0.88 to 0.93). Without them the same weapon stays above 0.97 in 4K
    and in 1080p, and two different ones stay below 0.86."""
    grey = cv2.resize(patch[28:92, 40:80], (20, 20), interpolation=cv2.INTER_AREA).astype(np.float32).mean(axis=2).ravel()
    grey -= grey.mean()
    return grey / (np.linalg.norm(grey) + 1e-6)


def emblems_near(tile: np.ndarray) -> list[np.ndarray]:
    """The same with the tile up to three pixels elsewhere. On some screens (1440x900, 1360x768) the HUD starts between two
    pixels, and then the weapon is only 0.85 to 0.91 like its picture from another screen; shifted to fit it is 0.95."""
    places = range(2 * ROOM + 1)
    return [emblem_of(tile[y : y + 2 * HALF, x : x + 2 * HALF]) for y in places for x in places]


def _dissolving(patch: np.ndarray) -> bool:
    """While weapons are swapped a tile turns to coarse grain for a quarter of a second, and what it shows means nothing.
    The rim of a tile is smooth otherwise, except where a stroke of the drawing ends there, so most of the rim has to be coarse:
    7 to 9 in 4K and 4 in 1080p, against 2 at most."""
    grain = np.abs(cv2.Laplacian(cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY), cv2.CV_32F))
    return float(np.percentile(np.median(grain.ravel()[_RIM], axis=1), 30)) > 2.8


def _in_red(patch: np.ndarray) -> bool:
    """Is the drawing on a bright tile red instead of black? Red minus green is 63 to 73 then, and 7 at most otherwise."""
    middle = patch[29:91, 29:91].astype(np.float32)
    light = middle.mean(axis=2)
    ink = light < np.percentile(light, 90) - 70
    return bool(ink.sum() >= 40 and np.median((middle[..., 2] - middle[..., 1])[ink]) > 35)


def _tips(patch: np.ndarray) -> np.ndarray:
    """Brightness of the tile at its bottom, left and right corners, clear of the drawing."""
    corners = patch[92:102, 50:70], patch[55:65, 8:18], patch[55:65, 102:112]
    return np.array([np.median(c.astype(np.float32).mean(axis=2)) for c in corners])


_Y, _X = np.mgrid[0 : 2 * HALF, 0 : 2 * HALF] - (HALF - 0.5)
_TILE = np.abs(_Y) + np.abs(_X) < 82                         # all of it
# the tile without its rim and without the count of charges at its top; every other row and column will do
_INSIDE = np.flatnonzero((np.abs(_Y) + np.abs(_X) < 70) & (_Y > -32) & (np.mgrid[0 : 2 * HALF, 0 : 2 * HALF] % 2 == 0).all(axis=0))


def _rim() -> np.ndarray:
    """Places near the rim, a row of them for each twelfth of it but the top."""
    far, turn = np.abs(_Y) + np.abs(_X), np.floor((np.arctan2(_Y, _X) + np.pi) / (np.pi / 6)).astype(int) % 12
    parts = [np.flatnonzero((far > 52) & (far < 70) & (_Y > -32) & (turn == k)) for k in range(12)]
    parts = [q for q in parts if len(q) > 60]
    n = min(map(len, parts))
    return np.stack([q[np.linspace(0, len(q) - 1, n).astype(int)] for q in parts])


_RIM = _rim()


def _paper(patch: np.ndarray) -> tuple[float, bool, float]:
    """The tile between the strokes, wherever those lie: how light it is, whether it is pink, and how much of it is pure white
    ink. A tile that can be pressed has 166 or more, one that cannot 105 at most (20 000 pictures of thirteen styles)."""
    inside = patch.reshape(-1, 3)[_INSIDE].astype(np.float32)
    light = inside.mean(axis=1)
    order = np.argsort(light)
    level, paper = float(light[order[int(0.70 * len(order))]]), inside[order[int(0.55 * len(order)) :]]
    b, g, r = np.median(paper, axis=0)
    return level, bool(r - g > 30 and b > g - 4), float((inside.min(axis=1) > 190).mean())


def _stands_out(patch: np.ndarray, tips: np.ndarray) -> bool:
    """A tile is a diamond, darker past its corners. A loading bar or a light menu page is just as bright there."""
    corners = [np.median(patch[y : y + 16, x : x + 16].astype(np.float32).mean(axis=2)) for y in (2, 102) for x in (2, 102)]
    return sum(c <= tips.min() - 25 for c in corners) >= 3


def _is_grey(tab: np.ndarray, tips: np.ndarray) -> bool:
    """The tile for swapping is always there and always light grey."""
    return bool(tips.min() >= 120 and np.ptp(tab[55:65, 8:18].reshape(-1, 3).mean(axis=0)) <= 30)


def _is_swap_tile(tab: np.ndarray) -> bool:
    tips = _tips(tab)
    return _is_grey(tab, tips) and _stands_out(tab, tips)


class SlotReader:
    def __init__(self, digits: DigitReader):
        self.digits = digits
        self.step = 1                    # what a picture counts below; more when the player has chosen fewer a second
        self._both = 0                   # pictures in favour of both pages being on the screen
        self._grain: dict[str, int] = {}     # for how many pictures a tile has been coarse
        self._row, self.in_row = 0, False    # pictures in favour of the skills standing in a row, and whether that is believed

    @staticmethod
    def _patch(frame: np.ndarray, name: str, left: int = 0) -> np.ndarray:
        x, y = SLOTS[name]
        return frame[y - HALF : y + HALF, x - left - HALF : x - left + HALF]

    @staticmethod
    def _label(frame: np.ndarray, name: str, left: int = 0) -> np.ndarray:
        x, y = LABELS[name]
        return frame[y - 24 : y + 24, max(0, x - left - 36) : x - left + 36]

    @staticmethod
    def _small(frame: np.ndarray, name: str) -> np.ndarray:
        """A tile of the row, as large as one of the cross."""
        x, y = ROW[name]
        place = np.float32([[ROW_SIZE, 0, x - HALF * ROW_SIZE], [0, ROW_SIZE, y - HALF * ROW_SIZE]])
        return cv2.warpAffine(frame, place, (2 * HALF, 2 * HALF), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)

    def _as_cross(self, frame: np.ndarray) -> np.ndarray:
        """The row put where the cross would be, so that one way of reading does for both."""
        out = frame.copy()
        for name in WEAPON_SLOTS:
            self._patch(out, name)[:] = 30
        for name in ROW:
            self._patch(out, name)[_TILE] = self._small(frame, name)[_TILE]
            if name in LABELS:
                x, y = ROW[name][0], ROW_KEYS
                self._label(out, name)[:] = frame[y - 24 : y + 24, x - 36 : x + 36]
        return out

    def _stands_in_row(self, frame: np.ndarray) -> bool:
        """A setting nobody changes in a fight, so it takes a second of the row and no cross to believe in it. While the cross is
        there nothing else is looked at."""
        if _is_swap_tile(self._patch(frame, "TAB")):
            self._row = max(self._row - 3 * self.step, 0)
        elif _is_swap_tile(self._small(frame, "TAB")):
            self._row = min(self._row + self.step, 60)
        if self._row >= 30 or self._row == 0:
            self.in_row = self._row >= 30
        return self.in_row

    def _two_wheels(self, frame: np.ndarray) -> bool:
        """Are both pages of mystic arts on the screen? Then four more keys stand left of the usual ones, white letters on
        nearly black plates. Scenery passes for one plate in seventeen, for three at once hardly ever, and never for long.
        Spells may cover the plates, so it takes seconds of nothing there to change this."""
        written = 0
        for name in MYSTIC_SLOTS:
            x, y = LABELS[name][0] - WHEEL_STEP, LABELS[name][1]
            plate = darkest(frame[y - 15 : y + 16, x - 13 : x + 14])
            rim = float(np.median(np.concatenate([plate[:3].ravel(), plate[-3:].ravel()])))
            written += rim < 62 and 0.05 < float((plate > 180).mean()) < 0.5
        if written >= 3:
            self._both = min(self._both + self.step, 100)
        elif written <= 1:
            self._both = max(self._both - self.step, 0)
        return self._both >= 12

    def _weapon_slot(self, patch: np.ndarray, name: str) -> SlotReading:
        number, (level, pink, white) = self.digits.read(patch), _paper(patch)
        if number is None and level < 115:
            number = self.digits.read(patch, soft=True)
        coarse = number is None and level > 115 and _dissolving(patch)
        self._grain[name] = self._grain.get(name, 0) + self.step if coarse else 0
        if number is not None:
            return SlotReading("cooldown", number)
        if 0 < self._grain[name] <= SWAP:            # for longer: then the graphics card sharpens the whole picture
            return SlotReading("unknown")
        if pink and level < 165:                     # the tile of an open window: it flashes nearly white when it is time
            return SlotReading("blocked", None, drawing_of(patch))
        red = not pink and level > 115 and _in_red(patch)
        if level > 150 or red:                       # the tile of a second press is a little darker at times
            if darkest(patch[30:90, 30:90]).mean() > 205:
                return SlotReading("unknown")      # white flash while the tile changes
            return SlotReading("ready", None, drawing_of(patch), patch.copy(), pink or red)
        if level < 115 and white < 0.02:
            return SlotReading("blocked", None, drawing_of(patch))
        return SlotReading("unknown")                # a number that cannot be read, or the tile is just changing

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
            picture = patch.copy()
            picture[bottom:] = 0                     # the key is written there
            return SlotReading("ready", None, drawing_of(patch), picture)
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
        if self._stands_in_row(frame):
            frame = self._as_cross(frame)
        tab = self._patch(frame, "TAB")
        tips = _tips(tab)
        if not _is_grey(tab, tips):
            return SkillsReading(False)
        slots = {name: self._weapon_slot(self._patch(frame, name), name) for name in WEAPON_SLOTS}
        slots |= {name: self._mystic_slot(self._patch(frame, name), name) for name in MYSTIC_SLOTS}
        dots = [float(frame[y - 5 : y + 5, x - 5 : x + 5].mean()) for x, y in PAGE_DOTS]
        page = None if abs(dots[0] - dots[1]) < 40 else int(dots[1] > dots[0])
        labels = {name: self._label(frame, name) for name in LABELS}
        first, sure = {}, _stands_out(tab, tips)
        if self._two_wheels(frame) if sure else self._both >= 12:            # a loading screen says nothing about the wheels
            first = {name: self._mystic_slot(self._patch(frame, name, WHEEL_STEP), name) for name in MYSTIC_SLOTS}
            labels |= {"<" + name: self._label(frame, name, WHEEL_STEP) for name in MYSTIC_SLOTS}
        x, y = SLOTS["TAB"]
        tile = frame[y - HALF - ROOM : y + HALF + ROOM, x - HALF - ROOM : x + HALF + ROOM]
        return SkillsReading(True, emblem_of(tab), slots, page, self._dew(frame), sure, tile, first, labels)
