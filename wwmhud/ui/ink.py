"""Words, paper and ink for the settings window. Everything is made for one size: `k` real pixels for one logical pixel."""

from __future__ import annotations

import math
from functools import lru_cache
from pathlib import Path
from typing import Callable

import cv2
import numpy as np
from numpy.random import default_rng             # loaded at the start and not when the window opens
from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QFont, QFontDatabase, QFontMetricsF, QImage, QPainter, QPainterPath, QPen, QPixmap, QPolygonF

NIGHT = (21, 19, 18)                                    # the ink the picture drowns in, BGR
GOLD, CREAM, PALE, DIM = QColor("#ffd27a"), QColor("#f6f2e6"), QColor("#d9d6cd"), QColor("#a8a59d")          # chosen; names; words; what is off
INK, RED, GREEN = QColor("#1b1b1b"), QColor("#ff5a30"), QColor("#a9f5d3")
WHITE, BLACK = QColor(255, 255, 255), QColor(0, 0, 0)
# the brush pictures in tiles.png, row by row; drawn by tools/settings_ink.py
PICTURES = ("overlay", "call", "woman", "man", "bell", "falling", "deadly", "danger", "mark", "notice", "note", "tower", "ship", "veil", "screen", "bird", "auto", "everyone",
            "alone", "nobody", "camera", "folder", "film", "door", "home", "cross", "slash", "taiji")
CELL, ACROSS = 200, 9                                   # size of one of them, and how many stand in a row

# ---- words -----------------------------------------------------------------------------------------

# own names for the subsets, so that a full copy of the same font on this computer is never mixed up with them
SANS, MEDIUM, BOLD, SERIF, BRUSH, WRITTEN = "Yanyun Sans", "Yanyun Sans Medium", "Yanyun Sans Bold", "Yanyun Serif", "Yanyun Brush", "Yanyun Written"
FONTS = {SANS: "sans.ttf", MEDIUM: "sans-medium.ttf", BOLD: "sans-bold.ttf", SERIF: "serif.ttf", BRUSH: "brush.ttf", WRITTEN: "written.ttf"}
FINE = 4                                                # fonts are this much larger and scaled down: no size is rounded to whole pixels
said: list | None = None                                # a test sets a list: every word that is drawn, and where


@lru_cache(maxsize=4)
def load_fonts(folder: Path) -> bool:
    """From memory, because the path of a user's folder can hold any letters."""
    return all(QFontDatabase.addApplicationFontFromData((folder / name).read_bytes()) >= 0 for name in FONTS.values())


@lru_cache(maxsize=64)
def font(size: float, family: str = SANS, space: float = 0.0) -> QFont:
    f = QFont(family)
    f.setPixelSize(round(size * FINE))
    f.setHintingPreference(QFont.HintingPreference.PreferNoHinting)
    f.setLetterSpacing(QFont.SpacingType.AbsoluteSpacing, space * FINE)
    return f


@lru_cache(maxsize=2048)
def width(s: str, f: QFont) -> float:
    return QFontMetricsF(f).horizontalAdvance(s) / FINE


@lru_cache(maxsize=512)
def outline(s: str, f: QFont) -> QPainterPath:
    path = QPainterPath()
    path.addText(0, 0, f, s)
    return path


def say(p: QPainter, x: float, y: float, s: str, f: QFont, colour: QColor = PALE, align: str = "l", edge: float = 0.0) -> float:
    """Words on a baseline, as outlines: sharp at every scale. `edge`: a dark rim, where they stand on a picture. Returns their width."""
    w, size = width(s, f), f.pixelSize() / FINE
    left = x - (w / 2 if align == "c" else w if align == "r" else 0)
    if said is not None:
        said.append((s, f.family(), p.worldTransform().mapRect(QRectF(left, y - 0.88 * size, w, 1.12 * size))))
    if edge and p.worldTransform().isAffine():
        _rimmed(p, left, y, s, f, colour, edge, size)
        return w
    p.save()
    p.translate(left, y)
    p.scale(1 / FINE, 1 / FINE)
    p.fillPath(outline(s, f), colour)
    p.restore()
    return w


def _rimmed(p: QPainter, x: float, y: float, s: str, f: QFont, colour: QColor, edge: float, size: float) -> None:
    """The same with a soft dark rim. To draw one takes a while, so it is kept."""
    k = round(p.worldTransform().m11(), 4)
    picture_, over, before = _with_rim(s, f, colour.rgb(), edge, size, k)
    spot = p.worldTransform().map(QPointF(x, y))
    p.save()
    p.resetTransform()
    p.drawPixmap(whole(spot.x()) - before, whole(spot.y()) - over, picture_)
    p.restore()


@lru_cache(maxsize=512)
def _with_rim(s: str, f: QFont, colour: int, edge: float, size: float, k: float) -> tuple[QPixmap, int, int]:
    """Its picture, and where the baseline begins in it."""
    m = math.ceil((edge + 1) * k)
    over, w = math.ceil(size * 1.05 * k) + m, math.ceil(width(s, f) * k) + 2 * m + 2
    h = over + math.ceil(size * 0.35 * k) + m
    image = QImage(w, h, QImage.Format.Format_Grayscale8)
    image.fill(0)
    p = QPainter(image)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    p.translate(m, over)
    p.scale(k / FINE, k / FINE)
    p.fillPath(outline(s, f), WHITE)
    p.end()
    a = np.frombuffer(image.constBits(), np.uint8).reshape(h, image.bytesPerLine())[:, :w].astype(np.float32) / 255
    n = 2 * max(1, whole(edge * k / 3)) + 1
    rim = cv2.GaussianBlur(cv2.dilate(a, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (n, n))), (0, 0), max(0.5, edge * k / 6)) * 0.55
    whole_ = a + rim * (1 - a)
    c = np.array([colour & 255, colour >> 8 & 255, colour >> 16 & 255], np.float32)
    return picture((c * a[..., None] + 8 * (rim * (1 - a))[..., None]) / np.maximum(whole_, 1e-4)[..., None], whole_ * 255), over, m


@lru_cache(maxsize=512)
def lines(s: str, f: QFont, room: float) -> tuple[str, ...]:
    """Chinese words broken into lines: none begins with a mark that closes something; Latin words, numbers and what
    stands in 「」 stay whole."""
    parts: list[str] = []
    for c in s:
        latin = c.isascii() and c != " " and parts and parts[-1][-1].isascii() and parts[-1][-1] != " "
        if parts and (c in "，。；：、」）！？%" or parts[-1][-1] in "「（" or latin or "「" in parts[-1] and "」" not in parts[-1]):
            parts[-1] += c
        else:
            parts.append(c)
    found = _broken(parts, f, room)
    others = [o for share in range(97, 69, -3) if len(o := _broken(parts, f, room * share / 100)) == len(found)] if len(found) > 1 else []
    for o in (found, *others):                          # best of all, every line ends where the sentence makes a pause
        if others and all(one[-1] in "，。；：、！？" for one in o[:-1]) and width(o[-1], f) > 0.2 * room:
            return o
    # a last line of one or two signs looks forgotten: the others get shorter
    return next((o for o in (found, *others) if width(o[-1], f) > 0.27 * room), others[-1] if others else found)


def _broken(parts: list[str], f: QFont, room: float) -> tuple[str, ...]:
    out, now = [], ""
    for part in parts:
        if now and width((now + part).rstrip(" "), f) > room:
            out.append(now.strip())
            now = ""
        now += part
    return (*out, now.strip())


def tell(p: QPainter, x: float, y: float, s: str, f: QFont, room: float, step: float, colour: QColor = PALE) -> float:
    """Several lines; returns the baseline of the last one."""
    for one in lines(s, f, room):
        say(p, x, y, one, f, colour)
        y += step
    return y - step


def shorten(s: str, f: QFont, room: float) -> str:
    """Words that come from elsewhere can be of any length."""
    if width(s, f) <= room:
        return s
    while s and width(s + "…", f) > room:
        s = s[:-1]
    return s + "…"


# ---- numbers into pictures -------------------------------------------------------------------------


def noise(h: int, w: int, size: float, seed: int, stretch: float = 1.0) -> np.ndarray:
    """Soft noise, -1..1, with spots of about `size` pixels, `stretch` times as wide as high."""
    r = default_rng(seed)
    a = r.standard_normal((int(h / size) + 4, int(w / size / stretch) + 4)).astype(np.float32)
    a = cv2.resize(a, (max(w, int(a.shape[1] * size * stretch)), max(h, int(a.shape[0] * size))), interpolation=cv2.INTER_CUBIC)[:h, :w]
    return np.clip(a / 2.2, -1, 1)


def smooth(x: np.ndarray | float, a: float, b: float) -> np.ndarray:
    x = np.clip((x - a) / (b - a), 0, 1)
    return x * x * (3 - 2 * x)


def read(path: Path, how: int = cv2.IMREAD_COLOR) -> np.ndarray:
    return cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), how)        # OpenCV itself does not find folders with Chinese names


def _bytes(a: np.ndarray) -> np.ndarray:
    return a if a.dtype == np.uint8 else np.clip(a, 0, 255).astype(np.uint8)


def picture(bgr: np.ndarray, alpha: np.ndarray | None = None) -> QPixmap:
    """Colours 0..255, opacity 0..255."""
    h, w = bgr.shape[:2]
    data = cv2.cvtColor(_bytes(bgr), cv2.COLOR_BGR2BGRA)
    if alpha is not None:
        cv2.insertChannel(_bytes(alpha), data, 3)
    image = QImage(data.data, w, h, w * 4, QImage.Format.Format_RGB32 if alpha is None else QImage.Format.Format_ARGB32)
    return QPixmap.fromImage(image.copy())


def whole(v: float) -> int:
    """The nearest whole number, halves always up, so that neighbours never leave a gap."""
    return math.floor(v + 0.5)


def diamond(cx: float, cy: float, r: float) -> QPolygonF:
    return QPolygonF([QPointF(cx, cy - r), QPointF(cx + r, cy), QPointF(cx, cy + r), QPointF(cx - r, cy)])


def overlap(a: QRectF, b: QRectF) -> float:
    c = a.intersected(b)
    return max(0.0, c.width()) * max(0.0, c.height())


def line(p: QPainter, colour: QColor, thick: float, *points: tuple[float, float]) -> None:
    p.setPen(QPen(colour, thick, Qt.PenStyle.SolidLine, Qt.PenCapStyle.FlatCap, Qt.PenJoinStyle.MiterJoin))
    p.setBrush(Qt.BrushStyle.NoBrush)
    p.drawPolyline(QPolygonF([QPointF(*q) for q in points]))


def shape(p: QPainter, colour: QColor, *points: tuple[float, float]) -> None:
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(colour)
    p.drawPolygon(QPolygonF([QPointF(*q) for q in points]))


def rhombus(p: QPainter, colour: QColor, cx: float, cy: float, r: float, thick: float = 0.0) -> None:
    """Full, or with `thick` only its frame."""
    p.setPen(QPen(colour, thick, Qt.PenStyle.SolidLine, Qt.PenCapStyle.FlatCap, Qt.PenJoinStyle.MiterJoin) if thick else Qt.PenStyle.NoPen)
    p.setBrush(Qt.BrushStyle.NoBrush if thick else colour)
    p.drawPolygon(diamond(cx, cy, r))


class Tiles:
    """The pictures at one size, each made when it is needed for the first time, and then kept."""

    def __init__(self, folder: Path, k: float):
        self.k = k
        self._sheet = read(folder / "tiles.png", cv2.IMREAD_GRAYSCALE)
        self._kept: dict[tuple, QPixmap] = {}

    def keep(self, key: tuple, make: Callable[[], QPixmap]) -> QPixmap:
        if key not in self._kept:
            self._kept[key] = make()
        return self._kept[key]

    def put(self, p: QPainter, pixmap: QPixmap, x: float, y: float) -> None:
        """On whole pixels of the screen, so that nothing gets soft."""
        k = self.k
        p.drawPixmap(QRectF(whole(x * k) / k, whole(y * k) / k, pixmap.width() / k, pixmap.height() / k), pixmap, QRectF(pixmap.rect()))

    def _ink(self, name: str, n: int) -> np.ndarray:
        """How much ink there is at every spot of a picture, 0..1."""
        i = PICTURES.index(name)
        y, x = CELL * (i // ACROSS), CELL * (i % ACROSS)
        return cv2.resize(self._sheet[y : y + CELL, x : x + CELL], (n, n), interpolation=cv2.INTER_AREA if n < CELL else cv2.INTER_CUBIC).astype(np.float32)[..., None] / 255

    def face(self, name: str, r: float, lit: bool) -> QPixmap:
        """A skill of the game: ink on paper when it is lit, a pale shape in the dark when it is not. Without a name it is empty."""

        def make() -> QPixmap:
            n = whole(2 * r * self.k)
            y, x = np.mgrid[0:n, 0:n].astype(np.float32)
            edge = np.clip(n / 2 - np.abs(x - n / 2 + 0.5) - np.abs(y - n / 2 + 0.5) + 0.5, 0, 1)
            a = self._ink(name, n) if name else np.zeros((n, n, 1), np.float32)
            if lit:
                return picture(paper(n, n, sum(map(ord, name or "x")) % 50, self.k * r / 20) * (1 - a) + np.array([27, 25, 24], np.float32) * a, edge * 255)
            return picture(20 * (1 - a * 0.62) + np.full((n, n, 3), 232, np.float32) * a * 0.62, edge * (186 + 55 * a[..., 0]))

        return self.keep(("face", name, r, lit), make)

    def sign(self, name: str, size: float, colour: QColor) -> QPixmap:
        """Nothing but the picture, in one colour."""

        def make() -> QPixmap:
            n = whole(size * self.k)
            return picture(np.full((n, n, 3), (colour.blue(), colour.green(), colour.red()), np.float32), self._ink(name, n)[..., 0] * 255)

        return self.keep(("sign", name, size, colour.rgb()), make)

    def stroke(self, wide: float, high: float, light: bool) -> QPixmap:
        """One pull of a broad brush: wet and even at the left, in streaks at the right."""

        def make() -> QPixmap:
            w, h = whole(wide * self.k), whole(high * self.k)
            y, x = np.mgrid[0:h, 0:w].astype(np.float32)
            u, v, s = x / w, y / h, self.k / 2
            hair = np.clip(cv2.resize(default_rng(8).random((int(high * 2 / 3), 7), np.float32), (w, h), interpolation=cv2.INTER_CUBIC), 0, 1)
            sway = noise(h, w, 260 * s, 51) * 0.028
            side = np.minimum(v - 0.05 + sway, 0.95 - v + sway) * h / 7 / s + noise(h, w, 15 * s, 61) * 1.0
            ends = np.minimum((u - 0.012 - 0.02 * hair) * w / 9 / s, (0.992 - 0.11 * hair**1.3 - u) * w / 22 / s)
            a = np.clip(np.minimum(side, ends) + 0.5, 0, 1) * (1 - np.clip((u - 0.80) * 3.2, 0, 1) * np.clip((hair - 0.52) * 3.4, 0, 0.85))
            return picture(paper(h, w, 9, 13 * s, 0.45) if light else np.full((h, w, 3), 13, np.float32), a * (250 if light else 196))

        return self.keep(("stroke", wide, high, light), make)


def paper(h: int, w: int, seed: int, unit: float, smoke: float = 1.0) -> np.ndarray:
    """The paper of the game's skills: smoky and torn at the top, warm and clean at the foot. With less `smoke` words are easier to read on it."""
    half = lambda size, more: noise(h, w, size * unit / 4 + 0.6, seed + more) / 2  # noqa: E731 - about -0.5..0.5
    m = smooth(np.linspace(0, 1, h, dtype=np.float32)[:, None] + half(26, 0) * 0.5, 0.02, 0.64)[..., None]
    m = 1 - smoke * (1 - m)
    c = np.array([120, 134, 139], np.float32) * (1 - m) + np.array([190, 221, 233], np.float32) * m
    c *= 1 + half(2.2, 5)[..., None] * 0.10 * (1.7 - m)
    return c * (1 - np.clip((half(7, 7) - 0.28) * 3, 0, 0.35)[..., None] * (1 - m))
