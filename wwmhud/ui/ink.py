"""Paper, silk, ink and cinnabar for the settings window. Everything is made for one size: `k` real pixels for one logical pixel."""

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

INK, SOFT, FAINT = QColor("#1d2428"), QColor("#46525a"), QColor(70, 90, 96, 80)      # words, quieter words, thin lines
RED = QColor("#b9261c")                                 # cinnabar: only for what is on or chosen
WHITE, BLACK = QColor(255, 255, 255), QColor(0, 0, 0)
PAGE, SILK, SHEET, SLIP = (233, 235, 230), (176, 178, 157), (241, 246, 246), (244, 249, 249)        # BGR
GRAIN = 4.0                                             # the textures are kept this much stronger than they are shown

# ---- words -----------------------------------------------------------------------------------------

# own names for the subsets, so that a full copy of the same font on this computer is never mixed up with them
SANS, MEDIUM, BOLD, SERIF, BRUSH, CARVED = "Yanyun Sans", "Yanyun Sans Medium", "Yanyun Sans Bold", "Yanyun Serif", "Yanyun Brush", "Yanyun Carved"
FONTS = {SANS: "sans.ttf", MEDIUM: "sans-medium.ttf", BOLD: "sans-bold.ttf", SERIF: "serif.ttf", BRUSH: "brush.ttf", CARVED: "carved.ttf"}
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


def say(p: QPainter, x: float, y: float, s: str, f: QFont, colour: QColor = INK, align: str = "l") -> float:
    """Words on a baseline, as outlines: sharp at every scale. Returns their width."""
    w = width(s, f)
    left = x - (w / 2 if align == "c" else w if align == "r" else 0)
    p.save()
    p.translate(left, y)
    p.scale(1 / FINE, 1 / FINE)
    p.fillPath(outline(s, f), colour)
    if said is not None:
        size = f.pixelSize() / FINE
        said.append((s, f.family(), p.worldTransform().mapRect(QRectF(0, -0.88 * size * FINE, w * FINE, 1.12 * size * FINE))))
    p.restore()
    return w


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
    for share in range(97, 69, -3):                     # a last line of one or two signs looks forgotten: make the others shorter
        if len(found) < 2 or width(found[-1], f) > 0.27 * room:
            break
        other = _broken(parts, f, room * share / 100)
        found = other if len(other) == len(found) else found
    return found


def _broken(parts: list[str], f: QFont, room: float) -> tuple[str, ...]:
    out, now = [], ""
    for part in parts:
        if now and width((now + part).rstrip(" "), f) > room:
            out.append(now.strip())
            now = ""
        now += part
    return (*out, now.strip())


def tell(p: QPainter, x: float, y: float, s: str, f: QFont, room: float, step: float, colour: QColor = SOFT) -> float:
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


def glyph(d: QPainter, c: str, f: QFont, cx: float, cy: float, bold: float = 0.0) -> QRectF:
    """One sign with the middle of its strokes, not of its square, at a place. `bold` thickens the strokes."""
    path = outline(c, f)
    b = path.boundingRect()
    d.save()
    d.translate(cx, cy)
    d.scale(1 / FINE, 1 / FINE)
    d.translate(-b.center().x(), -b.center().y())
    d.setPen(QPen(BLACK, bold * FINE) if bold else Qt.PenStyle.NoPen)
    d.setBrush(BLACK)
    d.drawPath(path)
    d.restore()
    return QRectF(0, 0, b.width() / FINE, b.height() / FINE)


def rough_square(size: float, seed: int, wobble: float = 0.026) -> QPainterPath:
    """Cut by hand: the sides are not quite straight, the corners are worn."""
    r, n, pts = default_rng(seed), 5, []
    for a, b in (((0, 0), (1, 0)), ((1, 0), (1, 1)), ((1, 1), (0, 1)), ((0, 1), (0, 0))):
        pts += [[a[0] + (b[0] - a[0]) * i / n, a[1] + (b[1] - a[1]) * i / n] for i in range(n)]
    spots = np.array(pts) + r.normal(0, wobble * 0.4, (len(pts), 2))
    for i in (0, n, 2 * n, 3 * n):
        spots[i] += (0.5 - spots[i]) * 0.06
    path = QPainterPath()
    path.addPolygon(QPolygonF([QPointF(x * size, y * size) for x, y in spots]))
    path.closeSubpath()
    return path


Draw = Callable[[QPainter], None]


class Craft:
    """Makes the pieces at one size and keeps them."""

    def __init__(self, folder: Path, k: float):
        self.k = k
        self._folder = folder
        self._grain: dict[str, np.ndarray] = {}
        self._kept: dict[tuple, QPixmap] = {}

    def keep(self, key: tuple, make: Callable[[], QPixmap]) -> QPixmap:
        if key not in self._kept:
            self._kept[key] = make()
        return self._kept[key]

    def px(self, v: float) -> int:
        return max(1, round(v * self.k))

    def put(self, p: QPainter, pixmap: QPixmap, x: float, y: float) -> None:
        """On whole pixels, so that nothing is blurred. `p` is scaled by k, and may be moved."""
        corner = p.worldTransform().map(QPointF(x, y))
        p.save()
        p.resetTransform()
        p.drawPixmap(whole(corner.x()), whole(corner.y()), pixmap)
        p.restore()

    # ---- paper and silk ----------------------------------------------------------------------------

    def _tile(self, name: str, tint: tuple[int, int, int], grain: float) -> QPixmap:
        def make() -> QPixmap:
            if name not in self._grain:
                a = read(self._folder / f"{name}.jpg", cv2.IMREAD_GRAYSCALE).astype(np.float32)
                size = max(8, round(a.shape[1] * self.k / 2)), max(8, round(a.shape[0] * self.k / 2))      # drawn for two pixels a unit
                self._grain[name] = cv2.resize(a, size, interpolation=cv2.INTER_AREA if self.k < 2 else cv2.INTER_CUBIC) - 128
            t = self._grain[name] * (grain / GRAIN)
            return picture(np.asarray(tint, np.float32) + t[..., None])
        return self.keep(("tile", name, tint, grain), make)

    def fill(self, p: QPainter, box: QRectF, name: str, tint: tuple[int, int, int], grain: float = 1.0, seed: int = 0) -> None:
        """A piece of paper or silk; `seed` says from which part of the sheet it is cut."""
        tile, real = self._tile(name, tint, grain), p.worldTransform().mapRect(box)
        r = default_rng(seed)
        p.save()
        p.resetTransform()
        x, y = round(real.x()), round(real.y())
        offset = QPointF(r.integers(tile.width()), r.integers(tile.height())) if seed else QPointF(0, 0)
        p.drawTiledPixmap(QRectF(x, y, round(real.right()) - x, round(real.bottom()) - y), tile, offset)
        p.restore()

    def shadow(self, p: QPainter, box: QRectF, blur: float = 5, down: float = 1.5, dark: int = 70) -> None:
        m = blur * 3
        k = self.k * min(1.0, 3 / (blur * self.k))      # soft things need few pixels
        w, h = box.width() + 2 * m, box.height() + 2 * m

        def make() -> QPixmap:
            a = np.zeros((math.ceil(h * k), math.ceil(w * k)), np.float32)
            a[round((m + down) * k) : round((m + down + box.height()) * k), round(m * k) : round((m + box.width()) * k)] = dark
            return picture(np.full((*a.shape, 3), (44, 38, 26), np.uint8), cv2.GaussianBlur(a, (0, 0), blur * k / 2))
        soft = self.keep(("shadow", round(box.width(), 1), round(box.height(), 1), blur, down, dark), make)
        p.drawPixmap(QRectF(box.x() - m, box.y() - m, soft.width() / k, soft.height() / k), soft, QRectF(soft.rect()))

    def sheet(self, p: QPainter, box: QRectF, seed: int, tint: tuple[int, int, int] = SHEET, lift: float = 1.0) -> None:
        self.shadow(p, box, 2.2 * lift, 0.6 * lift, 90 if lift == 1 else 150)
        self.fill(p, box, "paper", tint, seed=seed)

    # ---- ink ---------------------------------------------------------------------------------------

    def stamp(self, w: float, h: float, draw: Draw) -> np.ndarray:
        """How opaque something drawn in black is."""
        q = QImage(math.ceil(w * self.k), math.ceil(h * self.k), QImage.Format.Format_ARGB32_Premultiplied)
        q.fill(0)
        d = QPainter(q)
        d.setRenderHints(QPainter.RenderHint.Antialiasing | QPainter.RenderHint.SmoothPixmapTransform)
        d.scale(self.k, self.k)
        draw(d)
        d.end()
        return np.frombuffer(q.constBits(), np.uint8).reshape(q.height(), q.bytesPerLine() // 4, 4)[:, : q.width(), 3].astype(np.float32).copy()

    def _noise(self, shape: tuple[int, int], size: float, seed: int, stretch: float = 1.0) -> np.ndarray:
        return noise(*shape, max(1.0, size * self.k), seed, stretch)

    def brushed(self, w: float, h: float, draw: Draw, colour: QColor = INK, dry: float = 0.35, seed: int = 1, stretch: float = 6.0) -> QPixmap:
        """Drawn in real ink: a stroke is not equally dense everywhere."""
        a = self.stamp(w, h, draw)
        n, big = self._noise(a.shape, 0.65, seed, stretch), self._noise(a.shape, 11, seed + 1)
        a *= np.clip(1 - dry * np.clip(n * 0.7 + big * 0.9 - 0.15, 0, 1), 0, 1)
        return picture(np.full((*a.shape, 3), (colour.blue(), colour.green(), colour.red()), np.uint8), a)

    def paint(self, p: QPainter, key: str, x: float, y: float, w: float, h: float, draw: Draw, colour: QColor = INK, dry: float = 0.35, seed: int = 1, stretch: float = 6.0) -> None:
        self.put(p, self.keep(("ink", key, colour.rgba()), lambda: self.brushed(w, h, draw, colour, dry, seed, stretch)), x, y)

    # ---- the two signs: a seal says on or off, a vermilion ring says chosen --------------------------

    EDGE = 3                                            # room around a seal in its picture

    def seal(self, size: float, on: bool, seed: int) -> QPixmap:
        return self.keep(("seal", size, on, seed), lambda: self._seal(size, on, seed))

    def _seal(self, size: float, on: bool, seed: int) -> QPixmap:
        m, f = self.EDGE, font(size * 0.86, CARVED)
        if not on:
            def outline(d: QPainter) -> None:
                d.translate(m, m)
                d.setPen(QPen(BLACK, 1.2))
                d.drawPath(rough_square(size, seed, 0.012))
                d.translate(size / 2, size / 2)
                d.scale(0.74, 0.74)
                glyph(d, "关", f, 0, 0)
            a = self.stamp(size + 2 * m, size + 2 * m, outline)
            return picture(np.full((*a.shape, 3), (SOFT.blue(), SOFT.green(), SOFT.red()), np.uint8), a)

        def cut(d: QPainter) -> None:
            d.translate(m, m)
            d.fillPath(rough_square(size, seed), BLACK)
            d.setCompositionMode(QPainter.CompositionMode.CompositionMode_DestinationOut)
            glyph(d, "开", f, size / 2, size / 2)
        a = self.stamp(size + 2 * m, size + 2 * m, cut)
        n = self._noise(a.shape, 0.8, seed) + 0.7 * self._noise(a.shape, 3.5, seed + 5)
        a *= np.clip(1.02 - 0.95 * smooth(n, 0.72, 1.25) - 0.12 * smooth(n, -0.2, 0.8), 0, 1)       # paste that did not take everywhere
        tone = np.array([28, 38, 185], np.float32) + (self._noise(a.shape, 6, seed + 9) * 10)[..., None]
        return picture(tone, a)

    def draw_seal(self, p: QPainter, x: float, y: float, size: float, on: bool, seed: int, pressed: float = 1.0) -> None:
        """`pressed` runs from 0 to 1 while the seal comes down on the paper, or while the old one fades."""
        m = self.EDGE
        if pressed >= 1:
            self.put(p, self.seal(size, on, seed), x - m, y - m)
            return
        p.save()
        if on:
            grow = 1 + 0.35 * (1 - pressed) ** 2
            p.translate(x + size / 2, y + size / 2)
            p.scale(grow, grow)
            p.setOpacity(0.25 + 0.75 * pressed)
            p.drawPixmap(QRectF(-size / 2 - m, -size / 2 - m, size + 2 * m, size + 2 * m), self.seal(size, True, seed), QRectF(self.seal(size, True, seed).rect()))
        else:
            self.put(p, self.seal(size, False, seed), x - m, y - m)
            p.setOpacity(1 - pressed)
            self.put(p, self.seal(size, True, seed), x - m, y - m)
        p.restore()

    def draw_ring(self, p: QPainter, box: QRectF, seed: int, drawn: float = 1.0) -> None:
        """One round of the red brush, begun at the upper right and carried past its own beginning."""
        m = 8
        w, h = box.width() + 2 * m, box.height() + 2 * m

        def draw(d: QPainter) -> None:
            t = np.linspace(0, drawn, max(8, round(120 * drawn)))
            a = -1.15 - t * (2 * np.pi + 0.42)
            grow = 1 + 0.055 * (t - 0.5) + 0.012 * np.sin(t * 9 + seed)
            x, y = w / 2 + box.width() / 2 * grow * np.cos(a), h / 2 + box.height() / 2 * grow * np.sin(a)
            thick = 0.55 + 1.25 * np.sin(np.clip(t * 1.1, 0, 1) * np.pi) ** 0.7 * (0.72 + 0.28 * np.cos(a * 2 + 0.8)) + 0.35 * np.exp(-(((t - 0.02) / 0.03) ** 2))
            dx, dy = np.gradient(x), np.gradient(y)
            n = np.maximum(np.hypot(dx, dy), 1e-6)
            nx, ny = -dy / n * thick, dx / n * thick
            path = QPainterPath()
            path.setFillRule(Qt.FillRule.WindingFill)
            path.addPolygon(QPolygonF([QPointF(*q) for q in zip(x + nx, y + ny)] + [QPointF(*q) for q in zip((x - nx)[::-1], (y - ny)[::-1])]))
            d.fillPath(path, BLACK)

        make = lambda: self.brushed(w, h, draw, RED, 0.45, seed, 3)  # noqa: E731
        ring = make() if drawn < 1 else self.keep(("ring", round(box.width(), 1), round(box.height(), 1), seed), make)
        self.put(p, ring, box.x() - m, box.y() - m)


def frame(p: QPainter, box: QRectF) -> None:
    """Where the keyboard is: a strong line of ink in a white one, clear on any ground."""
    p.setBrush(Qt.BrushStyle.NoBrush)
    p.setPen(QPen(QColor(255, 255, 255, 230), 4.4, Qt.PenStyle.SolidLine, Qt.PenCapStyle.FlatCap, Qt.PenJoinStyle.MiterJoin))
    p.drawRect(box)
    p.setPen(QPen(INK, 2, Qt.PenStyle.SolidLine, Qt.PenCapStyle.FlatCap, Qt.PenJoinStyle.MiterJoin))
    p.drawRect(box)
