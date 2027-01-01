"""Drawing the four panels. Everything is in 4K reference pixels; the window scales the painter.

One rule everywhere: bright means it can be pressed. Red is only used for danger.
"""

from __future__ import annotations

import math
from functools import lru_cache

import cv2
import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QFont, QImage, QPainter, QPainterPath, QPen, QPolygonF, QRadialGradient, QTransform

from ..layout import LINE_HALF, LINE_Y
from ..course import Coming
from ..tracker import Alert, Cell, Chip, Row, Scene

# panel rectangles on a 3840x2160 picture: x, y, w, h
STRIP = (1390, 1500, 1060, 264)
ALERT = (1220, 300, 1400, 470)     # over the game's own words, so that nothing more of the fight is hidden
PARTY = (930, 1040, 330, 296)
NEXT = (2580, 1040, 340, 214)      # as far to the right of the character as the party is to the left

WHITE, SKY, YELLOW, DANGER = QColor("#ffffff"), QColor("#56b4e9"), QColor("#f0e442"), QColor("#ff5a30")
AGAIN, HURRY = QColor("#7dffc4"), QColor("#ffb347")     # second stage: press it again; its last second
HELD = QColor("#ffd27a")      # frame of the weapon in hand; gold because heals fill the screen with teal and white
PLATE = QColor(0, 0, 0, 135)
_FONT = "Microsoft YaHei UI"


def _font(size: float, bold: bool = True) -> QFont:
    f = QFont(_FONT)
    f.setPixelSize(int(size))
    f.setBold(bold)
    return f


def text(p: QPainter, x: float, y: float, s: str, size: float, colour: QColor = WHITE, align: str = "c", outline: float = 5) -> float:
    """Outlined text on a baseline. Returns its width."""
    if not s:
        return 0.0
    device = p.worldTransform()
    picture, width, dx, dy = _stamp(s, size, colour.rgba(), outline, round(device.m11(), 4))
    left = x - (width / 2 if align == "c" else width if align == "r" else 0)
    corner = device.map(QPointF(left + dx, y + dy))
    p.save()
    p.setWorldTransform(QTransform())
    p.drawImage(QPointF(round(corner.x()), round(corner.y())), picture)     # whole pixels keep it sharp
    p.restore()
    return width


@lru_cache(maxsize=240)
def _stamp(s: str, size: float, colour: int, outline: float, scale: float) -> tuple[QImage, float, float, float]:
    """The words drawn once at the size they have on screen: outlining letters is the slowest thing here."""
    path = QPainterPath()
    path.addText(0, 0, _font(size), s)
    box = path.boundingRect()
    edge = outline / 2 + 2 / scale
    image = QImage(math.ceil((box.width() + 2 * edge) * scale) + 1, math.ceil((box.height() + 2 * edge) * scale) + 1, QImage.Format.Format_ARGB32_Premultiplied)
    image.fill(0)
    q = QPainter(image)
    q.setRenderHint(QPainter.RenderHint.Antialiasing)
    q.scale(scale, scale)
    q.translate(edge - box.x(), edge - box.y())
    q.setPen(QPen(QColor(0, 0, 0, 230), outline, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin))
    q.drawPath(path)
    q.fillPath(path, QColor.fromRgba(colour))
    q.end()
    return image, box.right(), box.x() - edge, box.y() - edge


def seconds(left: float, fine_below: float = 3.0) -> str:
    """Rounded down like the game's own numbers, so both always agree."""
    left = max(0.0, left)
    return f"{math.floor(left * 10) / 10:.1f}" if left < fine_below else str(int(left))


# ---- pictures cut from the game --------------------------------------------------------------------

_yy, _xx = np.mgrid[0:120, 0:120]
_DIAMOND = np.clip((74.0 - (np.abs(_xx - 59.5) + np.abs(_yy - 59.5))) * 1.2, 0, 1)
_cache: dict[tuple[int, str], QImage] = {}
_keep: dict[int, np.ndarray] = {}         # a cached picture must stay alive or its id could be reused


def _image(bgra: np.ndarray) -> QImage:
    h, w = bgra.shape[:2]
    data = np.ascontiguousarray(bgra)
    return QImage(data.data, w, h, w * 4, QImage.Format.Format_ARGB32).copy()


def skill_image(picture: np.ndarray, mystic: bool, lit: bool) -> QImage:
    key = (id(picture), f"{mystic}{lit}")
    if key not in _cache:
        if len(_cache) > 400:
            _cache.clear()
            _keep.clear()
        f = picture.astype(np.float32)
        if mystic:
            # white drawing on the scene: brightness becomes opacity, the scene drops out
            low = f.min(axis=2)
            alpha = np.clip((low - 110) / 110, 0, 1)
            alpha[96:] = 0
            colour = np.full_like(f, 255.0 if lit else 120.0)
        else:
            alpha = _DIAMOND
            grey = f.mean(axis=2, keepdims=True)
            colour = f if lit else np.repeat(grey, 3, axis=2) * 0.38
        _cache[key] = _image(np.dstack([np.clip(colour, 0, 255), alpha * 255]).astype(np.uint8))
        _keep[id(picture)] = picture
    return _cache[key]


def name_image(name: np.ndarray) -> QImage:
    """A player's name exactly as the game draws it, without the background."""
    f = name.astype(np.float32)
    light = f.max(axis=2)
    alpha = np.clip((light - max(120.0, float(np.median(light)) + 25)) / 60, 0, 1)      # the tile behind drops out
    columns = np.flatnonzero((alpha > 0.6).sum(axis=0) >= 2)
    right = int(columns[-1]) + 8 if len(columns) else name.shape[1]
    return _image(np.dstack([f, alpha * 255]).astype(np.uint8)[:, :right])


# ---- skill strip -----------------------------------------------------------------------------------


def _diamond(cx: float, cy: float, r: float) -> QPolygonF:
    return QPolygonF([QPointF(cx, cy - r), QPointF(cx + r, cy), QPointF(cx, cy + r), QPointF(cx - r, cy)])


def _outline(cx: float, cy: float, r: float, share: float) -> QPolygonF:
    """The first part of a diamond's outline, clockwise from the top."""
    corners = [(0, -1), (1, 0), (0, 1), (-1, 0), (0, -1)]
    points, walk = [QPointF(cx, cy - r)], 4 * min(1.0, max(0.0, share))
    for (x0, y0), (x1, y1) in zip(corners, corners[1:]):
        part = min(1.0, walk)
        points.append(QPointF(cx + r * (x0 + (x1 - x0) * part), cy + r * (y0 + (y1 - y0) * part)))
        walk -= part
        if walk <= 0:
            break
    return QPolygonF(points)


SECOND_SPAN = 2.8                                       # what is left when the icon first turns usable


def _second_press(p: QPainter, c: Cell, cx: float, cy: float, r: float) -> None:
    """How long the second press still works: the icon's own frame runs out, with the seconds inside."""
    colour = AGAIN if c.second > 1 else HURRY
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(QColor(0, 0, 0, 95))
    p.drawPolygon(_diamond(cx, cy, r))
    p.setBrush(Qt.BrushStyle.NoBrush)
    p.setPen(QPen(QColor(0, 0, 0, 150), 11, Qt.PenStyle.SolidLine, Qt.PenCapStyle.FlatCap, Qt.PenJoinStyle.MiterJoin))
    p.drawPolygon(_diamond(cx, cy, r))
    p.setPen(QPen(colour, 8, Qt.PenStyle.SolidLine, Qt.PenCapStyle.FlatCap, Qt.PenJoinStyle.MiterJoin))
    p.drawPolyline(_outline(cx, cy, r, c.second / SECOND_SPAN))
    text(p, cx, cy + r * 0.35, f"{max(0.0, c.second):.1f}", r * 0.97, WHITE if c.second > 1 else HURRY, outline=8)


def _cell(p: QPainter, c: Cell, cx: float, cy: float, size: float, now: float, away: float = 0.0) -> None:
    """`away` is 1 for the weapon that is not in hand: its icons fade, its numbers do not."""
    mystic = c.group.startswith("mystic")
    r = size / 2
    lit = c.state in ("ready", "again")
    p.setOpacity(1 - 0.36 * away)
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(PLATE)
    p.drawPolygon(_diamond(cx, cy, r + 7))
    if c.good:                                          # "now is the time": a glow, separate from ready / not ready
        for extra, alpha in ((20, 45), (13, 90), (6, 190)):
            pen = QPen(QColor(120, 255, 190, alpha), 7)
            p.setPen(pen)
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawPolygon(_diamond(cx, cy, r + extra))
    pop = 1.0
    if c.popped_at is not None and lit and 0 <= now - c.popped_at < 0.35:
        pop = 1.0 + (0.30 if size > 80 else 0.08) * (1 - (now - c.popped_at) / 0.35)       # small ones stand at the edge of the panel
    if c.picture is not None:
        s = size * pop * (1.0 if not mystic else 1.12)
        p.drawImage(QRectF(cx - s / 2, cy - s / 2, s, s), skill_image(c.picture, mystic, lit))
    if c.keep is not None:                              # it could be cast, but the whole group needs it soon
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(0, 0, 0, 135))
        p.drawPolygon(_diamond(cx, cy, r))
    if c.second is not None:
        _second_press(p, c, cx, cy, r)
    elif lit:
        fresh = c.popped_at is not None and 0 <= now - c.popped_at < 1.5
        frame = HURRY if c.keep is not None else AGAIN if c.state == "again" else WHITE if mystic or away > 0.5 else HELD
        p.setPen(QPen(frame, 8 if c.state == "again" or fresh else 5 if frame is HELD else 3))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawPolygon(_diamond(cx, cy, r * pop))
    elif not mystic and away < 0.5:
        p.setPen(QPen(QColor(HELD.red(), HELD.green(), HELD.blue(), 150), 4))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawPolygon(_diamond(cx, cy, r))
    p.setOpacity(1.0)
    if c.state == "cooldown":
        colour = YELLOW if c.left < 3 else WHITE
        text(p, cx, cy + size * 0.20, seconds(c.left), size * 0.56, colour, outline=7)
    elif c.state == "again" and c.second is None:
        text(p, cx, cy + size * 0.12, "再按", size * 0.33, WHITE, outline=7)
    elif c.keep is not None:
        text(p, cx, cy + size * 0.17, "留", size * 0.48, WHITE, outline=8)
        text(p, cx + r * 0.62, cy - r * 0.52, seconds(c.keep), size * 0.32, HURRY, outline=6)
    elif c.state == "blocked":
        p.setPen(QPen(QColor(190, 190, 190, 210), 6))
        p.drawLine(QPointF(cx - r * 0.42, cy - r * 0.42), QPointF(cx + r * 0.42, cy + r * 0.42))
    if c.effect is not None and c.effect > 0:           # the buff this skill gives is up, whoever cast it
        text(p, cx + r * 0.62, cy - r * 0.52, seconds(c.effect), size * 0.32, SKY, outline=6)
    text(p, cx - r * 0.72, cy + r * 0.92, c.label, max(20.0, size * 0.24), QColor(230, 230, 230), outline=4)


def _chip(p: QPainter, c: Chip, x: float, y: float) -> float:
    """One buff: icon and seconds. Returns the width used."""
    if c.picture is not None:
        key = (id(c.picture), "chip")
        if key not in _cache:
            _cache[key] = _image(np.dstack([c.picture, np.full(c.picture.shape[:2], 255, np.uint8)]))
            _keep[id(c.picture)] = c.picture
        p.drawImage(QRectF(x, y, 42, 62), _cache[key])
    border = DANGER if c.plate == "red" else SKY if c.important else QColor(200, 200, 200, 160)
    p.setPen(QPen(border, 3))
    p.setBrush(Qt.BrushStyle.NoBrush)
    p.drawRect(QRectF(x, y, 42, 62))
    if c.stacks:
        text(p, x + 40, y + 62, str(c.stacks), 24, WHITE, "r", 4)
    used = 48.0
    if c.left is not None:
        colour = YELLOW if c.left < 3 else WHITE
        used += text(p, x + 50, y + 46, seconds(c.left), 40, colour, "l", 6) + 8
    return used + 12


def _ink(p: QPainter, x: float, y: float) -> None:
    """A soft dark blot behind the weapon in hand, so it stands out on bright ground too."""
    p.save()
    p.translate(x, y)
    p.scale(215, 125)
    shade = QRadialGradient(0, 0, 1)
    for at, alpha in ((0, 150), (0.55, 108), (1, 0)):
        shade.setColorAt(at, QColor(0, 0, 0, alpha))
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(shade)
    p.drawEllipse(QRectF(-1, -1, 2, 2))
    p.restore()


def strip(p: QPainter, s: Scene) -> None:
    now = s.t
    # buffs
    widths, x = [], 0.0
    for c in s.chips[:8]:
        w = 48 + (0 if c.left is None else 8 + (62 if c.left < 3 else 26 if c.left < 10 else 50 if c.left < 100 else 74)) + 12
        widths.append(w)
    x = STRIP[2] / 2 - sum(widths) / 2
    for c, w in zip(s.chips, widths):
        _chip(p, c, x, 8)
        x += w
    # skills: both weapons always, in fixed places
    top = 168.0
    slots = {("hand0", "Q"): 334.0, ("hand0", "E"): 466.0, ("hand1", "Q"): 602.0, ("hand1", "E"): 734.0}
    mystic = {"1": 76.0, "2": 196.0, "3": 868.0, "4": 988.0}
    # both pages at once: each keeps the shape of the game's wheel, the first left of the weapons, the second right of them
    wheel = {"1": (-62.0, 0.0), "2": (0.0, -58.0), "3": (62.0, 0.0), "4": (0.0, 58.0)}
    centre = {"mystic<": 128.0, "mystic": 932.0} if any(c.group == "mystic<" for c in s.cells) else {}
    held = {c.group: c.held for c in s.cells if not c.group.startswith("mystic")}
    middle = {g: (slots[g, "Q"] + slots[g, "E"]) / 2 for g in ("hand0", "hand1")}
    hand = next((g for g, on in held.items() if on), None)
    slide = min(1.0, max(0.0, (now - s.held_since) / 0.16))         # size and light glide over on a swap
    slide = 1 - (1 - slide) ** 3 if len(held) > 1 else 1.0
    if hand is not None:
        other = "hand1" if hand == "hand0" else "hand0"
        _ink(p, middle[other] + (middle[hand] - middle[other]) * slide, top + 4)
    for c in sorted(s.cells, key=lambda c: c.second is not None):      # a running second press goes on top
        if c.group in centre:
            _cell(p, c, centre[c.group] + wheel[c.key][0], top - 8 + wheel[c.key][1], 74, now)
        elif c.group == "mystic":
            _cell(p, c, mystic[c.key], top + 6, 88, now)
        elif (c.group, c.key) in slots:
            away = 1 - slide if c.held else slide if len(held) > 1 else 0.0
            size = 132 if c.second is not None else 124 - 36 * away
            _cell(p, c, slots[c.group, c.key], top + 8 * away, size, now, away)
    for group, on in held.items():
        if not on and hand is not None:
            text(p, middle[group], 246, "TAB", 24, QColor(190, 190, 190), outline=4)
    # dew over the first weapon
    if s.dew is not None and "hand0" in held:
        enough = s.dew >= 2.95
        x0, step = slots["hand0", "Q"] - 58, 50.0
        for i in range(5):
            fill = min(max(s.dew - i, 0), 1)
            p.fillRect(QRectF(x0 + i * step, 76, step - 6, 12), QColor(0, 0, 0, 150))
            p.fillRect(QRectF(x0 + i * step, 76, (step - 6) * fill, 12), QColor("#6ff0b0") if enough else QColor("#7d93a5"))


# ---- boss alert ------------------------------------------------------------------------------------

_SHAPE = {"parry": "卸", "dodge": "躲", "jump": "跳", "move": "走", "heal": "奶", "attack": "打", "interact": "!", "info": "!", "break": "竭", "soon": "!"}


CALL = 880                             # width of a call; it stands in the middle of its panel
WORDS_END = 276                        # just under the game's words
SOLID = 270                            # down to here the glass hides them completely
CELL = 20                              # size of the squares in the tiny picture of the ground


def ground_of(prompt: np.ndarray) -> np.ndarray:
    """All that is needed of the picture behind the game's words: one colour for every square of it."""
    return cv2.resize(prompt, (prompt.shape[1] // CELL, prompt.shape[0] // CELL), interpolation=cv2.INTER_AREA)


def _ease(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


@lru_cache(maxsize=64)
def _veil(cols: int, rows: int, half: float, title: float, height: float) -> np.ndarray:
    """How dense the glass is, one value for 4x4 pixels: it fades out all round, and reaches further beside a long title."""
    x = np.abs((np.arange(cols * 5) + 0.5) * 4 - cols * CELL / 2)
    y = (np.arange(rows * 5) + 0.5) * 4
    down = _ease(y / 10) * (1 - _ease((y - height) / 14))
    veil = np.outer(down, 1 - _ease((x - half) / 70))
    if title > half:
        veil = np.maximum(veil, np.outer(down * (1 - _ease((y - 100) / 24)), 1 - _ease((x - title) / 70)))
    return veil


def _glass(ground: np.ndarray | None, top: float, width: float, half: float, height: float, title: float = 0, dense: float = 1.0) -> QImage:
    """What is behind the call, blurred and dimmed like frosted glass: the colours of the scene stay, letters are gone. A
    plain dark plate would have to be nearly black to hide them, and would stand out. `top` is counted from the top of
    the panel, or from as much higher as the game's words stand lower."""
    cols, rows = round(width / CELL), math.ceil((height + 14) / CELL)
    if ground is None:
        colours = np.full((rows, cols, 3), 16, np.float32)
    else:
        soft = cv2.GaussianBlur(ground.astype(np.float32), (0, 0), 2.2)
        light = soft.max(axis=2, keepdims=True)
        soft *= 74 * (1 - np.exp(-light / 130)) / np.maximum(light, 1)          # never so bright that white letters suffer
        h, w = soft.shape[:2]
        first = 1 + round(top / CELL)                                           # that picture starts one square higher
        colours = soft[np.clip(np.arange(first, first + rows), 0, h - 1)][:, np.clip(np.arange(cols) - (cols - w) // 2, 0, w - 1)]
    colours = np.clip(cv2.resize(colours, (cols * 5, rows * 5), interpolation=cv2.INTER_CUBIC), 0, 255)
    return _image(np.dstack([colours, _veil(cols, rows, half, title, height) * dense * 255]).astype(np.uint8))


def call_box(width: float, grow: float) -> QRectF:
    """Where a call stands in its panel."""
    return QRectF(width / 2 - CALL / 2 * grow, 20 * grow, CALL * grow, 258 * grow)


def alert(p: QPainter, s: Scene, width: float = ALERT[2], grow: float = 1.0, over: bool = True) -> None:
    """The call takes the place of the game's own prompt and hides it: it says the same in fewer words, and the view below
    stays free. Two things have to stay in sight: a prompt nobody knows, and what is over the boss's head when the
    prompt asks for just that. Then the call is a narrow strip right under it. `over` is False where the panel is not on
    top of those words at all. `grow` is the size the player has chosen for the call."""
    a, words = s.alert, s.words if over else None
    if a is None and not s.side:
        return                                          # the last picture is wiped, and that is all
    aside = words is not None and (a is None or not words.spare) or over and a is not None and a.look
    hide = words is not None and not aside
    slim = a is not None and (aside or not a.text)      # nothing to explain, or it is written right above
    top, bottom = (236, 236) if a is None else (38, 168) if slim else (20, 236)
    shift = WORDS_END - top * grow if aside else 0.0
    small = _small(s) if s.side else None
    end = shift + (bottom + (42 if small else 0)) * grow
    if over:
        first = 0.0 if hide else shift + (top - 8) * grow
        half = (CALL if a is not None else small[2] + 60) / 2 * grow
        if hide:                                        # letters of the instruction are 48 apart, those of the title 88
            half, end = max(LINE_HALF + 10, half, min(24 * words.line + 16, 540)), max(SOLID, end)
        lower = LINE_Y[1] - LINE_Y[0] if s.low else 0
        image = _glass(s.ground, first + lower, width, half, end - first, 44 * words.title + 4 if hide else 0, 1.0 if hide else 0.75)
        p.drawImage(QRectF(0, first, image.width() * 4, image.height() * 4), image)
    p.save()
    p.translate(width / 2, shift)
    p.scale(grow, grow)
    p.translate(-CALL / 2, 0)
    if not over:                                        # nobody knows what is behind it there
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(0, 0, 0, 125))
        if a is not None:
            p.drawRoundedRect(QRectF(0, top, CALL, bottom - top), 18, 18)
        if small:
            p.drawRoundedRect(QRectF(CALL / 2 - small[2] / 2 - 20, bottom + 2, small[2] + 40, 42), 12, 12)
    if a is not None:
        _call(p, a, s.t, slim, bottom - 22)
    if small:
        _small_lines(p, s.side[0], bottom + 32, *small)
    p.restore()


def _call(p: QPainter, a: Alert, now: float, slim: bool, low: float) -> None:
    hot = a.kind in ("parry", "dodge", "jump", "break")
    tone = DANGER if hot else YELLOW
    age = now - a.since
    pop = 1.0 + 0.22 * max(0.0, 1 - age / 0.28) if age >= 0 else 1.0
    middle, k = 92, 0.78 if slim else 1.0               # the call itself never moves, whatever comes after it
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(tone)
    # shape as well as colour: a diamond means react to a hit, a circle means a task
    if hot:
        p.drawPolygon(_diamond(66, middle, 56 * k))
    else:
        p.drawEllipse(QPointF(66, middle), 48 * k, 48 * k)
    text(p, 66, middle + 20 * k, _SHAPE.get(a.kind, "!"), 54 * k, WHITE, outline=6)
    number = "" if a.left is None else seconds(a.left)
    room = CALL - 140 - (210 if number else 20)
    size = _fit(a.call, room, 78 if not slim else 62, 40)
    p.save()
    p.translate(140, middle + 28 * k)
    p.scale(pop, pop)
    text(p, 0, 0, a.call, size, WHITE, "l", 8)
    p.restore()
    if number:
        text(p, CALL - 26, middle + 46 * k, number, 124 * k, WHITE if a.phase == "strike" or a.left is None or a.left > 3 else YELLOW, "r", 9)
    if not slim:
        size = _fit(a.text, CALL - 40, 36, 22)
        text(p, CALL / 2, 197, a.text, size, QColor(235, 235, 235), outline=5)
    # the bar closes to the centre: empty means impact
    centre, half = CALL / 2, CALL / 2 - 24
    share = 0.0
    if a.left is not None and a.span:
        share = min(1.0, a.left / a.span) if a.phase != "strike" else min(1.0, a.left / 4)
    p.fillRect(QRectF(centre - half, low, half * 2, 12), QColor(0, 0, 0, 170))
    p.fillRect(QRectF(centre - half * share, low, half * 2 * share, 12), WHITE if a.phase == "strike" else tone)


def _small(s: Scene) -> tuple[str, float, float, list[QImage]]:
    """What the small lines need: the rest of the words, their size, the width of it all and the names of the marked."""
    pictures = [name_image(n) for n in s.names] if s.side[0].startswith("点名") else []
    rest = "".join("    " + line for line in s.side[1:3])
    extra = sum(q.width() + 14 for q in pictures)
    size = _fit(s.side[0] + rest, CALL - 40 - extra, 38, 24)
    return rest, size, _width(s.side[0] + rest, size) + extra, pictures


def _small_lines(p: QPainter, first: str, y: float, rest: str, size: float, total: float, pictures: list[QImage]) -> None:
    colour = DANGER if first.startswith("点名") else YELLOW
    x = CALL / 2 - total / 2
    x += text(p, x, y, first, size, colour, "l", 6)
    for q in pictures:                                  # right behind "点名："
        p.drawImage(QPointF(x + 8, y - 38), q)
        x += q.width() + 14
    text(p, x, y, rest, size, colour, "l", 6)


@lru_cache(maxsize=256)
def _fit(s: str, room: float, largest: int, smallest: int) -> float:
    """The largest type size at which the words fit."""
    size = float(largest)
    while size > smallest and _width(s, size) > room:
        size -= 2
    return size


@lru_cache(maxsize=512)
def _width(s: str, size: float) -> float:
    path = QPainterPath()
    path.addText(0, 0, _font(size), s)
    return path.boundingRect().right()


# ---- what comes next -------------------------------------------------------------------------------


def coming(p: QPainter, s: Scene) -> None:
    """The next attacks as bars that run out, the nearest one large. None of them has been announced by the game yet. Where the
    boss takes one of several, all but the first say so and stand close under it."""
    y = 6.0
    for i, c in enumerate(s.coming[:3]):
        h = 66.0 if i == 0 else 50.0
        y -= 6 if c.instead else 0
        _bar(p, c, y, h, i == 0)
        y += h + 8


def _bar(p: QPainter, c: Coming, y: float, h: float, first: bool) -> None:
    x, w = (4.0, NEXT[2] - 8.0) if first else (34.0, NEXT[2] - 38.0)
    hot, soon = c.kind in ("parry", "dodge", "jump"), c.left < 5
    tone = DANGER if hot else YELLOW
    p.setOpacity(1.0 if first else 0.72)
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(QColor(0, 0, 0, 150))
    p.drawRoundedRect(QRectF(x, y, w, h), 7, 7)
    share = min(1.0, c.left / c.span) if c.span else 0.0
    p.fillRect(QRectF(x + 6, y + h - 11, (w - 12) * share, 6), tone)
    at, r = x + h * 0.44, h * 0.30
    p.setBrush(tone)
    if hot:                                             # the same two shapes as in the call
        p.drawPolygon(_diamond(at, y + h * 0.44, r * 1.15))
    else:
        p.drawEllipse(QPointF(at, y + h * 0.44), r, r)
    text(p, at, y + h * 0.44 + r * 0.42, _SHAPE.get(c.kind, "!"), r * 1.15, WHITE, outline=4)
    due = c.left < 0.5                                  # what follows a task stands there at a tenth of a second until that is done
    number = "随时" if due else str(math.ceil(c.left))
    size = h * (0.50 if due else 0.62)
    used = text(p, x + w - 10, y + h * 0.66, number, size, YELLOW if soon else WHITE, "r", 6)
    room = w - h * 0.86 - used - 24
    start = x + h * 0.86
    if c.instead:
        step = 8 + text(p, start, y + h * 0.60, "或", h * 0.40, YELLOW, "l", 5)
        start, room = start + step, room - step
    name = _fit(c.name, room - (34 if c.heal else 0), int(h * 0.50), 20)
    end = start + text(p, start, y + h * 0.62, c.name, name, WHITE, "l", 5)
    if c.heal:                                          # the group will need a heal
        cx, cy, arm = end + 20, y + h * 0.45, 11.0
        for edge, colour in ((3.0, QColor(0, 0, 0, 220)), (0.0, AGAIN)):
            p.fillRect(QRectF(cx - arm - edge, cy - 4 - edge, 2 * (arm + edge), 8 + 2 * edge), colour)
            p.fillRect(QRectF(cx - 4 - edge, cy - arm - edge, 8 + 2 * edge, 2 * (arm + edge)), colour)
    p.setOpacity(1.0)


# ---- party -----------------------------------------------------------------------------------------


PLACE = {1: QColor("#ffd27a"), 2: QColor("#d5dbe3"), 3: QColor("#d99a6c")}      # gold, silver, bronze
ROLE = {"damage": QColor("#5b8fe0"), "healer": QColor("#6fbf5a"), "tank": QColor("#d08a3a")}


def party(p: QPainter, s: Scene) -> None:
    if len(s.party) > 5:                                # the same two columns of five the game draws
        for i, row in enumerate(s.party[:10]):
            _tile(p, row, 4 + (i // 5) * 163.0, 8 + (i % 5) * 57.0)
        return
    alone = len(s.party) == 1                           # nobody to tell apart by a number
    for i, row in enumerate(s.party):
        _row(p, row, 8 + i * 57.0, "我" if alone and row.me else str(row.number))


def _health_colour(health: float) -> QColor:
    return DANGER if health < 0.30 else YELLOW if health < 0.55 else QColor(235, 235, 235)


def _fallen(p: QPainter, r: Row, x: float, y: float, size: float) -> None:
    """Who is down, and who of them is worth reviving first."""
    text(p, x, y, "先救" if r.first else "倒地", size, YELLOW if r.first else QColor(170, 170, 170), outline=5)


def _place(p: QPainter, r: Row, x: float, y: float, size: float) -> None:
    """His place in the damage ranking."""
    if r.place is not None:
        text(p, x, y, f"伤{r.place}", size, YELLOW if r.first else PLACE.get(r.place, QColor(175, 175, 175)), "r", 4)


def _tile(p: QPainter, r: Row, x: float, y: float) -> None:
    """One of ten players: how much health is left, in the place the game shows it."""
    w, h = 158.0, 50.0
    calm = r.health >= 0.80 and r.marked_for is None and not r.down
    p.setOpacity(0.45 if calm else 1.0)
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(QColor(0, 0, 0, 150))
    p.drawRoundedRect(QRectF(x, y, w, h), 7, 7)
    p.fillRect(QRectF(x + 5, y + 7, 6, h - 14), ROLE.get(r.role, QColor(150, 150, 150)))
    if r.down:
        _fallen(p, r, x + (w / 2 + 4 if r.place is None else 54), y + 37, 32)
        _place(p, r, x + w - 8, y + 35, 26)
    else:
        colour = _health_colour(r.health)
        p.fillRect(QRectF(x + 17, y + h - 17, w - 24, 10), QColor(255, 255, 255, 45))
        p.fillRect(QRectF(x + 17, y + h - 17, (w - 24) * r.health, 10), colour)
        if r.health < 0.80:
            text(p, x + w - 9, y + 30, f"{round(r.health * 100)}", 30, colour, "r", 5)
        if r.me:
            text(p, x + 20, y + 29, "我", 26, SKY, "l", 4)
    if r.marked_for is not None:
        p.setPen(QPen(DANGER, 6))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawRoundedRect(QRectF(x + 1, y + 1, w - 2, h - 2), 7, 7)
    p.setOpacity(1.0)


def _row(p: QPainter, r: Row, y: float, name: str) -> None:
    calm = r.health >= 0.80 and r.marked_for is None and not r.down
    p.setOpacity(0.45 if calm else 1.0)
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(QColor(0, 0, 0, 140))
    p.drawRoundedRect(QRectF(4, y, PARTY[2] - 8, 50), 8, 8)
    text(p, 28, y + 38, name, 36, SKY if r.me else WHITE, outline=5)
    if r.down:
        _fallen(p, r, 150, y + 37, 34)
        _place(p, r, PARTY[2] - 12, y + 36, 30)
    else:
        colour = _health_colour(r.health)
        p.fillRect(QRectF(58, y + 13, 184, 24), QColor(255, 255, 255, 45))
        p.fillRect(QRectF(58, y + 13, 184 * r.health, 24), colour)
        if r.health < 0.55:
            text(p, PARTY[2] - 12, y + 37, f"{round(r.health * 100)}", 34, colour, "r", 5)
        else:
            _place(p, r, PARTY[2] - 12, y + 35, 28)
    if r.marked_for is not None:
        p.setPen(QPen(DANGER, 7))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawRoundedRect(QRectF(5, y + 1, PARTY[2] - 10, 48), 8, 8)
    p.setOpacity(1.0)
