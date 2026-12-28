"""Drawing the three panels. Everything is in 4K reference pixels; the window scales the painter.

One rule everywhere: bright means it can be pressed. Red is only used for danger.
"""

from __future__ import annotations

import math

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QFont, QImage, QPainter, QPainterPath, QPen, QPolygonF

from ..tracker import Alert, Cell, Chip, Row, Scene

# panel rectangles on a 3840x2160 picture: x, y, w, h
STRIP = (1390, 1500, 1060, 256)
ALERT = (1480, 676, 880, 262)
PARTY = (930, 1040, 330, 296)

WHITE, SKY, YELLOW, ORANGE, DANGER = QColor("#ffffff"), QColor("#56b4e9"), QColor("#f0e442"), QColor("#e69f00"), QColor("#ff5a30")
PLATE = QColor(0, 0, 0, 135)
_FONT = "Microsoft YaHei UI"


def _font(size: float, bold: bool = True) -> QFont:
    f = QFont(_FONT)
    f.setPixelSize(int(size))
    f.setBold(bold)
    return f


def text(p: QPainter, x: float, y: float, s: str, size: float, colour: QColor = WHITE, align: str = "c", outline: float = 5) -> float:
    """Outlined text on a baseline. Returns its width."""
    font = _font(size)
    path = QPainterPath()
    path.addText(0, 0, font, s)
    width = path.boundingRect().right()
    left = x - (width / 2 if align == "c" else width if align == "r" else 0)
    path.translate(left, y)
    p.setPen(QPen(QColor(0, 0, 0, 230), outline, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin))
    p.setBrush(Qt.BrushStyle.NoBrush)
    p.drawPath(path)
    p.fillPath(path, colour)
    return width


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
    alpha = np.clip((f.max(axis=2) - 120) / 90, 0, 1)
    columns = np.flatnonzero((alpha > 0.6).sum(axis=0) >= 2)
    right = int(columns[-1]) + 8 if len(columns) else name.shape[1]
    return _image(np.dstack([f, alpha * 255]).astype(np.uint8)[:, :right])


# ---- skill strip -----------------------------------------------------------------------------------


def _diamond(cx: float, cy: float, r: float) -> QPolygonF:
    return QPolygonF([QPointF(cx, cy - r), QPointF(cx + r, cy), QPointF(cx, cy + r), QPointF(cx - r, cy)])


def _cell(p: QPainter, c: Cell, cx: float, cy: float, size: float, now: float) -> None:
    mystic = c.group == "mystic"
    r = size / 2
    lit = c.state in ("ready", "again")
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
        pop = 1.0 + 0.30 * (1 - (now - c.popped_at) / 0.35)
    if c.picture is not None:
        s = size * pop * (1.0 if not mystic else 1.12)
        p.drawImage(QRectF(cx - s / 2, cy - s / 2, s, s), skill_image(c.picture, mystic, lit))
    if lit:
        fresh = c.popped_at is not None and 0 <= now - c.popped_at < 1.5
        p.setPen(QPen(ORANGE if c.state == "again" else WHITE, 8 if c.state == "again" or fresh else 3))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawPolygon(_diamond(cx, cy, r * pop))
    if c.state == "cooldown":
        colour = YELLOW if c.left < 3 else WHITE
        text(p, cx, cy + size * 0.20, seconds(c.left), size * 0.56, colour, outline=7)
    elif c.state == "again":
        text(p, cx, cy + size * 0.12, "再按", size * 0.33, ORANGE, outline=7)
    elif c.state == "blocked":
        p.setPen(QPen(QColor(190, 190, 190, 210), 6))
        p.drawLine(QPointF(cx - r * 0.42, cy - r * 0.42), QPointF(cx + r * 0.42, cy + r * 0.42))
    if c.effect is not None and c.effect > 0:           # the buff this skill gives is up, whoever cast it
        text(p, cx + r * 0.62, cy - r * 0.52, seconds(c.effect), size * 0.32, SKY, outline=6)
    text(p, cx - r * 0.72, cy + r * 0.92, c.key, size * 0.24, QColor(230, 230, 230), outline=4)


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
    held: dict[str, bool] = {}
    for c in s.cells:
        if c.group == "mystic":
            _cell(p, c, mystic[c.key], top + 6, 88, now)
        elif (c.group, c.key) in slots:
            _cell(p, c, slots[c.group, c.key], top, 116, now)
            held[c.group] = c.held
    for group, on in held.items():
        x0, x1 = slots[group, "Q"] - 50, slots[group, "E"] + 50
        if on:
            p.fillRect(QRectF(x0, 240, x1 - x0, 6), WHITE)
        else:
            text(p, (x0 + x1) / 2, 252, "TAB", 24, QColor(200, 200, 200), outline=4)
    # dew over the first weapon
    if s.dew is not None and ("hand0" in held):
        enough = s.dew >= 2.95
        x0, step = slots["hand0", "Q"] - 58, 50.0
        for i in range(5):
            fill = min(max(s.dew - i, 0), 1)
            p.fillRect(QRectF(x0 + i * step, 84, step - 6, 12), QColor(0, 0, 0, 150))
            p.fillRect(QRectF(x0 + i * step, 84, (step - 6) * fill, 12), QColor("#6ff0b0") if enough else QColor("#7d93a5"))


# ---- boss alert ------------------------------------------------------------------------------------

_SHAPE = {"parry": "卸", "dodge": "躲", "move": "走", "heal": "奶", "attack": "打", "interact": "!", "info": "!", "break": "竭", "soon": "!"}


def alert(p: QPainter, s: Scene) -> None:
    a: Alert | None = s.alert
    y_side = 40.0
    if a is not None:
        hot = a.kind in ("parry", "dodge") or a.kind == "break"
        tone = DANGER if hot else YELLOW
        age = s.t - a.since
        pop = 1.0 + 0.22 * max(0.0, 1 - age / 0.28) if age >= 0 else 1.0
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(0, 0, 0, 125))
        p.drawRoundedRect(QRectF(0, 0, ALERT[2], 196), 18, 18)
        p.setBrush(tone)
        # shape as well as colour: a diamond means react to a hit, a circle means a task
        if hot:
            p.drawPolygon(_diamond(66, 70, 56))
        else:
            p.drawEllipse(QPointF(66, 70), 48, 48)
        text(p, 66, 90, _SHAPE.get(a.kind, "!"), 54, WHITE, outline=6)
        number = "" if a.left is None else seconds(a.left)
        room = ALERT[2] - 140 - (210 if number else 20)
        size = 78.0
        while size > 40 and _width(a.call, size) > room:
            size -= 4
        p.save()
        p.translate(140, 98)
        p.scale(pop, pop)
        text(p, 0, 0, a.call, size, WHITE, "l", 8)
        p.restore()
        if number:
            text(p, ALERT[2] - 26, 116, number, 124, WHITE if a.phase == "strike" or a.left is None or a.left > 3 else YELLOW, "r", 9)
        size = 34.0
        while size > 22 and _width(a.text, size) > ALERT[2] - 60:
            size -= 2
        text(p, ALERT[2] / 2, 160, a.text, size, QColor(235, 235, 235), outline=5)
        # the bar closes to the centre: empty means impact
        middle, half = ALERT[2] / 2, ALERT[2] / 2 - 24
        share = 0.0
        if a.left is not None and a.span:
            share = min(1.0, a.left / a.span) if a.phase != "strike" else min(1.0, a.left / 4)
        p.fillRect(QRectF(middle - half, 176, half * 2, 12), QColor(0, 0, 0, 170))
        p.fillRect(QRectF(middle - half * share, 176, half * 2 * share, 12), WHITE if a.phase == "strike" else tone)
        y_side = 232.0
    if s.side:
        line = "    ".join(s.side[:3])
        size = 38.0
        while size > 24 and _width(line, size) > ALERT[2] - 40:
            size -= 2
        marked = next((r for r in s.party if r.marked_for is not None and r.name is not None), None)
        picture = name_image(marked.name) if marked is not None and sum(r.marked_for is not None for r in s.party) == 1 else None
        extra = picture.width() + 16 if picture is not None else 0
        total = _width(line, size) + extra
        left = ALERT[2] / 2 - total / 2
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(0, 0, 0, 125))
        p.drawRoundedRect(QRectF(left - 20, y_side - 40, total + 40, 54), 12, 12)
        width = text(p, left, y_side, line, size, DANGER if marked is not None else YELLOW, "l", 6)
        if picture is not None:
            p.drawImage(QPointF(left + width + 16, y_side - 38), picture)


def _width(s: str, size: float) -> float:
    path = QPainterPath()
    path.addText(0, 0, _font(size), s)
    return path.boundingRect().right()


# ---- party -----------------------------------------------------------------------------------------


def party(p: QPainter, s: Scene) -> None:
    for i, row in enumerate(s.party[:10]):
        _row(p, row, 8 + i * 57.0)


def _row(p: QPainter, r: Row, y: float) -> None:
    calm = r.health >= 0.80 and r.marked_for is None and not r.down
    p.setOpacity(0.45 if calm else 1.0)
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(QColor(0, 0, 0, 140))
    p.drawRoundedRect(QRectF(4, y, PARTY[2] - 8, 50), 8, 8)
    text(p, 28, y + 38, str(r.number), 36, SKY if r.me else WHITE, outline=5)
    if r.down:
        text(p, 170, y + 37, "倒地", 34, QColor(170, 170, 170), outline=5)
    else:
        colour = DANGER if r.health < 0.30 else YELLOW if r.health < 0.55 else QColor(235, 235, 235)
        p.fillRect(QRectF(58, y + 13, 184, 24), QColor(255, 255, 255, 45))
        p.fillRect(QRectF(58, y + 13, 184 * r.health, 24), colour)
        if r.health < 0.55:
            text(p, PARTY[2] - 12, y + 37, f"{round(r.health * 100)}", 34, colour, "r", 5)
    if r.marked_for is not None:
        p.setPen(QPen(DANGER, 7))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawRoundedRect(QRectF(5, y + 1, PARTY[2] - 10, 48), 8, 8)
    p.setOpacity(1.0)
