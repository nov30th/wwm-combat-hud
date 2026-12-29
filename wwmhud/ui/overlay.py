"""Three small click-through windows that float over the game."""

from __future__ import annotations

import ctypes
from ctypes import wintypes
from typing import Callable

from PySide6.QtCore import QPoint, Qt
from PySide6.QtGui import QColor, QMouseEvent, QPainter, QPen
from PySide6.QtWidgets import QWidget

from ..capture import Rect
from ..layout import LINE_Y, REF_H, REF_W
from ..tracker import Scene
from . import paint

PANELS: dict[str, tuple[tuple[int, int, int, int], Callable[[QPainter, Scene], None], str]] = {
    "strip": (paint.STRIP, paint.strip, "技能和 buff"),
    "alert": (paint.ALERT, paint.alert, "Boss 提示"),
    "party": (paint.PARTY, paint.party, "队伍"),
}


LOWER = LINE_Y[1] - LINE_Y[0]

_user = ctypes.WinDLL("user32", use_last_error=True)
_user.SetWindowDisplayAffinity.argtypes = [wintypes.HWND, wintypes.DWORD]
SHOWN_IN_RECORDINGS, LEFT_OUT = 0x00, 0x11


class Panel(QWidget):
    def __init__(self, name: str, offset: tuple[int, int]):
        super().__init__(None)
        self.name = name
        self.rect4k, self.draw, self.title = PANELS[name]
        self.offset = offset                  # moved by the player, in 4K pixels
        self.scene: Scene | None = None
        self.factor = 1.0
        self.unit = 1.0
        self.moving = False
        self._grab: QPoint | None = None
        self._empty = True
        self.private = False                  # left out of recordings and screenshots; off unless the player asks
        self._apply_flags()

    def _apply_flags(self) -> None:
        flags = Qt.WindowType.FramelessWindowHint | Qt.WindowType.WindowStaysOnTopHint | Qt.WindowType.Tool | Qt.WindowType.WindowDoesNotAcceptFocus
        if not self.moving:
            flags |= Qt.WindowType.WindowTransparentForInput
        self.setWindowFlags(flags)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating)
        self.setWindowTitle("wwm-hud " + self.name)
        self._apply_privacy()                 # new flags mean a new window, which starts out visible to recorders

    def _apply_privacy(self) -> None:
        _user.SetWindowDisplayAffinity(int(self.winId()), LEFT_OUT if self.private else SHOWN_IN_RECORDINGS)

    def set_private(self, on: bool) -> None:
        self.private = on
        self._apply_privacy()

    def set_moving(self, on: bool) -> None:
        self.moving = on
        self._apply_flags()
        self.show()
        self.update()

    def place(self, area: Rect, scale: float) -> None:
        """Keep the panel at its spot over the game picture, whatever its size or monitor."""
        x, y, w, h = area
        unit = h / REF_H
        rx, ry, rw, rh = self.rect4k
        cx = x + w / 2 + (rx + rw / 2 - REF_W / 2 + self.offset[0]) * unit
        # with a second bar of the boss the game's words stand lower: never cover them
        lower = LOWER if self.name == "alert" and self.scene is not None and self.scene.low else 0
        cy = y + (ry + rh / 2 + self.offset[1] + lower) * unit
        self.unit, self.factor = unit, unit * scale
        size = round(rw * self.factor), round(rh * self.factor)
        spot = round(cx - size[0] / 2), round(cy - size[1] / 2), *size
        if spot != (self.x(), self.y(), self.width(), self.height()):
            self.setGeometry(*spot)

    def show_scene(self, scene: Scene) -> None:
        empty = {
            "strip": not (scene.cells or scene.chips),
            "alert": scene.alert is None and not scene.side,
            "party": not scene.party,
        }[self.name]
        self.scene = scene
        if not (empty and self._empty):       # nothing before, nothing now: skip the repaint
            self.update()
        self._empty = empty

    def paintEvent(self, _event: object) -> None:  # noqa: N802 - Qt name
        p = QPainter(self)
        p.setRenderHints(QPainter.RenderHint.Antialiasing | QPainter.RenderHint.SmoothPixmapTransform)
        p.scale(self.factor, self.factor)
        if self.scene is not None:
            self.draw(p, self.scene)
        if self.moving:
            p.setPen(QPen(QColor("#56b4e9"), 6, Qt.PenStyle.DashLine))
            p.setBrush(QColor(20, 60, 90, 90))
            p.drawRect(3, 3, self.rect4k[2] - 6, self.rect4k[3] - 6)
            paint.text(p, self.rect4k[2] / 2, self.rect4k[3] / 2, f"拖动：{self.title}", 34)
        p.end()

    def mousePressEvent(self, e: QMouseEvent) -> None:  # noqa: N802
        self._grab = e.globalPosition().toPoint()

    def mouseMoveEvent(self, e: QMouseEvent) -> None:  # noqa: N802
        if self._grab is None or not self.moving:
            return
        spot = e.globalPosition().toPoint()
        step = spot - self._grab
        self._grab = spot
        unit = max(self.unit, 0.1)              # the place depends on the game's size only, not on the panel's
        self.offset = (self.offset[0] + step.x() / unit, self.offset[1] + step.y() / unit)
        self.move(self.pos() + step)

    def mouseReleaseEvent(self, _e: QMouseEvent) -> None:  # noqa: N802
        self._grab = None
