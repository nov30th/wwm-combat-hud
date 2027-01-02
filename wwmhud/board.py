"""What the settings window sees and changes. A setting is switched in one place only, the entries of the tray menu: the window
flips those, so the two always agree. Only its own look is no business of the menu."""

from __future__ import annotations

import os
from pathlib import Path
from typing import TYPE_CHECKING

from . import ABOUT, VIDEO
from .ui.overlay import NEAR

if TYPE_CHECKING:
    from .app import Program

AREAS = ("strip", "alert", "party", "next")


class Board:
    about = ABOUT

    def __init__(self, program: Program, data: Path):
        self._program, self._data = program, data

    def get(self, name: str):  # noqa: ANN201
        if name == "look":
            return self._kept(name)
        if name in self._program.choices:
            return next((value for value, item in self._program.choices[name].items() if item.isChecked()), self._kept(name))
        return self._program.items[name].isChecked()

    def _kept(self, name: str):  # noqa: ANN202
        """A value that none of the entries stands for, a size somebody has written into the file for example."""
        return self._program.settings.values[name]

    def set(self, name: str, value) -> None:  # noqa: ANN001
        if name == "look":
            self._program.settings.values[name] = value
            self._program.settings.save()
        elif name in self._program.choices:
            self._program.choices[name][value].trigger()
        else:
            self._program.items[name].setChecked(bool(value))

    def can(self, name: str) -> bool:
        return name not in self._program.items or self._program.items[name].isEnabled()

    def do(self, name: str) -> None:
        program = self._program
        if name.startswith("tone "):
            program.listen("#" + name.split()[1])
        elif name == "reset":
            for area in AREAS:
                self.move(area, 0, 0, area == AREAS[-1])
        elif name == "sounds":
            (self._data / "音效").mkdir(parents=True, exist_ok=True)
            os.startfile(self._data / "音效")
        elif name == "data":
            os.startfile(self._data)
        elif name == "film":
            os.startfile(VIDEO)
        else:
            {"save": program._save_moment, "page": program._open_page, "quit": program.app.quit}[name]()

    def offset(self, area: str) -> tuple[float, float]:
        return tuple(self._program.panels[area].offset)

    def move(self, area: str, x: float, y: float, done: bool) -> None:
        """In pixels of a 4K picture, from its usual place. Dropped close to that it goes back there."""
        if self._program.moving:                     # they cannot be dragged in two places at once
            self._program.items["moving"].setChecked(False)
        panels = self._program.panels
        panels[area].offset = (0, 0) if done and max(abs(x), abs(y)) < NEAR else (x, y)
        if done:
            self._program.keep_places()

    def status(self) -> tuple[str, str]:
        return self._program.state

    def notes(self) -> tuple[str, str]:
        return self._program.older, self._program.newer or ""
