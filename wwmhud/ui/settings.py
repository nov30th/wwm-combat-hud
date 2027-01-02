"""The settings window, in the look that was chosen last. It changes from one to the other while it is open."""

from __future__ import annotations

from pathlib import Path

from .battlefield import Battlefield
from .scroll import Scroll
from .window import Board, Window

Window.DRESSES = {look.LOOK: look for look in (Battlefield, Scroll)}


def SettingsWindow(board: Board, assets: Path) -> Window:  # noqa: N802 - what the program makes is a window
    return Window.DRESSES.get(board.get("look"), Battlefield)(board, assets)
