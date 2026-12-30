"""Which key a skill is on. Players change their keys, so the overlay reads the small plates the game draws beside the icons."""

from __future__ import annotations

import re
from collections import deque
from typing import Callable

import cv2
import numpy as np

from .vision import darkest

# a letter, a digit or a function key: mouse buttons are drawn as pictures, and longer names do not fit the plate
_KEY = re.compile(r"F1[0-2]|F[1-9]|[A-Z0-9]")
AGREE = 3               # readings in a row, when none was unsure
LAST, MOST = 10, 8      # otherwise so many of the last ten


def read_key(read: Callable[[np.ndarray], tuple[str, float]], plate: np.ndarray) -> str:
    """The key written on a plate, empty when unsure. The recogniser gets the white letters alone: with the scenery that shines
    through and lies round the plate it took an E for something Chinese, and the picture of a mouse for a D."""
    ink = np.clip((darkest(plate).astype(np.float32) - 95) * (255 / 120), 0, 255).astype(np.uint8)[5:43]
    middle = ink.shape[1] // 2
    for half in (19, 28, 36):                        # the game makes the plate as wide as the name: R, F2, F10
        letters = ink[:, middle - half : middle + half]
        if max((letters[:, side] > 128).sum() for side in (0, -1)) < 8:      # no letter is cut
            break
    text, score = read(cv2.copyMakeBorder(cv2.merge([letters] * 3), 5, 5, 40, 40, cv2.BORDER_CONSTANT, value=(0, 0, 0)))
    text = text.strip().upper()
    return text if score >= 0.8 and _KEY.fullmatch(text) else ""


class Keys:
    """The key of every slot. Readings that agree settle one, also when they agree that nothing can be read: the picture of a
    mouse button looks like a 1 now and then, and no name is better than a wrong one. Settled ones are looked at again now
    and then, and when one has changed all are read anew: the player has another character or other settings."""

    def __init__(self) -> None:
        self.names: dict[str, str] = {}
        self.open = True                    # some are not settled
        self._settled: set[str] = set()
        self._last: dict[str, deque[str]] = {}
        self._turn = 0

    def wanted(self, slots: list[str]) -> list[str]:
        """Which plates to read next: all that are not settled, and one of the others."""
        settled, others = [s for s in slots if s in self._settled], [s for s in slots if s not in self._settled]
        self.open, self._turn = bool(others), self._turn + 1
        return others + ([settled[self._turn % len(settled)]] if settled else [])

    def doubt(self) -> None:
        """Read all of them anew. The names stay until something else is read."""
        self.open = True
        self._settled.clear()
        self._last.clear()

    def heard(self, slot: str, name: str) -> bool:
        """Takes one reading, empty when unsure. True when it gives the slot a new name."""
        last = self._last.setdefault(slot, deque(maxlen=LAST))
        last.append(name)
        if slot in self._settled:
            if name == self.names[slot]:
                last.clear()
            elif name or len(last) >= AGREE:             # unsure once or twice: something lies over the plate
                self.doubt()
                self._last[slot] = deque([name], LAST)
            return False
        if "" not in last:
            settled = list(last)[-AGREE:] == [name] * AGREE
        else:
            name = max(last, key=last.count)
            settled = last.count(name) >= MOST
        if not settled:
            return False
        last.clear()
        self._settled.add(slot)
        new = self.names.get(slot) != name
        self.names[slot] = name
        return new
