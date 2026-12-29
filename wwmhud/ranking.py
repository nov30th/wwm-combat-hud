"""Who deals how much damage: the names in the game's ranking panel matched to the party list."""

from __future__ import annotations

import re
from difflib import SequenceMatcher
from typing import Callable

import numpy as np

from .vision.text import ink_of, still_there, tight

ALIKE = 0.66


def is_damage(title: str) -> bool:
    """The panel has several pages; what somebody healed or endured says nothing about his damage."""
    return "害" in title[:2] or "damage" in title.lower() and not re.search("taken|受", title.lower())


def _same(short: str, full: str) -> float:
    a, b = (re.sub(r"\W", "", s) for s in (short, full))
    if re.search(r"…|\.\.|⋯|···", short):
        b = b[: len(a)]                              # long names are cut off in the panel
    return SequenceMatcher(None, a, b).ratio() if a and b else 0.0


def places(ranked: list[str], members: list[str]) -> list[int | None]:
    """The place of every member of the party, None for those the panel does not show."""
    out: list[int | None] = [None] * len(members)
    score = [[_same(r, m) for m in members] for r in ranked]
    taken: set[int] = set()
    for place, row in sorted(enumerate(score), key=lambda e: -max(e[1], default=0.0)):
        free = [(s, i) for i, s in enumerate(row) if i not in taken]
        best, who = max(free, default=(0.0, -1))
        twins = sum(s >= best - 0.01 for s, _ in free)
        if best >= ALIKE and twins == 1:             # two people with the same beginning: better no place than a wrong one
            out[who] = place + 1
            taken.add(who)
    # a name with a rare character may be misread, but the last one left over belongs to the last place left over
    rest = [p for p in range(1, len(ranked) + 1) if p not in out]
    if len(ranked) == len(members) and len(rest) == 1:
        out[out.index(None)] = rest[0]
    return out


class Names:
    """Reads name pictures and remembers them: most of them are the same for a whole evening. Empty when unsure."""

    def __init__(self, read: Callable[[np.ndarray], tuple[str, float]]):
        self._read = read
        self._known: list[tuple[np.ndarray, str]] = []

    def __call__(self, picture: np.ndarray) -> str:
        mark = ink_of(picture)
        for old, text in self._known:
            if still_there(old, mark) > 0.93 and still_there(mark, old) > 0.93:
                return text
        text, score = self._read(tight(picture))
        if score < 0.9 or not text:
            return ""
        self._known = [*self._known[-39:], (mark, text)]
        return text
