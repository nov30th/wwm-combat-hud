"""The party list: health, who is down, and who the boss has marked (red frame)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..layout import PARTY_BAR_X, PARTY_ROW_Y

ROWS = len(PARTY_ROW_Y)


@dataclass(frozen=True)
class MemberReading:
    health: float           # 0..1
    marked: bool
    down: bool
    name: np.ndarray        # the name as drawn by the game


class PartyReader:
    @staticmethod
    def _framed(redness: np.ndarray, top: int) -> bool:
        """A red outline on three sides, clearly redder than what is inside and outside it.
        Red spells and red floors tint everything, so they fail the comparison."""
        lines = (
            redness[top + 30 : top + 75, 652:672].max(axis=1),
            redness[max(0, top - 2) : top + 12, 300:640].max(axis=0),
            redness[top + 106 : top + 122, 300:640].max(axis=0),
        )
        if any(len(line) == 0 for line in lines):
            return False
        weakest = min(float(np.percentile(line, 25)) for line in lines)
        inside = float(np.median(redness[top + 30 : top + 75, 560:640]))
        outside = float(np.median(redness[top + 30 : top + 75, 690:740]))
        return weakest > 45 and weakest - max(inside, outside) > 30

    def read(self, frame: np.ndarray) -> list[MemberReading]:
        """One entry per row in list order; empty when the list is not on screen."""
        f = frame.astype(np.int16)
        b, g, r = f[..., 0], f[..., 1], f[..., 2]
        redness = r - (g + b) // 2
        left, right = PARTY_BAR_X
        members: list[MemberReading] = []
        for y in PARTY_ROW_Y:
            top = y - 83
            badge = frame[y - 78 : y + 20, 24:120].astype(np.float32)
            number = frame[y - 62 : y - 36, 140:168].astype(np.int16)
            # every row has a round cream number badge next to the name
            cream = (number[..., 2] > 150) & (number[..., 2] - number[..., 0] > 30)
            faded = (number[..., 2] > 70) & (number[..., 2] - number[..., 0] > 12)
            if cream.mean() < 0.12 and faded.mean() < 0.12:
                break
            bar = f[y - 3 : y + 4, left:right].mean(axis=0)
            light = bar.mean(axis=1)
            filled = (light > 140) | ((bar[:, 2] > 95) & (bar[:, 2] - bar[:, 1] > 35))
            length = gap = 0
            for on in filled:
                if on:
                    length += 1 + gap
                    gap = 0
                else:
                    gap += 1
                    if gap > 6:
                        break
            down = bool(cream.mean() < 0.12 and badge.max(axis=2).mean() < 95)
            members.append(
                MemberReading(
                    health=0.0 if down else min(1.0, length / (right - left)),
                    marked=self._framed(redness, top),
                    down=down,
                    name=frame[y - 72 : y - 22, 176:470].copy(),
                )
            )
        return members
