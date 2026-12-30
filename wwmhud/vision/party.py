"""The party list: health, who is down, and who the boss has marked (red frame).

Five players are drawn as rows with a thin health bar, ten as two columns of coloured tiles
(blue damage, green healer, brown tank) whose filled width is the health."""

from __future__ import annotations

from dataclasses import dataclass, replace

import cv2
import numpy as np

from ..layout import PARTY_BAR_X, PARTY_ROW_Y, RAID_AT, RAID_STEP, RAID_TILE

ROWS = len(PARTY_ROW_Y)
BADGE = 0.7             # how alike a number has to be: real ones reach 0.9, scenery stays below 0.6
FALLEN = 22             # it stands so much lower in the row of a player who is down, which has no health bar
_Y, _X = np.mgrid[0:86, 0:86]
# The ring of the badge with the role. It is opaque; inside and round it the ground shines through, and over a red floor
# there is more red in a healer's badge than green.
BADGE_RING = np.abs(np.hypot(_X - 44, _Y - 41.5) - 30.5) < 2.5


@dataclass(frozen=True)
class MemberReading:
    health: float           # 0..1
    marked: bool
    down: bool
    name: np.ndarray        # the name as drawn by the game
    sure: bool = True       # False: health could not be read (a flash or a spell covers it)
    role: str = ""          # damage, healer or tank; empty when it cannot be told
    me: bool | None = None  # None: judge by the colour of the name


class PartyReader:
    """Five players. A row counts only when its own number is there: curtains, wood and lamps are cream as well."""

    def __init__(self, badges: np.ndarray, appointed: np.ndarray):
        self.badges = badges
        self.appointed = appointed                   # 指定承伤, written over name and bar when the boss picks his target

    def _numbered(self, frame: np.ndarray, i: int) -> str:
        """Is this row's number there, and is it that of a standing or of a fallen player?"""
        y = PARTY_ROW_Y[i]
        area = cv2.cvtColor(frame[y - 73 : y - 25 + FALLEN, 129:177], cv2.COLOR_BGR2GRAY)
        _, score, _, (_, lower) = cv2.minMaxLoc(cv2.matchTemplate(area, self.badges[i], cv2.TM_CCOEFF_NORMED))
        if score < BADGE:
            return ""
        return "up" if lower <= 6 else "down" if lower >= FALLEN - 3 else ""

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

    @staticmethod
    def _role(frame: np.ndarray, y: int) -> str:
        """From the badge left of the name: blue for damage, green for healers, red for tanks, grey for the fallen."""
        c = frame[y - 70 : y + 16, 28:114][BADGE_RING].astype(np.int16)
        coloured = (np.ptp(c, axis=1) > 45) & (c.max(axis=1) > 90)
        b, g, r = c.T
        blue = float((coloured & (b > r + 25)).mean())
        green = float((coloured & (g > r + 25) & (g > b + 15)).mean())
        red = float((coloured & (r > g + 35) & (r > b + 25)).mean())
        if green > 0.35:
            return "healer"
        if blue > 0.6:
            return "damage"
        return "tank" if red > 0.35 and max(blue, green) < 0.1 else ""

    def read(self, frame: np.ndarray) -> list[MemberReading]:
        """One entry per row in list order; empty when the list is not on screen."""
        f = frame.astype(np.int16)
        b, g, r = f[..., 0], f[..., 1], f[..., 2]
        # a golden frame round a row is only the team-mate the player has selected
        redness = r - (g + b) // 2 - 2 * np.maximum(0, g - b)
        left, right = PARTY_BAR_X
        members: list[MemberReading] = []
        numbered = [self._numbered(frame, i) for i in range(ROWS)]
        rows = max((i + 1 for i, there in enumerate(numbered) if there), default=0)
        if sum(map(bool, numbered)) < max(2, rows / 2):
            return []                                # nobody plays in a party of one
        for i, y in enumerate(PARTY_ROW_Y[:rows]):
            top = y - 83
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
            hidden = numbered[i] != "up"             # something lies over this row
            if length == 0 and not hidden:
                row = cv2.cvtColor(frame[y - 68 : y + 14, 190:454], cv2.COLOR_BGR2GRAY)
                hidden = float(cv2.matchTemplate(row, self.appointed, cv2.TM_CCOEFF_NORMED).max()) > 0.7
            down = numbered[i] == "down"
            lower = FALLEN if down else 0
            members.append(
                MemberReading(
                    health=0.0 if down else min(1.0, length / (right - left)),
                    marked=self._framed(redness, top),
                    down=down,
                    name=frame[y - 72 + lower : y - 22 + lower, 176:470].copy(),
                    sure=not hidden,
                    role="" if hidden or down else self._role(frame, y),
                )
            )
        return members


ROLES = ("damage", "healer", "tank")


def _tints(f: np.ndarray) -> np.ndarray:
    """0 = none, else 1 + index into ROLES. Hue only: tiles are see-through, so their brightness follows the scene."""
    f = f.astype(np.float32)
    b, g, r = f[..., 0], f[..., 1], f[..., 2]
    out = np.zeros(b.shape, np.uint8)
    out[(b > 50) & (b - r > 0.33 * b) & (b - g > 0.12 * b)] = 1
    out[(g > 45) & (g - b > 0.25 * g) & (g - r > 0.12 * g)] = 2
    out[(r > 60) & (r - b > 0.42 * r) & (r - g > 0.14 * r) & (g - b > 0.12 * r)] = 3
    return out


# How bright a filled tile is, by role. On an empty tile the role's watermark has the same hue but stays far below.
_FILLED = (95, 78, 92)
_SEEN_ROWS, _SEEN_COLUMNS = slice(24, 64), slice(24, 200)      # where the name stands inside a tile


class RaidReader:
    """Ten players. Finds the block of tiles once, then reads it in place."""

    def __init__(self) -> None:
        self.at: tuple[int, int] | None = None
        self._forget()

    def _forget(self) -> None:
        self._lost = self._seen = 0
        self._warmth = np.zeros(10)                     # how orange each name is compared with others of its role
        self._roles = [0] * 10                          # 1 + index into ROLES, once a tile was at least half full
        self._other = [0] * 10
        self._framed_for = [0] * 10
        self._letters: list[np.ndarray | None] = [None] * 10

    @staticmethod
    def _tile(at: tuple[int, int], i: int) -> tuple[int, int]:
        return round(at[0] + (i // 5) * RAID_STEP[0]), round(at[1] + (i % 5) * RAID_STEP[1])

    @staticmethod
    def _score(frame: np.ndarray, at: tuple[int, int]) -> float:
        """Coloured where tiles start, not coloured in the thin gaps between them."""
        w, h = RAID_TILE
        on, gaps = [], []
        for i in range(10):
            x, y = RaidReader._tile(at, i)
            tile = _tints(frame[y + 10 : y + h - 10 : 9, x + 8 : x + 60 : 4])
            on.append(max((tile == k).mean() for k in (1, 2, 3)) > 0.5)
            if i % 5 < 4:
                gaps.append(float((_tints(frame[y + h + 6 : y + h + 7, x + 8 : x + 208 : 4]) > 0).mean()))
        return float(np.mean(on)) - float(np.mean(gaps))

    def _still_there(self, frame: np.ndarray, at: tuple[int, int]) -> bool:
        """The names stand where they stood. Colour cannot tell: after a heavy hit all ten tiles are empty."""
        known = [(i, m) for i, m in enumerate(self._letters) if m is not None]
        if len(known) < 5:
            return self._score(frame, at) > 0.2
        found = 0
        for i, letters in known:
            x, y = self._tile(at, i)
            light = frame[y : y + RAID_TILE[1], x : x + RAID_TILE[0]][_SEEN_ROWS, _SEEN_COLUMNS].mean(axis=2)
            found += float(light[letters].mean() - np.median(light)) > 16
        return found >= 0.5 * len(known)

    def _remember_names(self, frame: np.ndarray, at: tuple[int, int], members: list[MemberReading]) -> None:
        for i, m in enumerate(members):
            if not m.sure or m.marked or m.health < 0.7:
                continue
            x, y = self._tile(at, i)
            light = frame[y : y + RAID_TILE[1], x : x + RAID_TILE[0]][_SEEN_ROWS, _SEEN_COLUMNS].mean(axis=2)
            letters = light > np.median(light) + 40
            if 80 < letters.sum() < 0.35 * letters.size:
                self._letters[i] = letters

    def _find(self, frame: np.ndarray) -> tuple[int, int] | None:
        if self.at is not None:
            return self.at if self._still_there(frame, self.at) else None
        places = [(RAID_AT[0] + dx, y + dy) for y in RAID_AT[1] for dx in (-8, 8) for dy in (-10, -5, 0, 5, 10)]
        score, place = max((self._score(frame, a), a) for a in places)
        return self._align(frame, place) if score > 0.5 else None

    @staticmethod
    def _align(frame: np.ndarray, near: tuple[int, int]) -> tuple[int, int]:
        """Put the block exactly on the edges of the tiles; the red frames are only a few pixels wide."""
        reach = 18
        tops = [near[1] + round(i * RAID_STEP[1]) for i in range(5)]
        best_x = best_y = (-9.0, 0)
        for d in range(-reach, reach + 1):
            x = near[0] + d
            if x >= 7:
                edge = np.concatenate([frame[t + 25 : t + 60 : 3, x - 7 : x + 7] for t in tops])
                on = _tints(edge) > 0
                best_x = max(best_x, (float(on[:, 9:].mean() - on[:, :5].mean()), x))
            edge = [frame[t + d - 7 : t + d + 7, near[0] + 40 : near[0] + 100 : 3] for t in tops]
            on = np.mean([_tints(e) > 0 for e in edge], axis=(0, 2))
            best_y = max(best_y, (float(on[9:].mean() - on[:5].mean()), near[1] + d))
        return best_x[1], best_y[1]

    def _read_tile(self, frame: np.ndarray, at: tuple[int, int], i: int) -> MemberReading:
        w, h = RAID_TILE
        x, y = self._tile(at, i)
        tile = frame[y : y + h, x : x + w]
        # three thin bands, because names, a microphone and small badges each hide a different part
        bands = [tile[a:b, 5 : w - 5] for a, b in ((6, 16), (h // 2 - 9, h // 2 + 1), (h - 16, h - 6))]
        tints = [_tints(band) for band in bands]
        light = [band.max(axis=2) for band in bands]
        dark = np.sum([(v < 75).mean(axis=0) > 0.5 for v in light], axis=0)
        kind = self._roles[i]
        health = self._length(tints, light, dark, kind) if kind else 0.0
        if health < 0.05:                               # empty, or the role is not known yet, or somebody else
            lengths = [self._length(tints, light, dark, k) for k in (1, 2, 3)]
            kind = self._role(i, lengths)
            health = lengths[kind - 1] if kind else 0.0
        else:
            self._other[i] = 0
        name = frame[y + 20 : y + h - 16, x + 22 : x + 250]
        ink = name[::2, ::2].max(axis=2).astype(np.int16)
        lettering = float((ink > np.median(ink) + 60).mean())         # names of the fallen fade
        bright = self._framed(frame, x, y)
        marked = bright or (self._framed_for[i] > 0 and self._still_framed(frame, x, y))
        self._framed_for[i] = 20 if bright else max(0, self._framed_for[i] - 1)          # readings, a good second
        edge = np.concatenate([bands[0], bands[2]]).astype(np.int16)
        glowing = marked and float((edge[..., 2] - np.maximum(edge[..., 0], edge[..., 1]) > 60).mean()) > 0.4
        down = health < 0.02 and lettering < 0.012 and not marked
        if health < 0.02 and not down:
            # alive with next to nothing left, unless a flash lies over the tile
            covered = float(np.median(np.concatenate([v[:, : w // 2].ravel() for v in light]))) > 125
            sure = not covered and not glowing
            health = 0.01 if sure else 0.0
        else:
            sure = not glowing                          # the first moment of a mark paints the tile red
        return MemberReading(
            health=health,
            marked=marked,
            down=down,
            name=name.copy(),
            sure=sure,
            role=ROLES[kind - 1] if kind and not glowing else "",
        )

    @staticmethod
    def _length(tints: list[np.ndarray], light: list[np.ndarray], dark: np.ndarray, kind: int) -> float:
        """How far the tile is filled from its left end, 0..1. Two of the three bands have to agree on each column,
        or one when the others are hidden behind something bright such as the leader's flag. Empty means dark."""
        on = np.sum([((t == kind) & (v >= _FILLED[kind - 1])).mean(axis=0) > 0.5 for t, v in zip(tints, light)], axis=0)
        filled = (on >= 2) | ((on >= 1) & (dark == 0))
        length = gap = 0
        for column, on in enumerate(filled):
            if on:
                length, gap = column + 1, 0
            else:
                gap += 1
                if gap > (40 if 0 < column < 90 and length else 24):
                    break
        return 1.0 if length > len(filled) * 0.965 else length / len(filled)

    def _role(self, i: int, lengths: list[float]) -> int:
        """A player's role does not change in a fight; golden or blue scenery behind an empty tile must not do it."""
        best = int(np.argmax(lengths)) + 1
        known = self._roles[i]
        if known and best != known and lengths[best - 1] >= 0.5 and lengths[known - 1] < 0.05:
            self._other[i] += 1
            if self._other[i] >= 6:                     # somebody else stands here now
                self._roles[i], self._letters[i] = best, None
        else:
            self._other[i] = 0
            if not known and lengths[best - 1] >= 0.5:
                self._roles[i] = best
        return self._roles[i] or (best if lengths[best - 1] > 0 else 0)

    @staticmethod
    def _framed(frame: np.ndarray, x: int, y: int) -> bool:
        """A strong red or pink line on all four sides. Floors and spells never draw all four."""
        w, h = RAID_TILE
        sides = (
            frame[y - 6 : y + 5, x + 30 : x + w - 10].astype(np.int16),
            frame[y + h - 5 : y + h + 6, x + 30 : x + w - 10].astype(np.int16),
            frame[y + 12 : y + h - 12, max(0, x - 6) : x + 5].astype(np.int16).swapaxes(0, 1),
            frame[y + 12 : y + h - 12, x + w - 5 : x + w + 6].astype(np.int16).swapaxes(0, 1),
        )
        for side in sides:
            red = side[..., 2] - np.maximum(side[..., 0], side[..., 1])
            if float(((red > 70) & (side[..., 2] > 150)).any(axis=0).mean()) < 0.7:
                return False
        return True

    @staticmethod
    def _still_framed(frame: np.ndarray, x: int, y: int) -> bool:
        """The frame pulses, and in between it is much weaker: enough to say that a mark goes on, not that one begins,
        because a red flash over the whole screen looks the same for a moment."""
        w, h = RAID_TILE
        a = frame[y - 5 : y + h + 5, max(0, x - 5) : x + w + 5].astype(np.int16)
        red = a[..., 2] - (a[..., 0] + a[..., 1]) // 2 - 2 * np.maximum(0, a[..., 1] - a[..., 0])
        sides = red[:11, 25:-25].max(axis=0), red[-11:, 25:-25].max(axis=0), red[17:-17, :11].max(axis=1), red[17:-17, -11:].max(axis=1)
        weakest = min(float(np.percentile(side, 30)) for side in sides)
        return weakest > 40 and weakest - float(np.percentile(red[21:-21, 25:-25], 60)) > 30

    def read(self, frame: np.ndarray) -> list[MemberReading]:
        place = self._find(frame)
        if place is None:
            self._lost += 1
            if self._lost > 30:
                self.at = None
                self._forget()
            return []
        self.at, self._lost = place, 0
        members = [self._read_tile(frame, place, i) for i in range(10)]
        if self._seen % 8 == 0:
            self._judge_names(frame, place, members)
            self._remember_names(frame, place, members)
        self._seen += 1
        own = int(np.argmax(self._warmth))
        if self._warmth[own] < 0.5:
            own = -1
        return [replace(m, me=i == own) for i, m in enumerate(members)]

    def _judge_names(self, frame: np.ndarray, at: tuple[int, int], members: list[MemberReading]) -> None:
        """The player's own name is orange, all others are white. In a small picture the thin strokes blend with the
        tile behind them; how much is taken from the damage dealers' names, of which there are always several."""
        found: dict[int, float] = {}
        for i, m in enumerate(members):
            if not m.role or m.marked or m.health < 0.9:
                continue
            x, y = self._tile(at, i)
            name = frame[y + 38 : y + 66, x + 26 : x + 250].astype(np.int16)
            red = name[..., 2]
            letters = red > max(150.0, float(np.median(red)) + 55)
            if letters.sum() < 25:
                continue
            found[i] = float(np.median((red - name[..., 0])[letters]))
        plain = sorted(v for i, v in found.items() if members[i].role == "damage")
        if len(plain) < 3:
            return
        white, orange = 10.0, 85.0                      # red minus blue of the two lettering colours
        tile = {"damage": -75.0, "healer": 20.0, "tank": 90.0}
        blend = min(0.8, max(0.0, (white - float(np.median(plain[:-1]))) / (white - tile["damage"])))
        for i, value in found.items():
            usual = (1 - blend) * white + blend * tile[members[i].role]
            warmth = (value - usual) / ((1 - blend) * (orange - white))      # 0 for white, 1 for orange
            self._warmth[i] = warmth if self._seen == 0 else 0.7 * self._warmth[i] + 0.3 * warmth
