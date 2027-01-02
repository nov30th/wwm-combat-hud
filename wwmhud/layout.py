"""HUD geometry, measured on 3840x2160 frames and scaled to other sizes.

The game anchors its HUD to screen edges and scales it with the height, or with the
width on screens taller than 16:9, so a region is stored with its anchor and
converted per frame size.
"""

from __future__ import annotations

from dataclasses import dataclass

REF_W, REF_H = 3840, 2160


@dataclass(frozen=True)
class Region:
    """A rectangle in 4K reference pixels. `ax` is the horizontal anchor (0 left, .5 centre, 1 right)."""

    x: int
    y: int
    w: int
    h: int
    ax: float
    ay: float
    shrink: int = 1          # it is handed on so many times smaller

    def on(self, width: int, height: int) -> tuple[int, int, int, int]:
        s = min(width / REF_W, height / REF_H)
        x = width * self.ax + (self.x - REF_W * self.ax) * s
        y = height * self.ay + (self.y - REF_H * self.ay) * s
        return round(x), round(y), round(self.w * s), round(self.h * s)


# Every region the reader looks at. Nothing outside these is ever copied.
SKILLS = Region(2740, 1380, 1040, 740, 1.0, 1.0)
BUFFS = Region(1440, 1760, 960, 300, 0.5, 1.0)
PROMPT = Region(1400, 280, 1040, 520, 0.5, 0.0)
BOSS = Region(1100, 0, 1840, 300, 0.5, 0.0)
PARTY = Region(160, 1320, 760, 760, 0.0, 1.0)
METER = Region(3270, 310, 540, 540, 1.0, 0.0)
LAMP = Region(60, 1120, 700, 140, 0.0, 0.5)           # a row that only the fight with 天禄 has
FIELD = Region(480, 240, 2880, 1080, 0.5, 0.5, 2)     # the scene itself, only while something in it has to be found

REGIONS: dict[str, Region] = {
    "skills": SKILLS,
    "buffs": BUFFS,
    "prompt": PROMPT,
    "boss": BOSS,
    "party": PARTY,
    "meter": METER,
    "lamp": LAMP,
    "field": FIELD,
}

# Slot centres inside SKILLS.
SLOTS: dict[str, tuple[int, int]] = {
    "Q": (356, 463),
    "E": (471, 346),
    "Z": (586, 463),
    "TAB": (471, 577),
    "1": (619, 188),
    "2": (732, 72),
    "3": (848, 188),
    "4": (732, 303),
}
# The game can also show the weapon's skills in a row of smaller tiles, with the two charges above it and the keys below.
ROW: dict[str, tuple[int, int]] = {"Q": (200, 603), "E": (333, 603), "TAB": (465, 603)}
ROW_SIZE, ROW_KEYS = 0.72, 682
# The dungeon's own ability sometimes shows left of the cluster, outside SKILLS on x.
DEW_X = (756, 790, 823, 857, 891)
DEW_Y = 546
PAGE_DOTS = ((959, 173), (959, 199))
WHEEL_BARS = ((964, 460), (964, 595))
RING = (732, 188)
# A setting shows both pages of mystic arts at once: the first page then stands this much left of the second.
WHEEL_STEP = 534
# Where the game writes the key of a slot.
LABELS: dict[str, tuple[int, int]] = {
    "Q": (258, 463),
    "E": (471, 250),
    "1": (621, 250),
    "2": (732, 113),
    "3": (843, 250),
    "4": (732, 361),
}

# Buff row inside BUFFS: icons sit on a lattice centred on the screen.
BUFF_CENTRE_X = 479.6
BUFF_HALF_PITCH = 34.35
BUFF_PIVOT_Y = 137.0

# Prompt line inside PROMPT. Where a boss has a bar of its own under the health bar, prompts stand 200 px lower.
LINE_CX, LINE_Y = 519, (140, 340, 300)   # as usual, under a second bar of the boss, and under the number of barrels of 容鸢
LINE_HALF = 430

# Party rows inside PARTY.
PARTY_ROW_Y = (173, 288, 403, 518, 634)
PARTY_BAR_X = (136, 650)

# Ten players: two columns of five tiles inside PARTY. The block sits at one of two heights.
RAID_AT = (20, (166, 248))
RAID_TILE = (318, 87)
RAID_STEP = (328.4, 99.0)
