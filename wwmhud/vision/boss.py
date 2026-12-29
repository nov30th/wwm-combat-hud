"""The boss bars: health, and the stamina bar under it (气). An empty stamina bar glows orange while the boss is exhausted."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

BAR_WIDTH = 1366
STAMINA_BELOW = 27      # rows from the middle of the health bar to the middle of the stamina bar


@dataclass(frozen=True)
class BossReading:
    health: float
    stamina: float | None   # None when something covers the bar
    exhausted: bool


class BossReader:
    def read(self, frame: np.ndarray) -> BossReading | None:
        f = frame[84:176, 100:1600].astype(np.int16)
        b, g, r = f[..., 0], f[..., 1], f[..., 2]
        red = (r > 165) & (g < 125) & (b < 130) & (r - g > 75)
        # the bar's left end sways by a few pixels; look for a solid red row starting there
        starts = red[:50, 6:62]
        rows = starts.sum(axis=1)
        solid = np.flatnonzero(rows >= max(8, int(rows.max()) - 3))
        if rows.max() < 10:
            return None
        y = int(np.median(solid))
        columns = np.flatnonzero(red[y])
        if len(columns) == 0 or columns[0] > 62:
            return None
        x0 = int(columns[0])
        row = red[max(0, y - 3) : y + 4].mean(axis=0) > 0.5
        length = gap = 0
        for on in row[x0 : x0 + BAR_WIDTH]:
            if on:
                length += 1 + gap
                gap = 0
            else:
                gap += 1
                if gap > 12:
                    break
        if length < 8:
            return None
        sy = y + STAMINA_BELOW
        bar = f[sy - 4 : sy + 5, x0 : x0 + BAR_WIDTH]
        if bar.shape[0] < 9 or bar.shape[1] < BAR_WIDTH - 40:
            return None
        # orange, not the pink of the ropes: green clearly above blue. It pulses, so the limits are low.
        glow = bar[:, 40:260]
        warm = (glow[..., 1] - glow[..., 0] >= 12) & (glow[..., 2] - glow[..., 1] >= 20) & (glow[..., 2] > 85)
        glowing = bool(warm.any(axis=0).mean() > 0.70)
        cool = (bar.min(axis=2) > 95) & (bar[..., 0] >= bar[..., 2] - 12)
        filled = cool.mean(axis=0) > 0.5
        n = gap = 0
        for on in filled:
            if on:
                n += 1 + gap
                gap = 0
            else:
                gap += 1
                if gap > 10:
                    break
        exhausted = glowing and n <= 14              # with a few percent left the empty track glows the same way
        # pink ropes over both bars: the boss cannot be hurt and the stamina cannot be read
        pink = (r[y - 14 : y + 44, x0 : x0 + BAR_WIDTH] > 200) & (np.abs(g - b)[y - 14 : y + 44, x0 : x0 + BAR_WIDTH] < 22) & (g[y - 14 : y + 44, x0 : x0 + BAR_WIDTH] > 95)
        roped = pink[[0, 1, 2, -3, -2, -1]].mean() > 0.35 if pink.shape[0] >= 50 else False
        stamina = None if roped else (0.0 if exhausted else min(1.0, n / BAR_WIDTH))
        return BossReading(min(1.0, length / BAR_WIDTH), stamina, exhausted and not roped)
