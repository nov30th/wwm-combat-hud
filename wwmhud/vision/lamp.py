"""流萤灯, the lamp in the fight with 天禄: a row at the left edge with its name, a green bar and a percentage. When it goes out
the group is as good as lost, and somebody has to feed it all the time. The length of the bar says enough."""

from __future__ import annotations

import numpy as np

LEFT, RIGHT, TOP, BOTTOM = 90, 575, 86, 106             # the bar inside the region LAMP
GAP = 4                                                 # so many dark columns end it


def read(row: np.ndarray) -> float | None:
    """How much light is left, 0 to 1. None when the row is not on the screen."""
    icon = row[78:116, 30:70].reshape(-1, 3).mean(0)
    if icon[1] - max(icon[0], icon[2]) < 22 or row[66:80, LEFT:RIGHT].mean() > 110:
        return None
    dark = row[TOP:BOTTOM, LEFT:RIGHT].max(2).mean(0) < 105
    run = np.convolve(dark, np.ones(GAP), "valid") == GAP
    return float(np.argmax(run)) / (RIGHT - LEFT) if run.any() else 1.0
