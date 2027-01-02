"""A made-up fight for the preview in the settings window. It yields real scenes, so the preview is drawn by the very code that
draws in the game: what it shows is what there will be."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from ..course import Coming
from ..tracker import Alert, Cell, Chip, Row, Scene, Words

LOOP = 32.0                             # seconds, then it begins again
# when it lands, seconds of warning, kind, call, how to do it, as the list of the next moves calls it, does the group need a heal
ATTACKS = (
    (6.0, 4.6, "parry", "连卸三下", "大红圈连砸三下，条快满时来第一下", "连卸三下", False),
    (14.0, 4.8, "heal", "躲黄光 抬血", "先离开黄光；条走完前全员掉血，马上抬血", "躲黄光", True),
    (22.0, 4.4, "jump", "三段跳", "金圈扩到脚边再跳，躲过地上的水环", "三段跳", False),
    (29.5, 4.6, "move", "集合分摊", "头上有标记的站中间，其他人靠过去", "集合分摊", True),
)
# key: picture, cooldown, when it is pressed
SKILLS = {("hand0", "Q"): ("fan_q", 20, (3.0, 24.0)), ("hand0", "E"): ("fan_e", 0, ()), ("hand1", "Q"): ("umbrella_q", 30, (9.0,)), ("hand1", "E"): ("umbrella_e_on", 0, ()),
          ("mystic", "1"): ("mystic_1", 11, (0.2, 11.6, 22.9)), ("mystic", "2"): ("mystic_2", 12, (16.0,)), ("mystic", "3"): ("mystic_3", 20, (7.0,)), ("mystic", "4"): ("mystic_4", 25, (14.5,))}
BUFFS = (("zengshang", "增伤·霖", 12.0, (3.4, 24.4), None, True), ("qianshi", "千莳余响", 60.0, (-22.0,), None, True), ("yishui", "易水", 12.0, (0.0, 11.0, 22.0), 5, False))


def _wound(now: float) -> float:
    """The health of number 4, who is hit by the parry and by the jump, and healed after a while."""
    return float(np.interp(now, (0, 4.0, 4.6, 6.0, 6.15, 9, 16.0, 16.8, 22.0, 22.15, 26, LOOP), (0.41, 0.44, 1, 1, 0.52, 0.47, 0.49, 1, 1, 0.50, 0.38, 0.41)))


class Demo:
    def __init__(self, assets: Path):
        def picture(folder: str, name: str) -> np.ndarray:
            # from memory, because OpenCV itself does not find folders with Chinese names
            found = cv2.imdecode(np.frombuffer((assets / folder / f"{name}.png").read_bytes(), np.uint8), cv2.IMREAD_UNCHANGED)
            return found if found.shape[2] == 3 else (found[..., :3] * (found[..., 3:] / 255.0)).astype(np.uint8)       # on black, as in the game

        self.skills = {key: picture("skills", name) for key, (name, _, _) in SKILLS.items()}
        self.buffs = {name: picture("buffs", name) for name, *_ in BUFFS}

    def scene(self, t: float) -> Scene:
        """What there is to see `t` seconds after the start; the times in it are those of `t` as well."""
        now, began = t % LOOP, t - t % LOOP
        held = "hand1" if 8.4 <= now < 11.5 else "hand0"
        cells = []
        for (group, key), (_, length, pressed) in SKILLS.items():
            left = max([p + length - now for p in pressed if p <= now] + [p + length - now - LOOP for p in pressed if p > now] + [0.0])
            done = max([p + length for p in pressed if p + length <= now] + [-1e9])
            cells.append(Cell(key, group, "cooldown" if left > 0 else "ready", left, length or None, self.skills[group, key], group in (held, "mystic"),
                              good=(group, key) == ("hand0", "Q") and left <= 0 and 21.5 < now < 24.0, popped_at=began + done if done > -1e8 else None, label=key))
        chips = []
        for name, title, length, begins, stacks, important in BUFFS:
            left = max([b + length - now for b in begins if b <= now] + [0.0])
            if left > 0:
                chips.append(Chip(name, title, self.buffs[name], left, stacks, "gold", important))
        alert = words = None
        for lands, span, kind, call, tip, _, _ in ATTACKS:
            if lands - span <= now < lands + 1.1:
                strike = now >= lands
                alert = Alert(call, tip, kind, "strike" if strike else "windup", None if strike else lands - now, span, began + lands - span)
                words = Words(True, 0, 12)
        ahead = sorted(((lands - span - now) % LOOP, kind, name, heal) for lands, span, kind, _, _, name, heal in ATTACKS)
        coming = [Coming(name, kind, left, 9.0 if i == 0 else 20.0, heal) for i, (left, kind, name, heal) in enumerate(ahead[:3])]
        low = 0.34 * max(0.0, 1 - abs(now - 15.2) / 3.0) + 0.30 * max(0.0, 1 - abs(now - 30.6) / 2.4)
        wound = _wound(now)
        party = [Row(n, min(1.0, max(0.08, full - low * hurt)) if n != 4 else min(wound, max(0.08, full - low * hurt)), 2.0 if n == 4 and 25.0 < now < 29.5 else None, False, n == 1, None, role)
                 for n, full, hurt, role in ((1, 1.0, 1.0, "healer"), (2, 0.96, 1.5, "tank"), (3, 0.88, 1.2, "damage"), (4, 0.93, 1.9, "damage"), (5, 1.0, 1.1, "damage"))]
        return Scene(t, True, cells, chips, alert, party=party, own=party[0], healer=True, dew=min(5.0, 1.2 + now % 11 * 0.55), held_since=began + (8.4 if held == "hand1" else 11.5 if now >= 11.5 else -9.0), words=words, coming=coming)

    def example(self, area: str, t: float) -> Scene:
        """The same fight for a closer look at one area: it waits where there is nothing to see of it just now."""
        now, began = t % LOOP, t - t % LOOP
        if area == "alert" and not any(lands - span <= now < lands - 0.05 for lands, span, *_ in ATTACKS):
            nearest = min(ATTACKS, key=lambda a: (a[0] - a[1] - now) % LOOP)
            now = nearest[0] - nearest[1] + 0.3         # the next call, just announced
        elif area == "party" and _wound(now) > 0.54:
            now = 3.9 if now < 7 else 15.9
        return self.scene(began + now)
