"""Runs every reader on one frame. Input: the few HUD regions, already at 4K scale."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .vision.boss import BossReader, BossReading
from .vision.buffs import BuffReader, BuffReading
from .vision.digits import DigitReader
from .vision.party import MemberReading, PartyReader
from .vision.prompt import PromptReader, PromptReading
from .vision.slots import SkillsReading, SlotReader


@dataclass
class HudReading:
    t: float
    skills: SkillsReading | None = None
    buffs: list[BuffReading] | None = None      # None: this region was not read this time
    prompt: PromptReading | None = None
    prompt_read: bool = False
    boss: BossReading | None = None
    boss_read: bool = False
    party: list[MemberReading] | None = None
    extras: dict = field(default_factory=dict)


class HudReader:
    def __init__(self, assets: Path):
        data = np.load(assets / "hud.npz")
        self.slots = SlotReader(DigitReader(data["cooldown"], str(data["cooldown_labels"])))
        self.buffs = BuffReader({k: data[f"plate_{k}"] for k in ("blue", "red", "gold")}, data["stack"], str(data["stack_labels"]))
        self.prompt = PromptReader(data["ornament"])
        self.boss = BossReader()
        self.party = PartyReader()

    def read(self, regions: dict[str, np.ndarray], t: float) -> HudReading:
        out = HudReading(t)
        if "skills" in regions:
            out.skills = self.slots.read(regions["skills"])
        if "buffs" in regions:
            out.buffs = self.buffs.read(regions["buffs"])
        if "prompt" in regions:
            out.prompt, out.prompt_read = self.prompt.read(regions["prompt"]), True
        if "boss" in regions:
            out.boss, out.boss_read = self.boss.read(regions["boss"]), True
        if "party" in regions:
            out.party = self.party.read(regions["party"])
        return out
