"""Runs every reader on one frame. Input: the few HUD regions, already at 4K scale."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .vision.boss import BossReader, BossReading
from .vision.buffs import BuffReader, BuffReading
from .vision.digits import DigitReader
from .vision.meter import MeterReader, MeterReading
from .vision.party import MemberReading, PartyReader, RaidReader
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
    meter: MeterReading | None = None
    extras: dict = field(default_factory=dict)


class HudReader:
    def __init__(self, assets: Path):
        data = np.load(assets / "hud.npz")
        self.slots = SlotReader(DigitReader(data["cooldown"], str(data["cooldown_labels"])))
        self.buffs = BuffReader({k: data[f"plate_{k}"] for k in ("blue", "red", "gold")}, data["stack"], str(data["stack_labels"]))
        self.prompt = PromptReader(data["ornament"])
        self.boss = BossReader(data["diamond"], data["clock"], data["clock_numbers"])
        self.party, self.raid = PartyReader(data["badges"], data["appointed"]), RaidReader()
        self.meter = MeterReader(data["meter"])
        self._five, self._turn = False, 0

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
        if "meter" in regions:
            out.meter = self.meter.read(regions["meter"])
        if "party" in regions:
            # looking for the ten-player list costs time; while five rows are on screen it can wait
            self._turn += 1
            if self.raid.at is not None or not self._five or self._turn % 30 == 0:
                out.party = self.raid.read(regions["party"])
            if not out.party and self.raid.at is None:
                out.party = self.party.read(regions["party"])
                self._five = len(out.party) >= 2
        return out
