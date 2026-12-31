"""What a boss prompt asks for, in a word. Unknown bosses work too: the instruction itself is classified."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from difflib import SequenceMatcher
from pathlib import Path

# First match wins. Chinese client first, then the global one.
_KEYWORDS: list[tuple[str, str, str]] = [
    ("parry", r"卸势|卸去|卸掉|化解|deflect|parry", "卸势"),
    ("heal", r"治疗|救治|heal|restore", "治疗"),
    ("move", r"远离|拉开距离|离开|散开|stay away|keep away|move away|spread|distance", "远离"),
    ("move", r"集合|靠近|分摊|gather|stack|share", "集合"),
    ("jump", r"跳跃|跳过|跳起|jump", "跳"),
    ("dodge", r"躲避|躲开|闪避|闪开|避开|dodge|evade|avoid", "躲开"),
    ("attack", r"转火|switch target|focus", "转火"),
    ("attack", r"打断|interrupt", "打断"),
    ("attack", r"击倒|击破|击杀|击碎|摧毁|消灭|defeat|destroy|break|kill|knock", "快打"),
    ("interact", r"使用|奏响|敲击|盖住|拾取|点击|开启|use|play|cover|pick up|interact", ""),
]


@dataclass(frozen=True)
class Stage:
    """What to do once the line is full: many attacks ask for one thing first and another after that."""

    kind: str
    call: str
    say: str = ""
    tip: str = ""
    after: float | None = None    # seconds from the full line to the hit; the game often shows nothing by then
    lead: float = 0.0             # say it this much before the line is full
    die: int = 0                  # which of the dice says where to go for it, counted from 1
    count: bool = False           # say the last seconds before it, although nobody has to dodge or parry
    then: Stage | None = None     # what comes after that; its own times count from the end of this one

    @classmethod
    def of(cls, entry: dict | None) -> Stage | None:
        return cls(**{**entry, "then": cls.of(entry.get("then"))}) if entry else None


@dataclass(frozen=True)
class Meaning:
    kind: str        # parry, dodge, jump, move, heal, attack, interact, info
    call: str        # shown large
    say: str         # spoken; empty = stay silent
    text: str        # the instruction as read, corrected when it is a known one
    tip: str = ""    # how to do it, shown instead of the instruction the game shows anyway
    key: str = ""    # what its wind-up time is remembered by; empty when that time varies
    then: Stage | None = None
    early: float = 0.0   # the hit comes this long before the line is full
    comes: float | None = None   # the game shows it for a moment only; what it announces comes so long after it appears
    count: bool = True   # False: how long the line takes says nothing about what to do
    beep: bool = False   # worth a beep although there is nothing to deflect, dodge or jump
    wide: int = 0        # letters of a title that is longer than the panel
    look: bool = False   # what it asks for stands high in the scene, often right behind these words
    dice: int = 0        # so many dice say which ground to go to
    own: bool = False    # they are over the player's head, not over the boss
    throw: float = 0.0   # they are always thrown again so long after the prompt appears
    beads: float = 0.0   # so long after it appears bombs go off; five rounds agreed within a fifth of a second
    sure: bool = False   # a known prompt, and which one is beyond doubt: nothing more to read
    doubt: bool = False  # looks like a known prompt with something over it, or its title is still missing
    known: str = ""      # which of the known prompts it is: its words, behind the title where they alone say too little


def _alike(a: str, b: str) -> float:
    return SequenceMatcher(None, a, b).ratio()


def _plain(s: str) -> str:
    return re.sub(r"[\s·.,，。!！?？:：、]", "", s).lower()


class PromptBook:
    def __init__(self, path: Path):
        self.known: dict[str, dict] = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
        self.plain = {_plain(k): k for k in self.known}

    def windups(self) -> dict[str, float]:
        out = {}
        for line, entry in self.known.items():
            for title, e in [("", entry), *entry.get("titles", {}).items()]:
                if "windup" in e:
                    out[self._key(line, title)] = float(e["windup"])
        return out

    def phrases(self) -> list[str]:
        """Everything the known prompts can say."""
        out = []
        for entry in self.known.values():
            for e in (entry, *entry.get("titles", {}).values(), {**entry, **entry.get("healer", {})}):
                out.append(e.get("say", e["call"]))
                while e := e.get("then"):
                    out.append(e.get("say", ""))
        return [p for p in dict.fromkeys(out) if p]

    def levels(self) -> dict[str, str]:
        """How bad it is not to follow a call, for the tone before it. Where prompts share their words the worst one counts."""
        order, out = ("notice", "danger", "deadly"), {}
        for entry in self.known.values():
            for e in (entry, *entry.get("titles", {}).values(), {**entry, **entry.get("healer", {})}):
                first = True
                while e:
                    said = e.get("say", e["call"] if first else "")
                    level = "deadly" if re.search("团灭|即死|全灭", e.get("tip", "")) else "danger" if e["kind"] in ("parry", "dodge", "jump") else "notice"
                    if said:
                        out[said] = max(out.get(said, "notice"), level, key=order.index)
                    e, first = e.get("then"), False
        return out

    @staticmethod
    def _key(line: str, title: str = "") -> str:
        return f"{title}|{line}" if title else line

    def needs_title(self, text: str, score: float) -> bool:
        """Unknown lines are shown with their title; a few known ones mean different things under different titles."""
        line = self._find("", text)
        return line is None or "titles" in self.known[line]

    def _entry(self, line: str, title: str) -> tuple[dict, str, bool]:
        entry = self.known[line]
        named = {t: _alike(_plain(title), t) for t in entry.get("titles", {})}
        best = max(named, key=named.get, default="")
        if best and named[best] >= (0.5 if len(best) > 2 else 0.6):      # one letter of two is a coincidence
            return entry["titles"][best], self._key(line, best), True
        return entry, self._key(line), not named

    def _find(self, title: str, text: str) -> str | None:
        plain = _plain(text)
        match = self.plain.get(plain)
        if match is None and len(plain) >= 5:
            best, key = max(((_alike(plain, k), k) for k in self.plain), default=(0.0, ""))
            # some instructions differ by one word that changes everything, so only near-identical ones count
            if best >= 0.88 and sum(_alike(plain, k) >= best - 0.06 for k in self.plain) == 1:
                match = self.plain[key]
        if match is None and len(_plain(title)) >= 2:
            # half covered words and a title, each of them only partly readable, still settle it together
            head = _plain(title)
            ranked = sorted(
                ((max((_alike(head, _plain(t)) for t in [*e.get("title", []), *e.get("titles", {})]), default=0.0), _alike(plain, _plain(k)) if plain else 0.0, k) for k, e in self.known.items()),
                key=lambda r: r[0] + r[1], reverse=True,
            )
            by_title, by_text, key = ranked[0]
            clear = len(ranked) < 2 or by_title + by_text - ranked[1][0] - ranked[1][1] > 0.25
            # long instructions scroll through a window, so often only their end is there; a few prompts are a title alone
            piece = len(plain) < max(4, 0.6 * len(_plain(key))) or _plain(key) == head
            if clear and (by_title >= 0.75 and by_text >= 0.4 or by_title >= 0.6 and by_text >= 0.55 or by_title >= 0.9 and piece):
                match = key
        return match

    def explain(self, title: str, text: str, score: float, healer: bool = False) -> Meaning:
        match = self._find(title, text)
        if match is not None:
            entry, key, sure = self._entry(match, title)
            if healer:
                entry = {**entry, **entry.get("healer", {})}         # some tasks are for one role only
            return Meaning(
                entry["kind"], entry["call"], entry.get("say", entry["call"]), match, entry.get("tip", ""),
                "" if entry.get("varies") else key, Stage.of(entry.get("then")),
                entry.get("early", 0.0), entry.get("comes"), entry.get("count", True), entry.get("beep", False), entry.get("wide", 0), entry.get("look", False),
                entry.get("dice", 0), entry.get("own", False), entry.get("throw", 0.0), entry.get("beads", 0.0), sure, not sure, key,
            )
        clean_title = title.strip("·. ")
        doubt = score < 0.9 or any(_alike(_plain(text), k) >= 0.5 for k in self.plain)
        for kind, pattern, call in _KEYWORDS:
            if re.search(pattern, text, re.IGNORECASE):
                return Meaning(kind, call or clean_title or "注意", (call if score > 0.8 else ""), text, key=self._key(text, clean_title), doubt=doubt)
        return Meaning("info", clean_title or "注意", "", text, key=self._key(text, clean_title), doubt=doubt)
