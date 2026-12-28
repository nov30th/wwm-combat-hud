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
    ("dodge", r"躲避|躲开|闪避|闪开|避开|dodge|evade|avoid", "躲开"),
    ("attack", r"打断|interrupt", "打断"),
    ("attack", r"击倒|击破|击杀|击碎|摧毁|消灭|defeat|destroy|break|kill|knock", "快打"),
    ("interact", r"使用|奏响|敲击|盖住|拾取|点击|开启|use|play|cover|pick up|interact", ""),
]


@dataclass(frozen=True)
class Meaning:
    kind: str        # parry, dodge, move, heal, attack, interact, info
    call: str        # shown large
    say: str         # spoken; empty = stay silent
    text: str        # the instruction as read, corrected when it is a known one


def _plain(s: str) -> str:
    return re.sub(r"[\s·.,，。!！?？:：、]", "", s).lower()


class PromptBook:
    def __init__(self, path: Path):
        self.known: dict[str, dict] = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
        self.plain = {_plain(k): k for k in self.known}

    def explain(self, title: str, text: str, score: float) -> Meaning:
        plain = _plain(text)
        match = self.plain.get(plain)
        if match is None and len(plain) >= 5:
            best, key = max(((SequenceMatcher(None, plain, k).ratio(), k) for k in self.plain), default=(0.0, ""))
            # some instructions differ by one word that changes everything, so only near-identical ones count
            if best >= 0.88 and sum(SequenceMatcher(None, plain, k).ratio() >= best - 0.06 for k in self.plain) == 1:
                match = self.plain[key]
        if match is not None:
            entry = self.known[match]
            return Meaning(entry["kind"], entry["call"], entry.get("say", entry["call"]), match)
        clean_title = title.strip("·. ")
        for kind, pattern, call in _KEYWORDS:
            if re.search(pattern, text, re.IGNORECASE):
                return Meaning(kind, call or clean_title or "注意", (call if score > 0.8 else ""), text)
        return Meaning("info", clean_title or "注意", "", text)
