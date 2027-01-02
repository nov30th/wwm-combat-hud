"""What a boss prompt asks for, in a word. Unknown bosses work too: the instruction itself is classified."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from difflib import SequenceMatcher
from pathlib import Path

# First match wins. Chinese client first, then the global one: there "skill" holds "kill", and a boss that "gathers power" asks
# for nothing, but the spaces between words are often lost, so a word may begin right behind another.
_KEYWORDS: list[tuple[str, str, str]] = [
    ("parry", r"卸势|卸去|卸掉|化解|deflect|parry", "卸势"),
    ("attack", r"打断|interrupt", "打断"),
    ("heal", r"治疗|救治|heal(?!th|ed|er|ing)|restore", "治疗"),
    ("move", r"散开|spread out", "分散"),
    ("move", r"远离|拉开距离|离开|away from|stay away|keep away|move away|spread(?!s|ing)|distance", "远离"),
    ("move", r"集合|靠近|分摊|gather(?!s|ed|ing)|stack(?!s|ed)|share(?!d|s)|split the", "集合"),
    ("jump", r"跳跃|跳过|跳起|jump", "跳"),
    ("dodge", r"躲避|躲开|闪避|闪开|避开|dodge|evade|avoid", "躲开"),
    ("dodge", r"leave the .*(?:area|zone|circle|range)|get out of", "躲开"),
    ("attack", r"集火|focus(?:ed)? ?fire", "快打"),
    ("attack", r"转火|switch target|focus", "转火"),
    ("attack", r"击倒|击破|击杀|击碎|摧毁|消灭|defeat(?!ed)|destroy(?!s|ed)|(?<!out)break(?!s|ing)|(?<!s)kill(?!ed|s)|knock (?:down|over)", "快打"),
    ("move", r"分散(?!的|在|伤害|火力|注意)", "分散"),           # 集合分散伤害！ asks for the opposite
    ("interact", r"解救|营救|rescue|trapped", "救队友"),
    ("interact", r"使用|奏响|敲击|盖住|拾取|点击|开启|(?<!will )\buse\b|\bplay\b|(?<!re)(?<!dis)cover(?!ed|s)|pick up|interact", ""),
]
# What a clause forbids is not asked for: "Cannot Deflect! Dodge or Jump!", 无法通过卸势化解，注意躲避！
_CLAUSES = re.compile(r"[，。！？；,.!?;]+")
_BAN = re.compile(r"(?:无法|不可|不能|不要|切勿|请勿|禁止|\bcan\s*not|\bcan[’']t|\bunable\s*to|\bdo(?:es)?\s*n[o’']t|\bdo\s*not|\bnever\b).*", re.IGNORECASE)
# ... unless the clause tells what happens otherwise, 若无法卸势，将被击飞！ 不能打断则团灭！, and not what the attack does: 无法卸势并将会击飞玩家！
_IF = re.compile(r"若|如果|假如|倘|\bif\b", re.IGNORECASE)
_ELSE = re.compile(r"(?<![否规原法准])则|^(?:(?!并|且|的).)*?(?:将[会受被]|就会|会受到|会被)")
_HOPELESS = re.compile(r"\bun(?:avoid|dodg|parr|deflect|interrupt)\w*", re.IGNORECASE)


def _asked(text: str) -> tuple[str, bool]:
    """The words without what they forbid, and whether that is to deflect."""
    left, banned = [], ""
    for clause in _CLAUSES.split(text):
        ban = _BAN.search(clause)
        if ban and not _IF.search(clause[: ban.start()]) and not _ELSE.search(ban.group()):
            clause, banned = clause[: ban.start()], banned + ban.group()
        left.append(_HOPELESS.sub(" ", clause))
    return "，".join(left), bool(re.search(r"卸|化解|deflect|parr", banned, re.IGNORECASE))


@dataclass(frozen=True)
class Stage:
    """What to do once the line is full: many attacks ask for one thing first and another after that."""

    kind: str
    call: str
    say: str = ""
    tip: str = ""
    after: float | None = None    # seconds to this hit from the one before; the game often shows nothing by then
    lead: float = 0.0             # say it this much before the line is full
    die: int = 0                  # which of the dice says where to go for it, counted from 1
    count: bool = False           # say the last seconds before it, although nobody has to dodge or parry
    then: Stage | None = None     # what comes after that; its own times count from the end of this one
    art: str = ""                 # one of the player's own arts is wanted for it: its tile lights up
    deadly: bool = False          # the gravest tone, also where its tip does not say that it kills
    sealed: bool = False          # lasts as long as the player's skills are locked, however long that is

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
    art: str = ""        # one of the player's own arts is wanted for it: its tile lights up
    fight: str = ""      # the boss, where more than his prompts has to be watched
    known: str = ""      # which of the known prompts it is: its words, behind the title where they alone say too little
    done: Stage | None = None    # what comes when the group has solved a task: the game takes the prompt away before its line is full
    least: float = 0.0   # no group solves it in less; gone sooner it was ended by something else


def _alike(a: str, b: str) -> float:
    return SequenceMatcher(None, a, b).ratio()


def _plain(s: str) -> str:
    return re.sub(r"[\s·.,，。!！?？:：、]", "", s).lower()


SCROLLS = 32                            # letters; a longer line of the global client moves through its window


def _shared(a: str, b: str) -> list:
    """The pieces two words or lines have in common."""
    return SequenceMatcher(None, a, b, autojunk=False).get_matching_blocks()


def _named(read: str, title: str) -> bool:
    """Is it that title? The names of players get into what was read, and the ends of a long one are cut off."""
    whole = max(p.size for p in _shared(read, title))
    if len(title) < 10:                              # Master, and the next boss has a Blade Master
        return _alike(read, title) >= 0.8 or len(title) >= 8 and whole >= 0.9 * len(title)
    return whole >= 0.8 * len(title) or len(read) >= 14 and whole >= 0.8 * len(read)


def _fit(read: str, line: str) -> tuple[float, float]:
    """How much of what was read belongs to the line, and how much of the line was read. Nothing when the rest of it asks for
    something else: a player's name may get into a line, but "Jump to avoid the attack!" is not "Avoid the attack!"."""
    both, rest, at = 0, [], 0
    for p in _shared(read, line):
        if p.size >= 3:
            both, at, rest = both + p.size, p.a + p.size, [*rest, read[at : p.a]]
    rest = " ".join([*rest, read[at:]])
    if re.search(r"cannot|cant|unableto|donot|dont|never", rest) or any(re.search(pattern, rest) for _, pattern, _ in _KEYWORDS):
        return 0.0, 0.0
    return both / len(read), both / len(line)


class PromptBook:
    """`english` holds the words of the global client: for a fight that both have, which Chinese prompt it is; the others whole."""

    def __init__(self, path: Path, english: Path | None = None):
        self._home: dict[str, dict] = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
        abroad = json.loads(english.read_text(encoding="utf-8")) if english is not None and english.exists() else {}
        self._new: dict[str, dict] = abroad.get("new", {})
        # title and line as that client writes them, and the words under which the entry stands
        rows = [*abroad.get("same", ()), *((t, line, t, line) for line, e in self._new.items() for t in [*e.get("title", []), *e.get("titles", {})])]
        self._abroad = [(_plain(title), _plain(line), *words) for title, line, *words in rows]
        self.speak(False)

    def speak(self, english: bool) -> None:
        """Which client the game is."""
        self.english = english
        self.known = {**self._home, **self._new} if english else self._home
        self.plain = {_plain(k): k for k in self.known}

    def _settle(self, title: str, text: str) -> tuple[str, str, bool] | None:
        """Which of the global client's prompts it is: its title, empty when another one stands there; the words its entry is kept
        under, the Chinese ones for a fight both clients have; and whether its line was seen. The line decides. One title stands
        over two lines that ask for different things, and one line says the same under many titles."""
        head, line, ranked = _plain(title), _plain(text), []
        for its_title, its_line, *words in self._abroad:
            named = len(head) >= 5 and _named(head, its_title)
            if named and not its_line:
                ranked.append((True, 2.0, *words, True))
            if not its_line or len(line) < 4:
                continue
            read, seen = _fit(line, its_line)
            long = len(its_line) > SCROLLS
            alone = len(line) >= (22 if long else 10) and read >= 0.85 and seen >= (0.35 if long else 0.85)
            if alone or named and ((read >= 0.5 and seen >= 0.3 or len(line) >= 10 and its_line.endswith(line)) if long else seen >= 0.8):
                likeness = max(_alike(line, its_line), read if long else 0.0)
                ranked.append((alone, likeness + (0.5 + 0.5 * _alike(head, its_title) if named else 0.0), words[0] if named else "", words[1], True))
        if not ranked and len(line) < 4:             # nothing but a title: only if no other one could be meant
            meant = [words for its_title, _, *words in self._abroad if len(head) >= 5 and (_alike(head, its_title) >= 0.85 or _named(head, its_title))]
            if len(meant) == 1 and _alike(head, _plain(next(t for t, _, *w in self._abroad if w == meant[0]))) >= 0.85:
                return *meant[0], False
        return max(ranked)[2:] if ranked else None   # a line that fits by itself comes before one that only fits the title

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
                for e in (e.get("then"), e.get("done")):
                    while e:
                        out.append(e.get("say", ""))
                        e = e.get("then")
        return [p for p in dict.fromkeys(out) if p]

    def levels(self) -> dict[str, str]:
        """How bad it is not to follow a call, for the tone before it. Where prompts share their words the worst one counts."""
        order, out = ("notice", "danger", "deadly"), {}
        for entry in self.known.values():
            for e in (entry, *entry.get("titles", {}).values(), {**entry, **entry.get("healer", {})}, entry.get("done"), entry.get("healer", {}).get("done")):
                first = e is not None and "after" not in e
                while e:
                    said = e.get("say", e["call"] if first else "")
                    level = "deadly" if e.get("deadly") or re.search("团灭|即死|全灭|秒杀", e.get("tip", "")) else "danger" if e["kind"] in ("parry", "dodge", "jump") else "notice"
                    if said:
                        out[said] = max(out.get(said, "notice"), level, key=order.index)
                    e, first = e.get("then"), False
        return out

    @staticmethod
    def _key(line: str, title: str = "") -> str:
        return f"{title}|{line}" if title else line

    def needs_title(self, text: str, score: float) -> bool:
        """Unknown lines are shown with their title; a few known ones mean different things under different titles."""
        if self.english:
            return True                              # "Heal when necessary!" stands under many of them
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
        settled = self._settle(title, text) if self.english else (title, self._find(title, text), True)
        if settled is not None and settled[1] is not None:
            named, match, seen = settled
            entry, key, sure = self._entry(match, named)
            if self.english:
                sure = seen and (sure or not named and len(_plain(title)) >= 5)        # a title of its own, so what the line says in general
            if healer:
                entry = {**entry, **entry.get("healer", {})}         # some tasks are for one role only
            return Meaning(
                entry["kind"], entry["call"], entry.get("say", entry["call"]), match, entry.get("tip", ""),
                "" if entry.get("varies") else key, Stage.of(entry.get("then")),
                entry.get("early", 0.0), entry.get("comes"), entry.get("count", True), entry.get("beep", False), entry.get("wide", 0), entry.get("look", False),
                entry.get("dice", 0), entry.get("own", False), entry.get("throw", 0.0), entry.get("beads", 0.0), sure, not sure,
                entry.get("art", ""), entry.get("fight", ""), key,
                Stage.of({k: v for k, v in entry.get("done", {}).items() if k != "least"}), entry.get("done", {}).get("least", 0.0),
            )
        clean_title = title.strip("·. ")
        doubt = score < 0.9 or any(_alike(_plain(text), k) >= 0.5 for k in self.plain)
        asked, no_parry = _asked(text)
        for kind, pattern, call in _KEYWORDS:
            if re.search(pattern, asked, re.IGNORECASE):
                return Meaning(kind, call or clean_title or "注意", (call if score > 0.8 else ""), text, key=self._key(text, clean_title), doubt=doubt)
        if no_parry:                                 # and nothing is said of what to do instead
            return Meaning("dodge", "别卸 躲开", ("躲开" if score > 0.8 else ""), text, key=self._key(text, clean_title), doubt=doubt)
        return Meaning("info", clean_title or "注意", "", text, key=self._key(text, clean_title), doubt=doubt)
