"""What a boss does next. Many follow a script: the prompt on the screen also says what comes after it, when, and when the
whole group will be hurt. Some parts of a script begin as soon as the boss has lost enough health, so a quick group skips
what stands before them. The scripts are in assets/orders.json, measured on recordings."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

SOON, LATE = 0.55, 15.0     # an attack may come after this part of its shortest time, and so many seconds after its longest
BETWEEN = 15.0              # an attack that is not in the script takes at least so long
FALL, STEADY = 0.005, 0.03  # the most health a boss loses in a second, and how far a reading may be off
DOUBT = 20.0                # what cannot be true is believed after so long: then it was the first reading that was wrong
FULL = 4.0, 20.0            # back at all his health for so long he has been reset; the second where another bar can stand in its place


@dataclass(frozen=True)
class Step:
    prompts: tuple[str, ...]            # its key in the prompt book, the words with the title before them where they need one; or one of several
    name: str                           # what to do then, in a few letters
    kind: str
    after: tuple[float, float]          # seconds after the prompt before it, the shortest and the longest that was measured
    heal: tuple[float, ...] = ()        # so long after it appears nearly everybody is badly hurt, and a group heal is wanted
    hard: bool = False                  # the same, but its time is told elsewhere or nobody can heal then
    below: float = 0.0                  # comes next as soon as the boss has less health than this
    after_or: tuple[float, float] | None = None      # the same as `after`, when another one of several came before it
    hides: bool = False                 # something else stands in the place of the boss's bar while it runs

    def is_it(self, key: str) -> bool:
        return any(key in (p, p.split("|")[-1]) for p in self.prompts)      # the words alone: its title could not be read


@dataclass
class Coming:
    """An attack that has not been announced yet."""

    name: str
    kind: str
    left: float                         # 0: any moment now
    span: float
    heal: bool                          # the group will need a heal


Script = tuple[Step, ...]


class Course:
    def __init__(self, path: Path):
        data = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
        self.known: list[Script] = []
        self._opening: set[int] = set()      # scripts of which only the beginning is known; later its attacks come in any order
        for script in data.values():
            self.known.append(tuple(
                Step((s["prompt"], *s.get("or", ())), s["name"], s["kind"], tuple(s.get("after", (0.0, 0.0))), tuple(s.get("heal", ())), s.get("hard", False), s.get("below", 0.0),
                     tuple(s["after_or"]) if "after_or" in s else None, s.get("hides", False))
                for s in script["steps"]
            ))
            if script.get("opening"):
                self._opening.add(id(self.known[-1]))
        self._read: float | None = None      # the boss's health as it was read last
        self.clear()

    def clear(self) -> None:
        self._places: list[tuple[Script, int]] = []      # where the fight may be; only one of them once that is certain
        self.since = 0.0                     # when the last prompt appeared
        self._not_before = 0.0               # the next one comes later than this
        self._paused = 0.0                   # seconds the boss could do nothing since then
        self._strange = False                # the last one was not in the script
        self._other = False                  # it was not the first one of several
        self._health: tuple[float, float] | None = None              # what is believed, and when it was read
        self._doubted: float | None = None                           # since when something else is read
        self._full: float | None = None                              # since when all of it is read, although some was gone

    @property
    def health(self) -> float:
        return self._health[0] if self._health is not None else 1.0 if self._read is None else self._read

    def see(self, health: float, t: float) -> None:
        """The boss's health. It only goes down, and slowly; everything else is another bar, a flash or a mistake."""
        self._read = health
        hidden = self.place is not None and self.place[0][self.place[1]].hides and self._alive(self.place, t)
        if health < 0.995 or self.health > 0.95:
            self._full = None
        else:
            self._full = t if self._full is None else self._full
            if t - self._full > FULL[hidden]:
                self.clear()
        if hidden:
            return
        if self._health is not None and not -STEADY / 2 <= self._health[0] - health <= STEADY + FALL * (t - self._health[1]):
            self._doubted = t if self._doubted is None else self._doubted
            if t - self._doubted < DOUBT:
                return
        self._health, self._doubted = (health, t), None

    @property
    def place(self) -> tuple[Script, int] | None:
        return self._places[0] if len(self._places) == 1 else None

    def heard(self, key: str, t: float) -> None:
        """A prompt appeared at t."""
        fits = [(script, i) for script in self.known for i, s in enumerate(script) if s.is_it(key)]
        going = [p for p in self._places if self._alive(p, t)]
        ahead = [(i - at, script, i) for script, at in going for other, i in fits if other is script and i > at and self._may_come(script, at, i, t)]
        fresh = self._read is not None and self._read > 0.85         # it can only be near the beginning
        if fresh and self._read < 0.995:     # at exactly one it may be another bar
            ahead = [a for a in ahead if not any(s.below for s in a[1][: a[2] + 1])]
        # words that many bosses use are not enough to begin with
        begin = [(script, i) for script, i in fits if key in script[i].prompts and (fresh or id(script) not in self._opening)]
        if any(script[at].is_it(key) and (len(begin) == 1 or t < self.since + SOON * self._gap(script[at + 1])[0]) for script, at in going):
            return                           # the same one, in sight again
        if ahead:                            # it does not matter whether one was missed in between
            nearest = min(n for n, _, _ in ahead)
            self._go([(script, i) for n, script, i in ahead if n == nearest], t, key)
        elif len(begin) == 1:                # it comes only once, so it says where the fight is
            self._go(begin, t, key)
        elif going and not self._strange and not (fresh and any(i == 0 for _, i in begin)):      # not in the script, and no new fight
            self._strange = True             # the next one waits until it is over
            self._not_before = max(self._not_before, t + BETWEEN)
        elif begin and fresh:
            self._go([next(p for p in begin if p[0] is script) for script in self.known if any(p[0] is script for p in begin)], t, key)
        elif begin:                          # it comes several times: which one it is shows with the next prompt
            self._go(begin, t, key)
        else:
            self.clear()

    def _go(self, places: list[tuple[Script, int]], t: float, key: str) -> None:
        self._places, self.since, self._not_before, self._paused, self._strange, self._full = places, t, t, 0.0, False, None
        self._other = all(key not in (p := script[i].prompts[0], p.split("|")[-1]) for script, i in places)
        if all(i == 0 for _, i in places):   # a new fight: what the last one had left does not count
            self._health = self._doubted = None

    def _gap(self, step: Step) -> tuple[float, float]:
        """How long after the prompt on the screen that step comes when it is the next one."""
        return step.after_or if self._other and step.after_or else step.after

    def _may_come(self, script: Script, at: int, i: int, t: float) -> bool:
        between, passed, first = script[at + 1 : i + 1], t - self.since, self._gap(script[at + 1])
        latest = first[1] + sum(s.after[1] for s in between[1:]) + self._paused + LATE
        skipped = script[i].below and not any(s.below for s in between[:-1])         # all that stands before it can be left out
        earliest = first[0] if skipped else first[0] + sum(s.after[0] for s in between[1:])
        return SOON * earliest <= passed <= latest

    def _alive(self, place: tuple[Script, int], t: float) -> bool:
        """The script is lost when the next attack does not come."""
        script, at = place
        return at + 1 < len(script) and t <= max(self.since + self._gap(script[at + 1])[1] + self._paused, self._not_before) + LATE

    def pause(self, t: float, left: float, passed: float) -> None:
        """The boss is out of breath for so many more seconds."""
        self._not_before = max(self._not_before, t + left)
        self._paused += passed

    def correct(self, t: float) -> None:
        """The prompt turned out to have been there before it was seen."""
        if self._places:
            self.since = t

    def _rest(self, t: float) -> list[tuple[Step, float, float]]:
        """All the steps still to come: when each appears at the earliest, and how long after the one before it."""
        if self.place is None or not self._alive(self.place, t):
            return []
        script, at = self.place
        first = at + 1
        turn = next((i for i in range(first, len(script)) if script[i].below), None)
        if turn is not None and self.health < script[turn].below:
            first = turn                     # it comes as soon as what is running is over
        when, out = self.since, []
        for i in range(first, len(script)):
            gap = self._gap(script[at + 1])[0] if i == first else script[i].after[0]
            when += gap
            if i == first:
                when = max(when, self._not_before, t)        # overdue: any moment, and all the others after that
            out.append((script[i], when, gap))
        return out

    def coming(self, t: float, count: int = 3) -> list[Coming]:
        """What has not been announced yet, nearest first."""
        return [Coming(s.name, s.kind, when - t, gap, s.hard or bool(s.heal)) for s, when, gap in self._rest(t)[:count]]

    def wounds(self, t: float) -> list[float]:
        """Seconds until the group is hurt badly, for all that is known: by the prompt on the screen, then by those after it."""
        if self.place is None:
            return []
        script, at = self.place
        times = [self.since + h for h in script[at].heal] + [when + h for s, when, _ in self._rest(t) for h in s.heal]
        return sorted(at - t for at in times if at > t)
