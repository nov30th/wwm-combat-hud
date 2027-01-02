"""What a boss does next. Many follow a script: the prompt on the screen also says what comes after it, when, and when the
whole group will be hurt. It is not the same in every fight: in some places the boss takes one of two attacks, what begins
as soon as he has lost enough health makes him skip what stands before it, and where the group has a task the next attack
waits for the end of it. The scripts are in assets/orders.json, measured on recordings of many groups."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

SOON, LATE = 0.55, 15.0     # an attack may come after this part of its shortest time, and so many seconds after its longest
FALL, STEADY = 0.005, 0.03  # the most health a boss loses in a second, and how far a reading may be off
DOUBT = 20.0                # what cannot be true is believed after so long: then it was the first reading that was wrong
FULL = 4.0, 20.0            # back at all his health for so long he has been reset; the second where another bar can stand in its place
AGAIN = 0.8                 # who had less than this and has nearly all of it again was reset as well: somebody has hit him already
NOT_IT = 2.0                # one of several attacks is given up so long after its latest time
ON = 0.6                    # a prompt that was seen so short a time ago is still on the screen
ROOM = 0.05                 # an attack may come with so much more or less health than it ever did
SLOW, FAST = 0.5, 1.25      # and a group may hurt him half as much as the slowest that was measured, or so much more than the quickest
TASK = 150.0                # no task of a group takes longer
AWAY = 3.0                  # seconds in which nothing of the fight was seen: what may have come in that time is not announced any more
BACK = 5.0                  # so long after his bar was away its first readings may still be wrong
UNSURE = 0.025, 0.02        # he decides some seconds before his prompt appears: with so much less or more health than the limit it may still be either


@dataclass(frozen=True)
class Way:
    """From one attack to the next."""

    to: int
    after: tuple[float, float]               # seconds from prompt to prompt, the shortest and the longest that was measured
    gone: tuple[float, float] | None = None  # the same from the end of the first prompt, where that is what counts
    below: float = 0.0                       # taken as soon as the boss has less health than this
    above: bool = False                      # and sometimes with more as well


@dataclass(frozen=True)
class Step:
    prompt: str                         # its key in the prompt book: the words, with the title before them where they need one
    name: str                           # what to do then, in a few letters
    kind: str
    ways: tuple[Way, ...] = ()
    heal: tuple[float, ...] = ()        # so long after it appears nearly everybody is badly hurt, and a group heal is wanted
    hard: bool = False                  # the same, but its time is told elsewhere or nobody can heal then
    hides: bool = False                 # something else stands in the place of the boss's bar while it runs
    brief: bool = False                 # its prompt is there for half a second only, and often nobody sees it
    health: tuple[float, float] = (0.0, 1.0)         # the least and the most the boss ever had when it came

    def is_it(self, key: str) -> bool:
        return key in (self.prompt, self.prompt.split("|")[-1])      # the words alone: its title could not be read


@dataclass
class Coming:
    """An attack that has not been announced yet."""

    name: str
    kind: str
    left: float                         # 0: any moment now
    span: float
    heal: bool                          # the group will need a heal
    instead: bool = False               # only one of this and those before it will come, back to the first without this mark


Script = tuple[Step, ...]


class Course:
    def __init__(self, path: Path):
        data = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
        self.known: list[Script] = []
        self._between: dict[int, frozenset[str]] = {}        # of a script: small attacks that come at any time and change nothing
        self._opening: set[int] = set()      # scripts of which only the beginning is known; later its attacks come in any order
        for script in data.values():
            number = {name: i for i, name in enumerate(script["attacks"])}
            self.known.append(tuple(
                Step(
                    s["prompt"], s["name"], s["kind"],
                    tuple(Way(number[w["to"]], tuple(w["after"]), tuple(w["gone"]) if "gone" in w else None, w.get("below", 0.0), w.get("above", False)) for w in s.get("then", ())),
                    tuple(s.get("heal", ())), s.get("hard", False), s.get("hides", False), s.get("brief", False), tuple(s.get("health", (0.0, 1.0))),
                )
                for s in script["attacks"].values()
            ))
            self._between[id(self.known[-1])] = frozenset(script.get("between", ()))
            if script.get("opening"):
                self._opening.add(id(self.known[-1]))
        self._read: float | None = None      # the boss's health as it was read last
        self.clear()

    def clear(self) -> None:
        self._places: list[tuple[Script, int]] = []      # where the fight may be; only one of them once that is certain
        self.since = 0.0                     # when the last prompt appeared
        self._seen = 0.0                     # and when it was on the screen last
        self._current = False                # the prompt that is on the screen now is the one the fight is at
        self._paused = 0.0                   # seconds the boss could do nothing since then
        self._strange = False                # the last one was not in the script
        self._health: tuple[float, float] | None = None              # what is believed, and when it was read
        self._doubted: float | None = None                           # since when something else is read
        self._before: tuple[float, float] = -1e9, 0.0                # when his bar came back last, and what he had before it was away
        self._looked: float | None = None                            # when anything of the fight was seen last
        self._away: tuple[float, float] | None = None                # the last time in which nothing was
        self._full: float | None = None                              # since when all of it is read, although some was gone

    @property
    def health(self) -> float:
        return self._health[0] if self._health is not None else 1.0 if self._read is None else self._read

    def see(self, health: float, t: float) -> None:
        """The boss's health. It only goes down, and slowly; everything else is another bar, a flash or a mistake."""
        self._read = health
        self._look(t)
        hidden = self.place is not None and self.place[0][self.place[1]].hides and self._alive(self.place, t)
        late = all(script[i].health[1] + ROOM < health for script, i in self._places)        # he never had that much where the fight is
        if health >= 0.995 and self.health <= 0.95 or health > 0.9 and self.health < AGAIN and late and not hidden:
            self._full = t if self._full is None else self._full
            if t - self._full > FULL[hidden]:
                self.clear()
        else:
            self._full = None
        if hidden:
            return
        if self._health is not None and t - self._health[1] > BACK:
            self._before = t, self._health[0]
        # his bar was away, and the first picture of it was wrong: as long as he had more before, he may have more now
        risen = self._health is not None and t - self._before[0] < BACK and self._health[0] < health < self._before[1] + STEADY / 2
        if self._health is not None and not risen and not -STEADY / 2 <= self._health[0] - health <= STEADY + FALL * (t - self._health[1]):
            self._doubted = t if self._doubted is None else self._doubted
            if t - self._doubted < DOUBT:
                return
        elif self._health is not None and not risen:
            health = min(health, self._health[0])                    # a reading is off by a little, and he never gains any
        self._health, self._doubted = (health, t), None

    @property
    def place(self) -> tuple[Script, int] | None:
        return self._places[0] if len(self._places) == 1 else None

    # ---- where the fight is ----------------------------------------------------------------------

    def heard(self, key: str, t: float) -> None:
        """A prompt appeared at t."""
        self._current = False
        fits = [(script, i) for script in self.known for i, s in enumerate(script) if s.is_it(key)]
        going = [p for p in self._places if self._alive(p, t)]
        ahead = [(steps, script, i) for script, at in going or self._places for i, steps in self._reach(script, at, key, t)]
        fresh = self._read is not None and self._read > 0.85         # it can only be near the beginning
        if fresh and self._read < 0.995:     # at exactly one it may be another bar
            first = {id(script) for script, i in fits if i == 0}     # the same words also begin that fight, and all may have died
            ahead = [a for a in ahead if a[0] == 1 and going and id(a[1]) not in first or a[1][a[2]].health[1] > self._read - ROOM]
        # words that many bosses use are not enough to begin with, and some attacks only come late in a fight, or at any time in it
        begin = [
            (script, i) for script, i in fits
            if key == script[i].prompt and (fresh or id(script) not in self._opening and key not in self._between.get(id(script), ())) and self._fitting(script, i, fresh)
        ]
        anew = fresh and self.health < AGAIN and any(i == 0 for _, i in begin)               # all died unseen, and it begins again
        if any(script[at].is_it(key) and (sum(s is script for s, _ in fits) == 1 or t < self.since + SOON * self._shortest(script[at])) for script, at in going):
            self._current = True
            return                           # the same one, in sight again
        if ahead:                            # it does not matter whether one was missed in between
            nearest = min(n for n, _, _ in ahead)
            self._go(list({(id(script), i): (script, i) for n, script, i in ahead if n == nearest}.values()), t)
        elif going and not anew and all(key in self._between.get(id(script), ()) for script, _ in going):
            return
        elif len(begin) == 1:                # it comes only once, so it says where the fight is
            self._go(begin, t)
        elif going and not self._strange and not (fresh and any(i == 0 for _, i in begin)):      # not in the script, and no new fight
            self._strange = True             # one may be new or misread; after a second one the place is not believed any more
        elif begin and fresh:
            self._go([next(p for p in begin if p[0] is script) for script in self.known if any(p[0] is script for p in begin)], t)
        elif begin:                          # it comes several times: which one it is shows with the next prompt
            self._go(begin, t)
        else:
            self.clear()

    def _go(self, places: list[tuple[Script, int]], t: float) -> None:
        self._places, self.since, self._seen, self._paused, self._strange, self._full = places, t, t, 0.0, False, None
        self._current = True
        if all(i == 0 for _, i in places):   # a new fight: what the last one had left does not count
            self._health = self._doubted = None

    def _fitting(self, script: Script, i: int, fresh: bool) -> bool:
        """Can it come with the health the boss has now? The first one of a fight may come before anybody has hit him, or before his
        bar was read: then it is still the one of the boss before him, who is dead."""
        have = self._read if fresh and self._read < 0.995 else self.health
        least, most = script[i].health
        least, most = 1 - FAST * (1 - least) - ROOM, 1.0 if i == 0 else 1 - SLOW * (1 - most) + ROOM
        return self._read is None or least <= have <= most or i == 0 and have < 0.04

    @staticmethod
    def _shortest(step: Step) -> float:
        return min((w.after[0] for w in step.ways), default=0.0)

    def _reach(self, script: Script, at: int, key: str, t: float) -> list[tuple[int, int]]:
        """Where that prompt stands further on in the script, and how many attacks further, if it can have come to that by now."""
        passed, found, edge, steps = t - self.since, {}, {at: (0.0, 0.0)}, 0
        while edge and steps < len(script):
            steps, on = steps + 1, {}
            for i, (least, most) in edge.items():
                for w in script[i].ways:
                    a, b = least + w.after[0], most + max(w.after[1], TASK if w.gone and i == at else 0.0)        # a slow group
                    if w.to not in on or a < on[w.to][0]:
                        on[w.to] = a, max(b, on[w.to][1]) if w.to in on else b
            edge = {i: v for i, v in on.items() if SOON * v[0] <= passed}
            for i, (_, most) in edge.items():
                if script[i].is_it(key) and i not in found and passed <= most + self._paused + LATE:
                    found[i] = steps
        return [(i, n) for i, n in found.items()]

    def _on_screen(self, t: float) -> bool:
        return t - self._seen < ON and t - self.since < TASK

    def _alive(self, place: tuple[Script, int], t: float) -> bool:
        """The script is lost when the next attack does not come."""
        script, at = place
        ends = [self._when(w, t)[1] + self._unseen(script, w.to) for w in script[at].ways]
        return bool(ends) and t <= max(ends) + LATE

    @staticmethod
    def _unseen(script: Script, i: int) -> float:
        """How long it may take until something is seen again, when the prompt of this one is missed."""
        more = 0.0
        for _ in script:
            if not script[i].brief or not script[i].ways:
                break
            longest = max(script[i].ways, key=lambda w: w.after[1])
            more, i = more + longest.after[1], longest.to
        return more

    def pause(self, passed: float) -> None:
        """The boss is out of breath. Most attacks come as if he was not, some even while he is, and some so much later."""
        self._paused += passed

    def correct(self, t: float) -> None:
        """The prompt turned out to have been there before it was seen."""
        if self._places:
            self.since = t

    def _look(self, t: float) -> None:
        if self._looked is not None and t - self._looked > AWAY:
            self._away = self._looked, t
        self._looked = t

    def shown(self, t: float) -> None:
        """The last prompt is still on the screen."""
        self._look(t)
        if self._current:
            self._seen = max(self._seen, t)

    # ---- what comes after that -------------------------------------------------------------------

    def _when(self, w: Way, t: float) -> tuple[float, float]:
        """When it comes at the earliest and at the latest. As long as the group is at its task nobody knows, except that it
        takes some seconds after that."""
        least, most = self.since + w.after[0], self.since + w.after[1] + self._paused
        if w.gone is not None:
            if self._on_screen(t):
                least, most = max(least, t + w.gone[0]), max(most, t + w.gone[1])
            else:                            # or it is only covered: no group was ever so quick that it could be the end
                least, most = max(least, self._seen + w.gone[0]), self._seen + w.gone[1] + self._paused
        return least, max(least, most)

    def _ways(self, step: Step) -> list[Way]:
        """Where it can go on from there, with the health the boss has now."""
        early, others = next((w for w in step.ways if w.below), None), [w for w in step.ways if not w.below]
        if early is None or not others or self.health > early.below + UNSURE[1] and not early.above:
            return others or list(step.ways)
        return [early] if self.health < early.below - UNSURE[0] else [early, *others]

    def _rest(self, t: float) -> list[list[tuple[Step, float, float]]]:
        """The attacks still to come as far as they are certain, and then those of which one will come: for each when it appears at
        the earliest, and how long that is after the one before it."""
        runs = [self._from(script, at, t) for script, at in self._places if self._alive((script, at), t)]
        if len(runs) < 2 or len(runs) < len(self._places):
            return runs[0] if runs and len(self._places) == 1 else []
        out = []                             # it may be at several places: what follows on all of them is certain all the same
        for same in zip(*runs):
            if any(len(either) > 1 or either[0][0].prompt != same[0][0][0].prompt for either in same):
                break
            out.append([min((either[0] for either in same), key=lambda s: s[1])])
        return out

    def _from(self, script: Script, at: int, t: float) -> list[list[tuple[Step, float, float]]]:
        ways = self._ways(script[at])
        when = {w: self._when(w, t) for w in ways}
        if self._away is not None and all(self._away[0] <= a and b <= self._away[1] for a, b in when.values()):
            return []                        # it came while nobody looked
        ways = [w for w in ways if t <= when[w][1] + NOT_IT] or [max(ways, key=lambda w: when[w][1])]          # it was not that one
        been, late = {at}, self.since + ways[0].after[1]
        while len(ways) == 1 and script[ways[0].to].brief and script[ways[0].to].ways and t > late:          # nobody saw it
            (least, most), at = when[ways[0]], ways[0].to
            been.add(at)
            ways = self._ways(script[at])
            when = {w: (least + w.after[0], most + w.after[1]) for w in ways}
            ways = [w for w in ways if t <= when[w][1] + NOT_IT] or [max(ways, key=lambda w: when[w][1])]
            late = when[ways[0]][1]
        out = [[(script[w.to], max(when[w][0], t), w.after[0]) for w in sorted(ways, key=lambda w: when[w][0])]]      # overdue: any moment
        while len(ways) == 1 and ways[0].to not in been:
            # what follows one that may have come unseen does not wait for it
            start = when[ways[0]][0] if len(out) == 1 and script[ways[0].to].brief else out[-1][0][1]
            at = ways[0].to
            been.add(at)
            ways = self._ways(script[at])
            if ways:
                out.append([(script[w.to], max(start + w.after[0], t), w.after[0]) for w in sorted(ways, key=lambda w: w.after[0])])
        return out

    def coming(self, t: float, count: int = 3) -> list[Coming]:
        """What has not been announced yet, nearest first."""
        flat = [(s, when, gap, i > 0) for either in self._rest(t) for i, (s, when, gap) in enumerate(either)]
        return [Coming(s.name, s.kind, when - t, gap, s.hard or bool(s.heal), instead) for s, when, gap, instead in flat[:count]]

    def wounds(self, t: float) -> list[float]:
        """Seconds until the group is hurt badly, for all that is known: by the prompt on the screen, then by those after it, and by
        one of several as well: who has used his heal by then has none. What comes after a task has no time before it is done."""
        if self.place is None:
            return []
        script, at = self.place
        later = [] if self._on_screen(t) and any(w.gone for w in script[at].ways) else self._rest(t)
        times = [self.since + h for h in script[at].heal] + [when + h for either in later for s, when, _ in either for h in s.heal]
        return sorted(at - t for at in times if at > t)
