"""Turning single readings into times: cooldowns, buffs, the boss line. All times are seconds on one clock."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import numpy as np

from .vision.buffs import BuffReading
from .vision.field import Dice
from .vision.prompt import PromptReading
from .vision.slots import SlotReading
from .vision.text import ink_of, still_there

SLACK = 0.08   # a frame is a sample, not the exact moment


class EndTime:
    """An end time known as a range. Every reading narrows it; a contradicting one replaces it."""

    def __init__(self) -> None:
        self.low: float | None = None
        self.high: float | None = None

    @property
    def known(self) -> bool:
        return self.low is not None

    def clear(self) -> None:
        self.low = self.high = None

    def observe(self, low: float, high: float) -> bool:
        """Returns True when the reading contradicted what was known."""
        low, high = low - SLACK, high + SLACK
        if self.low is not None and self.high is not None:
            a, b = max(self.low, low), min(self.high, high)
            if a <= b:
                self.low, self.high = a, b
                return False
            self.low, self.high = low, high
            return True
        self.low, self.high = low, high
        return False

    def remaining(self, t: float) -> float:
        if self.low is None or self.high is None:
            return 0.0
        return (self.low + self.high) / 2 - t


class SkillTimer:
    """One skill of one weapon. Keeps counting while the other weapon is in hand."""

    def __init__(self) -> None:
        self.end = EndTime()
        self.total: float | None = None
        self.picture: np.ndarray | None = None     # what it looks like when simply ready
        self.second_picture: np.ndarray | None = None
        self.looks: list[tuple[np.ndarray, np.ndarray]] = []     # clean drawings and pictures known beforehand
        self.drawing: np.ndarray | None = None     # what `picture` was taken from
        self._last_drawing: np.ndarray | None = None
        self._steady = 0
        self.usual: np.ndarray | None = None       # what it looks like when simply ready
        self.lit_at = -1e9                         # last time seen usable
        self.dark_since: float | None = None
        self.blocked = False
        self.follow_since: float | None = None
        self.follow_seen = -1e9
        self.ready_at: float | None = None
        self.seen = False
        self._read_at = -1e9
        self._longest = 0.0                        # of the cooldown now running
        # For how long after the cast a second press works, when that is a fixed time. Counted from the
        # cooldown itself, so it needs no reading of the small border round the icon.
        self.second_for: float | None = None
        self.usual_total: float | None = None      # its full cooldown, until it has been seen from the start
        self._clutter = 1e9

    def _keep_picture(self, r: SlotReading) -> None:
        """Take a new picture only when the drawing changed or this one has a cleaner background."""
        if r.picture is None or r.drawing is None:
            return
        # icons blur and flash while weapons are swapped: wait until the drawing stands still
        same = self._last_drawing is not None and float(self._last_drawing @ r.drawing) > 0.96
        self._last_drawing, self._steady = r.drawing, self._steady + 1 if same else 0
        if self.follow_seen > self.lit_at - 1e-6 and self.lit_at > 0:
            self.second_picture = r.picture if self._steady >= 1 or self.second_picture is None else self.second_picture
            return
        if self.looks:
            likeness, picture = max(((float(d @ r.drawing), k) for k, (d, _) in enumerate(self.looks)), default=(0.0, 0))
            if likeness > 0.85:
                self.picture, self.drawing = self.looks[picture][1], self.looks[picture][0]
                return
        if self._steady < 3 and self.picture is not None:
            return
        clutter = float(np.percentile(r.picture[::4, ::4].min(axis=2), 35))
        changed = self.drawing is None or float(self.drawing @ r.drawing) < 0.93
        if self.picture is None or changed or clutter < self._clutter - 6:
            self.picture, self._clutter = r.picture, clutter
            self.drawing = r.drawing

    def update(self, r: SlotReading, t: float) -> None:
        self._read_at = t
        if r.state == "cooldown" and r.number is not None:
            self.follow_seen = -1e9                 # a number on the icon: the second press is used or gone
            fresh = t - self.lit_at < 0.8 and not self.end.known
            low, high = t + r.number.low, t + r.number.high
            if fresh and not r.number.decimal and r.number.value >= 2:
                # cast just now: the first number shown is the full cooldown minus one
                self.total = r.number.value + 1
                low = max(low, self.lit_at + self.total - 0.1)
            if self.end.observe(low, high) or not self._longest:
                self._longest = 0.0
            self._longest = max(self._longest, r.number.high)
            self.blocked, self.dark_since, self.ready_at, self.seen = False, None, None, True
        elif r.state == "ready":
            self.seen = True
            self.blocked, self.dark_since = False, None
            if r.again and self.second_for is None:
                # drawn in red it can be pressed once more, whether or not a cooldown is running
                if t - self.follow_seen > 0.6:
                    self.follow_since = t
                self.follow_seen = self.lit_at = t
                self._keep_picture(r)
                return
            left = self.end.remaining(t) if self.end.known else 0.0
            other_look = self.usual is not None and r.drawing is not None and float(self.usual @ r.drawing) < 0.85
            if left > 0.8 and other_look and not self._second_possible(t):
                return                              # the HUD fading back in can look like this for a moment
            if left > 0.8 and other_look:
                # usable although its cooldown is running, and drawn differently: a second stage
                if t - self.follow_seen > 0.6:
                    self.follow_since = t
                self.follow_seen = t
            else:
                if left > 0.8:
                    self.end.clear()                # cooldown was reset
                elif self.end.known:
                    if self._longest > 2.5:        # half-second cooldowns are not worth announcing
                        self.ready_at = self.ready_at or t
                    self.end.clear()
                self._longest = 0.0
                if r.drawing is not None:
                    self.usual = r.drawing if self.usual is None or float(self.usual @ r.drawing) < 0.85 else 0.9 * self.usual + 0.1 * r.drawing
                    self.usual = self.usual / (np.linalg.norm(self.usual) + 1e-6)
            self.lit_at = t
            self._keep_picture(r)
        elif r.state == "blocked":
            self.dark_since = self.dark_since if self.dark_since is not None else t
            # tiles go dark for a moment on every weapon swap and cast
            if t - self.dark_since > 0.45 and not (self.end.known and self.end.remaining(t) > 0.3):
                self.blocked = True

    def second_left(self, t: float) -> float | None:
        """Seconds until the second press stops working; None when its length is not known."""
        total = self.total or self.usual_total
        if self.second_for is None or total is None or not self.end.known:
            return None
        return self.end.remaining(t) - (total - self.second_for)

    def _second_possible(self, t: float) -> bool:
        left = self.second_left(t)
        return left is None or left > -0.3

    def status(self, t: float) -> tuple[str, float]:
        """("ready" | "cooldown" | "again" | "blocked" | "unknown", seconds left)"""
        left = self.end.remaining(t) if self.end.known else 0.0
        second = self.second_left(t)
        if t - self.follow_seen < 0.35 and (second is None or second > 0):
            return "again", max(left, 0.0)
        if left > 0.05:
            return "cooldown", left
        if self.end.known and self.dark_since is not None and not self.blocked and t - self._read_at < 0.3:
            return "cooldown", 0.0                   # over, but the icon stays dark: maybe there is no energy for it
        if self.end.known and self.ready_at is None and self.end.high is not None and self._longest > 2.5:
            self.ready_at = (self.end.low + self.end.high) / 2
        if self.blocked:
            return "blocked", 0.0
        return ("ready", 0.0) if self.seen else ("unknown", 0.0)


NICE = np.array([2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 14, 15, 16, 18, 20, 24, 25, 30, 35, 40, 45, 60, 90, 120, 180, 300, 600, 900, 1200, 1800], float)


class BuffTimer:
    """One buff. Its full length is known, remembered, or measured from how fast the sweep moves."""

    def __init__(self, key: str, length: float | None):
        self.key = key
        self.length = length
        self.known_length = length is not None
        self.points: deque[tuple[float, float]] = deque(maxlen=400)
        self.ends: deque[tuple[float, float]] = deque(maxlen=40)
        self.first_seen = 0.0
        self.last_seen = -1e9
        self.stacks: int | None = None
        self.plate = "blue"
        self.picture: np.ndarray | None = None
        self.best_fit = 1.0

    def update(self, r: BuffReading, t: float) -> None:
        if t - self.last_seen > 0.6:
            self.first_seen = t
            self.points.clear()
            self.ends.clear()
        if self.points and r.left > self.points[-1][1] + 0.04 and r.mismatch < 0.12:
            self.points.clear()                    # refreshed
            self.ends.clear()
        self.last_seen, self.plate = t, r.plate
        if r.stacks is not None or t - self.first_seen < 0.3:
            self.stacks = r.stacks
        if r.mismatch < 0.12:
            self.points.append((t, r.left))
            if not self.known_length:
                self._measure()
            if self.length:
                self.ends.append((t, t + r.left * self.length))
        if self.picture is None or r.mismatch < self.best_fit - 0.002:
            self.picture, self.best_fit = r.picture, r.mismatch

    def _measure(self) -> None:
        pts = np.array([p for p in self.points if 0.03 < p[1] < 0.97])
        if len(pts) < 6 or pts[0, 1] - pts[-1, 1] < 0.05 or pts[-1, 0] - pts[0, 0] < 0.8:
            return
        slope = np.polyfit(pts[:, 0], pts[:, 1], 1)[0]
        if slope >= -1e-4:
            return
        length = -1.0 / slope
        nearest = NICE[int(np.abs(NICE / length - 1).argmin())]
        dropped = pts[0, 1] - pts[-1, 1]
        self.length = float(nearest) if abs(nearest / length - 1) < 0.07 else float(length)
        self.ends.clear()
        if dropped > 0.35 and abs(nearest / length - 1) < 0.04:
            self.known_length = True

    def remaining(self, t: float) -> float | None:
        """None while the length is still unknown or the buff does not run out."""
        if not self.length or not self.ends:
            return None
        recent = [e for when, e in self.ends if when > self.last_seen - 1.2]
        return float(np.median(recent or [self.ends[-1][1]])) - t


# How the line of a running attack reads while it goes back: evenly from 0.99 at the start to -0.024 when the attack is
# over, because the reading is a little short. The ornament in the middle hides the last fifth of it. Measured on 23
# lines of 1.5 to 39 s in 4K and 1080p; the banner leaves 0.4 s after the line is empty.
RUN_START, RUN_OVER = 0.99, -0.024

# The line of a prompt of a minute or more shows nothing during the first 3.4% of its time, and reads as full after 98.4%.
# Measured on five of 61 to 81 s in two recordings, right to a fifth of a second.
HIDDEN, GROWS = 0.034, 0.95


@dataclass
class Banner:
    """One boss prompt from first sight to end."""

    id: int
    colour: str
    started: float
    fingerprint: np.ndarray
    line_image: np.ndarray
    title_image: np.ndarray
    title: str = ""
    text: str = ""
    key: str = ""                      # what its wind-up is remembered by
    settled: bool = False              # its words are known for certain, no need to read them again
    points: list[tuple[float, float]] = field(default_factory=list)
    burn: list[tuple[float, float]] = field(default_factory=list)
    burning_since: float | None = None
    over_at: float | None = None       # when the running attack ends
    full_at: float | None = None       # predicted or seen moment the line is full
    early: float = 0.0                 # this attack strikes so long before its line is full
    last_seen: float = 0.0
    speed_known: bool = False
    pace: float = 0.0                  # and how much of the line comes in a second
    covered: float | None = None       # since when something has been lying over the end of the line
    clear: float = 0.0                 # readings before this moment say nothing about its speed
    remembered: float | None = None    # wind-up of this same text last time
    begun: float | None = None         # when a long prompt appeared, which may be before it was first seen
    joined: bool = False               # it was seen from the start, or so it seemed, but had been running for a moment
    odd: bool = False                  # it does not take as long as last time
    replaced: bool = False
    ink: float = 0.0                   # how much text was readable when it was stored

    def add(self, r: PromptReading, t: float) -> None:
        self.last_seen = t
        # a bright tip is not yet the attack while the line still grows
        growing = len(self.points) >= 3 and t - self.points[-1][0] < 0.5 and self.points[-1][1] - 0.004 <= r.reach < 0.93
        # nor is a flash, snow or fire behind the line of a known prompt, long before it can be full
        left = self.full_at - t if self.remembered is not None and self.full_at is not None else 0.0
        too_soon = left > 2 and self.remembered > 40 or left > 1 and r.reach < 0.93 and len(self.points) >= 3
        if r.burning and not ((growing or too_soon) and self.burning_since is None):
            if self.burning_since is None:
                self.burning_since = t
                self.full_at = min(self.full_at, t) if self.full_at and self.full_at > t - 1 else t
            self.burn.append((t, r.reach))
            self.run_out()
            return
        if self.burning_since is not None:
            return
        self.points.append((t, r.reach))
        self._fit(t)

    def run_out(self) -> None:
        """When the running attack is over. Its line goes back evenly, so all its readings together say when it is
        empty, long after it has become too short to be read."""
        a = np.array(self.burn)
        again = np.flatnonzero(np.diff(a[:, 1]) > 0.08)
        if len(again):
            a = a[again[-1] + 1:]                    # it was filled again
        if len(a) < 4 or a[0, 1] - a[-1, 1] < 0.05:
            return
        whole = a
        if not len(again) and a[0, 1] > 0.93:        # seen from the start, which counts as much as 20 readings
            whole = np.vstack([a, np.repeat([[self.burning_since - 0.04, RUN_START]], 20, axis=0)])
        slope, offset = np.polyfit(whole[:, 0], whole[:, 1], 1)
        late = a[a[:, 0] > a[-1, 0] - 0.9]
        if len(late) >= 8 and abs(float(np.mean(late[:, 1] - slope * late[:, 0] - offset))) > 0.02:
            slope, offset = np.polyfit(late[:, 0], late[:, 1], 1)       # it has changed its speed
        if slope < -0.004:
            self.over_at = float((RUN_OVER - offset) / slope)

    def _fit(self, t: float) -> None:
        if self.remembered and self.remembered > 40:
            self._time_long(t)
            return
        if self.speed_known and self._is_covered(t):
            return
        # The first moments are a flash; after that the line moves evenly. Only recent points
        # count, so if the game ever changes speed the countdown follows within half a second.
        pts = [(a, b) for a, b in self.points if a > max(t - 0.9, self.started + 0.15) and a >= self.clear and 0.02 < b < 0.985]
        if len(pts) >= 4 and pts[-1][0] - pts[0][0] >= (0.6 if self.clear else 0.20):
            a = np.array(pts[-24:])
            speed, even = self._speed(a)
            if speed is not None:
                steady = even or self.speed_known
                if speed > 0.02 and steady and self.remembered and abs(speed * self.remembered - 1) < 0.15:
                    # it runs as always: then its place is a steadier clock than its speed, a pixel or two per picture
                    self.full_at, self.pace, self.speed_known = float(np.median(a[:, 0] + self.remembered * (1 - a[:, 1]))), 1 / self.remembered, True
                    return
                if speed > 0.02 and steady:
                    offset = float(np.median(a[:, 1] - speed * a[:, 0]))
                    self.full_at, self.pace, self.speed_known = (1.0 - offset) / speed, speed, True
                    return
        if not self.speed_known and self.remembered:
            self.full_at = self._expected(t)

    @staticmethod
    def _speed(a: np.ndarray) -> tuple[float | None, bool]:
        """How much of the line came per second, and whether it came evenly."""
        slopes = [(a[j, 1] - a[i, 1]) / (a[j, 0] - a[i, 0]) for i in range(len(a)) for j in range(i + 1, len(a)) if a[j, 0] - a[i, 0] > 0.12]
        if not slopes:
            return None, False
        speed = float(np.median(slopes))
        low, high = np.percentile(slopes, [20, 80])
        return speed, bool(high - low < 0.5 * speed)

    def _is_covered(self, t: float) -> bool:
        """Fire and light over the line hide its end, and that only ever makes it look shorter. A line that goes back while it
        grows is covered until it is as long as it should be by now; what is read meanwhile says nothing about the time."""
        reach = self.points[-1][1]
        in_place = reach > 1 - self.pace * (self.full_at - t) - 0.06
        if self.covered is None:
            at, before = self.points[-2] if len(self.points) > 1 else self.points[-1]
            if reach - before > 0.08 + 3 * self.pace * (t - at):
                self.clear = t                       # it had stood still behind something and comes out at once
            if in_place or reach > max(b for a, b in self.points[-30:] if a > t - 0.9) - 0.04:
                return False
            self.covered = t
        elif in_place:
            self.covered, self.clear = None, t
            return False
        since = np.array([p for p in self.points[-45:] if p[0] >= max(self.covered, t - 1.5)])
        if len(since) >= 7 and since[-1, 0] - since[0, 0] > 1.1:
            speed, even = self._speed(since)
            if even and 0.3 * self.pace < speed < 1.3 * self.pace:       # it was seen whole all the time, and the time was wrong
                self.covered, self.clear = None, float(since[0, 0])
                return False
        return True

    def _time_long(self, t: float) -> None:
        """A minute or more: too slow to measure a speed, and read in steps worth more than half a second. So it is timed from
        its start. Its line says whether it had been running before it was seen, right after a revival or when something
        covered it, and whether it takes as long as it should."""
        whole = self.remembered
        line = [(a, HIDDEN + GROWS * b) for a, b in self.points[-240:] if b > 0.01 and a > max(t - 8, self.started + 0.15)]
        fresh = float(np.median([b for _, b in self.points[:15]])) < 0.005         # its line had not come out yet
        begun = self.started if fresh else None
        if line and (not fresh or len(line) >= 12):
            at, share = np.array(line).T
            start = float(np.median(at - whole * share))
            if fresh and not self.joined:
                if t - self.started < 10 and -HIDDEN * whole - 1 < start - self.started < -1:
                    self.joined = True
                elif abs(start - self.started) > 1.5:
                    self.odd = True
            if self.joined or not fresh:
                begun = start
            elif self.odd:
                whole = float(np.median((at - self.started) / share))
        if begun is None:                            # its first two pictures are often a flash
            self.full_at = self._expected(t) if len(self.points) > 2 else self.started + whole
            return
        if self.begun is None or abs(begun - self.begun) > 0.35:       # both stay put, so that the number does not flicker
            self.begun = begun
        if self.full_at is None or abs(self.begun + whole - self.full_at) > (0.6 if self.odd else 0.01):
            self.full_at = self.begun + whole

    def _expected(self, t: float) -> float:
        """When a line of known length is full. It may have been running already when it was first seen, for example
        after a revival; the flash at the start of a prompt never lasts three pictures."""
        last = [b for _, b in self.points[-3:]]
        if last and min(last) > (0.25 if len(last) == 3 else 0.4) and self.burning_since is None:
            return t + self.remembered * (1 - last[-1])
        return self.started + self.remembered

    @property
    def hit_at(self) -> float | None:
        return None if self.full_at is None else self.full_at - self.early

    def status(self, t: float) -> tuple[str, float | None]:
        """("windup", seconds to impact) or ("strike", seconds the attack still runs)."""
        if self.burning_since is not None:
            return "strike", None if self.over_at is None else max(0.0, self.over_at - t)
        if self.full_at is None:
            return "windup", None
        return "windup", max(0.0, self.hit_at - t)


class BannerTracker:
    """Splits the stream of banner readings into separate prompts."""

    def __init__(self) -> None:
        self.current: Banner | None = None
        self.previous: Banner | None = None
        self.gone: Banner | None = None        # the last one that ended, however it ended
        self.memory: dict[str, float] = {}
        self._ids = 0
        self._doubt = 0
        self._last_reach = 0.0

    def update(self, r: PromptReading | None, t: float) -> Banner | None:
        """Returns a banner when a new one starts."""
        now = self.current
        if r is None:
            if now is not None and t - now.last_seen > 0.4:
                self._close(now, t)
                self.current = None
            return None
        mark = ink_of(r.line_image)
        ink = float(mark.mean())
        if now is not None:
            kept = still_there(now.fingerprint, mark)
            over = now.burning_since is not None or (now.points and now.points[-1][1] > 0.95)
            # The same text keeps over 97% of its letters lit, even with things drawn in front of
            # it. Another prompt keeps half at most; one that differs by a word or two keeps 80-94%
            # but its line starts over. Three frames in a row, so that a flash cannot do it.
            # A line that simply goes on belongs to the same prompt whatever covers its words.
            before = now.points[-1][1] if now.points else 0.0
            goes_on = not over and before > 0.10 and r.reach >= before - 0.03
            # after an attack the line collapses to nothing; a new prompt's line grows
            growing = 0.004 < r.reach and r.reach >= self._last_reach
            restart = r.reach < 0.15 and before > 0.30 and (growing or not over)
            words = kept < 0.58 and r.reach < 0.30 and not goes_on and (not over or ink > 0.35 * now.ink)
            other = (words or (kept < 0.96 and restart)) and ink > 0.012 and not r.burning
            if now.ink < 0.012 and ink > 0.012 and t - now.started < 0.8:
                other = False                        # the first frames had no readable text yet
                now.fingerprint, now.line_image, now.title_image, now.ink = mark, r.line_image, r.title_image, ink
            self._last_reach = r.reach
            self._doubt = self._doubt + 1 if other else 0
            if self._doubt < 3:
                if not other:
                    if t - now.started < 0.8 and ink > now.ink and kept > 0.8:
                        now.fingerprint, now.ink = mark, ink
                        now.line_image, now.title_image = r.line_image, r.title_image
                    elif not now.settled:
                        now.line_image, now.title_image = r.line_image, r.title_image
                    if not over or r.burning:
                        now.add(r, t)
                now.last_seen = t
                return None
            now.replaced = not over
            self._close(now, t)
            self.previous = now
        else:
            p = self.gone
            if p is not None and t - p.last_seen < 1.2 and (r.burning or r.reach > 0.5) and (p.burning_since is not None or (p.full_at is not None and p.last_seen > p.full_at - 0.7)):
                self.current, self._doubt = p, 0     # only washed out by the flash at the full line
                p.last_seen, p.replaced, p.fingerprint, p.ink = t, False, mark, ink
                p.add(r, t)
                return None
            if ink < 0.004:
                return None
        self._ids += 1
        self._doubt = 0
        self.current = Banner(self._ids, r.colour, t, mark, r.line_image, r.title_image, ink=ink)
        self.current.add(r, t)
        return self.current

    def rejoin(self, b: Banner) -> bool:
        """The text turned out to be the one before it: something had only covered it for a moment."""
        p = self.gone
        if p is None or b is not self.current:
            return False
        midway = b.burning_since is not None or (b.points and b.points[0][1] > 0.5)
        if b.started - p.last_seen > (2.5 if midway else 0.8):
            return False
        goes_on = not p.points or not b.points or b.points[-1][1] >= p.points[-1][1] - 0.05
        same_title = len(b.title) >= 2 and b.title == p.title and goes_on
        if p.key and b.key and p.key != b.key:
            return False
        if not same_title and (not p.text or p.text != b.text):
            return False
        p.points += b.points
        p.burn += b.burn
        p.burning_since = p.burning_since if p.burning_since is not None else b.burning_since
        p.last_seen, p.replaced = b.last_seen, False
        p.fingerprint, p.ink = b.fingerprint, b.ink         # what it looks like now, covered or not
        if p.burn:
            p.run_out()
        self.current, self.previous = p, None
        return True

    def _close(self, b: Banner, t: float) -> None:
        self.gone = b
        if b.key and b.speed_known and b.full_at and not b.replaced and b.full_at - b.started > 1:
            self.memory[b.key] = b.full_at - b.started

    def recall(self, b: Banner) -> None:
        """Called once the text is known: a prompt seen before gets its countdown at once."""
        b.remembered = self.memory.get(b.key)
        if b.remembered and not b.speed_known and b.burning_since is None:
            b.full_at = b._expected(b.last_seen)

    def leftover(self, t: float) -> Banner | None:
        """A prompt pushed off the screen by the next one whose time is not up yet."""
        p = self.previous
        if p is None or not p.speed_known or p.burning_since is not None or not p.full_at:
            return None
        return p if p.hit_at - t > 0.3 else None


class DiceTimer:
    """The numbers on a row of dice, each followed by itself: letters and spells cover some of them, and they are thrown again
    while the prompt runs. A number counts once it was read several times in a row, and only as long as it is seen now and
    then. After the first hit nothing changes any more."""

    STEADY, OLD = 4, 3.0

    def __init__(self, count: int, own: bool, settled: float = 0.0):
        self.count, self.own = count, own            # own: over the player's head, else over the boss
        self.settled = settled                       # before that they are always thrown once more
        self._value, self._next, self._times, self._seen = [0] * count, [0] * count, [0] * count, [-1e9] * count
        self._final: tuple[int, ...] | None = None

    def update(self, rows: list[Dice], t: float) -> None:
        if t < self.settled or self._final is not None:
            return
        rows = [r for r in rows if len(r.pips) == self.count and (r.owner == "me" or not self.own)]
        if not rows:
            return
        for i, n in enumerate(max(rows, key=lambda r: r.size).pips):         # the player stands nearest, so his are the largest
            if not n:
                continue
            self._times[i] = self._times[i] + 1 if n == self._next[i] else 1
            self._next[i] = n
            if self._times[i] >= self.STEADY:
                self._value[i] = n
            if n == self._value[i]:
                self._seen[i] = t

    def land(self, t: float) -> None:
        """The first hit is there."""
        self._final = self._final or self.numbers(t)

    def numbers(self, t: float) -> tuple[int, ...]:
        """0 where nothing is certain."""
        return self._final or tuple(n if t - seen < self.OLD else 0 for n, seen in zip(self._value, self._seen))


class SceneTimer:
    """A number in the scene that goes down by one every second. Whatever else looks like a number does not do that, so it
    is believed once it was seen going down and several readings mean the same end; then it runs on by itself, seen or not."""

    NEEDED, LOOSE = 6, 0.45

    def __init__(self) -> None:
        self.end: float | None = None
        self._ends: deque[tuple[float, float, int]] = deque(maxlen=60)       # when it was read, the end that means, and the number

    def update(self, numbers: list[int], t: float) -> bool:
        """True when the end has just become known. A 3 is shown while between two and three seconds are left."""
        for n in numbers:
            if 1 <= n <= 20:
                self._ends.append((t, t + n - 0.5, n))
        recent = [r for r in self._ends if t - r[0] < 6]
        if not recent or not numbers:
            return False
        middle = float(np.median([e for _, e, _ in recent]))
        same = [(e, n) for _, e, n in recent if abs(e - middle) <= 0.5 + self.LOOSE]
        if len(same) < self.NEEDED or len(same) < 0.7 * len(recent) or len({n for _, n in same}) < 2:
            return False
        fresh = self.end is None or abs(self.end - middle) > 2
        self.end = (min(same)[0] + max(same)[0]) / 2          # each is right to half a second, both ways
        return fresh

    def clear(self) -> None:
        self.end = None
        self._ends.clear()
