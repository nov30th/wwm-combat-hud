"""The state of the fight, and what deserves the player's attention right now."""

from __future__ import annotations

import json
import math
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from .course import Coming, Course
from .keys import Keys
from .prompts import Meaning, PromptBook, Stage
from .ranking import places
from .reader import HudReading
from .timers import Banner, BannerTracker, BuffTimer, DiceTimer, SceneTimer, SkillTimer
from .vision.buffs import shape_of
from .vision.slots import MYSTIC_SLOTS, SkillsReading, drawing_of, emblem_of, emblems_near
from .voice import COUNT

LOW, HURT = 0.30, 0.55

# 坐看云起: pressing again heals the whole group (白云无尽). It takes three drops of dew, those that come after the cast
# included (32 casts). The game allows it for 3 s, whether or not they were there at once; measured at 60 fps, the border round the icon is empty 3.25 s after the cooldown starts.
# Counting to 3.1 leaves the last moment for the finger and the network.
SECOND_PRESS, DEW = 3.1, 3

# How alike two buff icons have to be. Measured on 69 frames in three sizes: the right icon never scored below 0.90,
# a boss's own look-alike never above 0.85.
SAME_ICON = 0.88
SAME_WEAPON = 0.92      # see emblem_of
AWAY = 3.0              # seconds; a swap of weapons takes a third of one
NEW_ROLE = 3.0          # seconds a badge has to say something else: nobody changes his role in a fight
READING = 0.6           # seconds in which the words of a new prompt are read; most take a tenth of one

TIMED = ("parry", "dodge", "jump")      # the moment matters: a beep one second before

AREAS = ("strip", "alert", "party", "next")     # what the player can open and close, each with all that belongs to it

# A break lasts 10 s, and 0.2 s more for every hit of the thrown umbrella, ten at most. Five breaks at 60 fps: 12.0 s.
BREAK, PER_HIT, HITS = 10.0, 0.2, 10

GROUND = [f"{n}号地" for n in "一二三四五六"]
# What is written on them in letters as large as a player. The dice lying about carry marks with pips as well, and those are
# no numbers of a ground: whoever has never been there runs to the wrong place.
WRITTEN = "壹贰叁肆伍陆"

# The bombs of 妙算 leave everybody with a fifth of his health. The circle has to stand when they go off, and the second
# press that belongs to it has to come after that, so it is called so many seconds before. Its cooldown is 20 s: whoever
# uses it later than AHEAD has none when they go off. From NEAR on nothing else matters as much.
CIRCLE, AHEAD, NEAR = 2.5, 21.0, 10.0

# Other attacks hurt nearly everybody as well, and there the circle comes right after the hit. Cast less than KEEP before
# one it is not back in time. It is tempting to cast it whenever it is ready: in a raid of 19 minutes it was there for 5 of
# 29 such hits, and 24 of 41 casts found the group at more than nine tenths of its health.
KEEP = 18.0
KEEP_HURT = 12.0        # the same while half of them are hurt: cast now it is back soon after the hit, and until then it helps

# What the game calls the arts a prompt may ask for. Each player has them on other keys, so the key is added.
ARTS = {"roar": "狮吼", "fire": "神龙吐火"}
# Some fights want more watched than the prompts. No two prompts of them are further apart than this.
SAME_FIGHT = 90.0
# The lamp in the fight with 天禄; when it is out the boss kills the group. One light gives it 15 points, and who has picked one
# up cannot do it again for 20 s. In the groups that win, the healers fetch light all the time and the others when half is gone.
LAMP_ROOM, LAMP_LOW, LAMP_OUT = 0.85, 0.5, 0.25
LAMP_AGAIN = 25.0                                # so often the player is sent: the 20 s and the way there
LIGHTING = 12.0                                  # so long after the dark everybody is bringing light anyway
SOLVED = 0.6                                     # a prompt that was gone for so long was not only covered by something
LOCKED = 70.0                                    # and nobody stays without his skills for longer
# A golden shield over the health of a boss, how long it stands, and what to do. Whoever brings 听梅点雪 down too fast gets it
# while 五音正律 still runs: then the game never shows its own prompt, and two groups died without knowing of what.
SHIELDS = {"听梅点雪": (45.0, "弹琴破盾", "三人去场边弹古琴，其他人打盾；数到零就团灭")}
# What hits the group while it stands: so many seconds after it came, the same in every difficulty. Needed only when the prompt
# that should tell it is hidden behind another one.
GUQIN = "弹奏古琴快速击破护盾！"
HIDDEN = (
    (3.8, "dodge", "站两根光柱中间", "躲开光柱", "一排白光柱扫过全场，从空隙里过"), (8.2, "dodge", "第二排光柱", "再躲", "从另一边再来一排，还是站空隙里"),
    (18.9, "dodge", "金刀来 让开", "让开金刀", "从琴师飞向弹琴的人，站在中间会死"), (21.8, "parry", "脚下红圈 卸势", "卸势", "红圈满了再等一下，白刀飞到身前才按"),
    (36.3, "dodge", "金刀来 让开", "让开金刀", "从琴师飞向弹琴的人，站在中间会死"), (39.2, "parry", "脚下红圈 卸势", "卸势", "红圈满了再等一下，白刀飞到身前才按"),
)
WARN = 3.5                                      # so long before such a hit it is shown and spoken


@dataclass
class Cell:
    key: str
    group: str                          # "hand0", "hand1" or "mystic"; "mystic<" is the first page when both are shown
    state: str                          # ready, cooldown, again, blocked, unknown
    left: float = 0.0
    total: float | None = None
    picture: np.ndarray | None = None
    held: bool = True
    good: bool = False                  # now is a good moment: drawn as a glow on top of the state
    effect: float | None = None         # seconds left of the buff this skill gives, whoever cast it
    popped_at: float | None = None      # when the cooldown finished
    second: float | None = None         # seconds left in which a second press works
    label: str = ""                     # the key it is on
    keep: float | None = None           # better not now: seconds until the whole group needs it


@dataclass
class Chip:
    key: str
    name: str
    picture: np.ndarray | None
    left: float | None
    stacks: int | None
    plate: str
    important: bool


@dataclass
class Alert:
    call: str
    text: str
    kind: str
    phase: str                          # windup, strike, now, soon
    left: float | None = None
    span: float | None = None
    since: float = 0.0
    look: bool = False                  # the player has to look over the boss's head for it, so nothing may stand there


@dataclass
class Words:
    """The game's own prompt, while it is on the screen."""

    spare: bool                         # the call says the same and better, so it may stand in their place
    title: int = 0                      # letters of the title, when it is longer than the panel
    line: int = 0                       # letters of the instruction


@dataclass
class Follow:
    """The second stage of a prompt, running."""

    stage: Stage
    banner: Banner
    since: float                        # the line was full

    @property
    def due(self) -> float | None:
        return self.since + self.stage.after if self.stage.after else None


@dataclass
class Row:
    number: int
    health: float
    marked_for: float | None
    down: bool
    me: bool
    name: np.ndarray | None
    role: str = ""
    place: int | None = None            # in the damage ranking
    first: bool = False                 # of those who are down the one with the most damage


@dataclass
class Scene:
    t: float
    visible: bool = False
    cells: list[Cell] = field(default_factory=list)
    chips: list[Chip] = field(default_factory=list)
    alert: Alert | None = None
    side: list[str] = field(default_factory=list)       # small lines under the alert
    names: list[np.ndarray] = field(default_factory=list)       # pictures of the marked players' names, for the first line
    party: list[Row] = field(default_factory=list)
    own: Row | None = None              # the player's row of it; outside a fight only when he was hurt himself
    healer: bool = False                # the player is one
    dew: float | None = None
    stamina: float | None = None
    exhausted_for: float | None = None
    held_since: float = -1e9            # last weapon swap
    low: int = 0                        # the game's prompts stand so much lower than usual, so ours do as well
    words: Words | None = None
    ground: np.ndarray | None = None    # a tiny picture of what is behind those words
    coming: list[Coming] = field(default_factory=list)          # what the boss does after that, nearest first

    def rows(self, whose: str) -> list[Row]:
        """The part of the list the player wants to see: "all", "me", "off" or else "auto", which is all of it for healers."""
        if whose not in ("all", "me", "off"):
            whose = "all" if self.healer else "me"
        return self.party if whose == "all" else [self.own] if whose == "me" and self.own is not None else []


PROVEN = 3                          # pictures of a weapon's own skills that settle what it is
SAME_SKILL, OTHER_SKILL = 0.85, 0.70        # drawings of one skill are 0.94 and more alike, of two 0.60 at most


class _Hand:
    def __init__(self, look: np.ndarray):
        self.look = look
        self.skills = {name: SkillTimer() for name in ("Q", "E")}
        self.last_held = -1e9
        self.role = ""
        self.proof = {"fan": 0, "umbrella": 0, "": 0}        # pictures in which its own skills were those of the fan, of the umbrella, of neither


class _Member:
    def __init__(self) -> None:
        self.health = 1.0
        self.marked_since: float | None = None
        self.mark_seen = -1e9
        self.announced = False
        self.down_since: float | None = None
        self.low_since: float | None = None
        self.hurt_at = -1e9
        self.me = False
        self.warmth = 0.0                        # how orange his name is
        self.name: np.ndarray | None = None
        self.role = ""
        self.badge = "", 0.0                     # what the sign of his role says, and since when


class Tracker:
    def __init__(self, assets: Path, store: Path | None = None):
        self.store = store
        self.open = frozenset(AREAS)
        self.step = 1                                       # what one picture counts as proof; more when fewer come in a second
        self.buff_info: dict[str, dict] = json.loads((assets / "buffs.json").read_text(encoding="utf-8"))
        ids = [i for i in self.buff_info if (assets / "buffs" / f"{i}.png").exists()]
        self.icon_ids = ids
        self.icon_shapes = [shape_of(_load(assets / "buffs" / f"{i}.png")) for i in ids]
        self.book = PromptBook(assets / "prompts.json", assets / "english.json")
        self.course = Course(assets / "orders.json")
        self._heard, self._updated = (0, ""), 0.0           # the last prompt the script was told of and how, see _in_order
        self._kept, self._kept_for = False, -1e9            # told to keep the circle, and for a hit at that time
        self._hit_for = -1e9                                # the last hit that has landed, as the clock had it
        self._healths: deque[tuple[float, float]] = deque(maxlen=40)          # of the whole group, to see a hit land
        self.healer_looks = {
            role: emblem_of(_load(assets / "skills" / f"{file}.png"))
            for role, file in (("fan", "tab_to_umbrella"), ("umbrella", "tab_to_fan"))
        }
        # shown until the real icon has been seen once
        self.first_pictures = {
            role: {key: [_load(assets / "skills" / f"{file}.png") for file in files] for key, files in skills.items()}
            for role, skills in (("fan", {"Q": ["fan_q"], "E": ["fan_e"]}), ("umbrella", {"Q": ["umbrella_q"], "E": ["umbrella_e_off", "umbrella_e_on"]}))
        }
        self.second_look = _load(assets / "skills" / "fan_q2.png")
        # Any two weapons can be worn together, so each is known by what it does itself. Of thirteen styles nobody else has these
        # drawings, but for the umbrella's E: that belongs to three of them.
        self.looks = {role: {key: [drawing_of(p) for p in pictures] for key, pictures in skills.items()} for role, skills in self.first_pictures.items()}
        self.looks["fan"]["Q"].append(drawing_of(self.second_look))
        self.hands: list[_Hand] = []
        self.held: _Hand | None = None
        self._new_hand: list[np.ndarray] = []
        self._hand_since = -1e9
        self.mystic: dict[tuple[int, str], SkillTimer] = {}
        clean = [_load_on_dark(p) for p in sorted((assets / "skills").glob("mystic_*.png"))]
        self.mystic_looks = [(drawing_of(p), p) for p in clean]      # live ones carry whatever lies behind them
        self.arts = {name: drawing_of(_load(assets / "skills" / f"art_{name}.png")) for name in ARTS}
        self.lamp: float | None = None
        self._lamps: deque[float | None] = deque(maxlen=3)
        self._lamp_out = False                              # it was said that it is nearly out
        self._dark = -1e9                                   # when it did not burn yet, the last time
        self._back: float | None = None                     # since when the skills are there again
        self._fight, self._fight_seen = "", -1e9            # the boss whose prompt was seen last, when it is one of those
        self._shield_since: float | None = None
        self._shield_seen, self._shield_told = 0, False
        self._shield_hidden, self._hits_told = False, 0     # nobody has told the group of it; how many of its hits were spoken
        self.page = 0
        self.both_pages = False
        self.keys = Keys()                                  # of the slots; "<" marks the first page when both are shown
        self.buffs: dict[str, BuffTimer] = {}
        self.buffs_seen_at = -1e9
        self._no_buffs_since: float | None = None
        self.banners = BannerTracker()
        self.low = 0
        # wind-ups measured on recordings; the live line still corrects them within half a second
        self.banners.memory.update(self.book.windups())
        self.meanings: dict[int, Meaning] = {}
        self._names: list[np.ndarray] = []
        self._staged: Banner | None = None                  # a prompt whose second stage is still to come
        self.follow: Follow | None = None
        self._landed: dict[int, Stage] = {}                 # prompts that have struck, and the stage they are in
        self._called: dict[int, str] = {}                   # what was said for a prompt
        self.members: list[_Member] = []
        self.party_seen = -1e9
        self.places: list[int | None] = []                  # damage ranking, in the order of the party list
        self.called: list[str] = []                         # their names
        self.dew: float | None = None
        self._dew_fell: float | None = None
        self.stamina: float | None = None
        self.exhausted_since: float | None = None
        self._recovered = 0
        self._glow = 0
        self._glow_since, self._stamina_before = 0.0, 1.0
        self.near_since: float | None = None                # next to no stamina left
        self._few = 0                                       # pictures in a row that said so
        self._step, self._step_since = "", -1e9
        self.boss_seen = self.hurt_at = self.prompt_seen = -1e9
        self.boss_health = 1.0
        self.hud_seen = -1e9
        self.umbrella_missing_since: float | None = None
        self._nagged = False
        self._told_low = False
        self._out_now, self._out_changed = False, -1e9
        self.hits, self._hit_at = 0, -1e9                   # of the umbrella thrown in this break
        self._break_id: float | None = None
        self._had_in_hand = self._break_done = False
        self.sounds: deque[tuple[float, str]] = deque()
        self._said: dict[str, float] = {}
        self._counted: dict[str, int] = {}                  # the last number of each countdown
        self.unknown_icons: list[tuple[str, np.ndarray]] = []
        self.dice, self._dice_of, self._dice_told = None, 0, 0      # the numbers for one prompt, which one, and what was said
        self.bombs, self.bombs_clock, self._bombs_of = SceneTimer(), None, 0      # what is read on them, and what the clock says
        self._bomb_said, self._healed_for, self._dry, self._lit_at, self._dew_then = "", None, False, -1e9, 0.0
        self._marks, self._kept_free = 0, set()             # prompts with one of the game's markers behind their words
        self._load_memory()

    def speak(self, english: bool) -> None:
        """Which client the game is: the Chinese one, or the global one."""
        self.book.speak(english)
        self.banners.memory.update(self.book.windups())

    # ---- small memory between sessions: buff lengths and prompt wind-ups -------------------------

    def _load_memory(self) -> None:
        if not self.store or not (self.store / "learned.json").exists():
            return
        try:
            data = json.loads((self.store / "learned.json").read_text(encoding="utf-8"))
            shipped = self.book.windups()
            self.banners.memory.update({str(k): float(v) for k, v in data.get("windups", {}).items() if k not in shipped})
            for key, entry in data.get("icons", {}).items():
                picture = self.store / "icons" / f"{key}.png"
                if picture.exists() and entry.get("length"):         # up to 0.3.4 scenery was stored as well
                    shape = shape_of(_load(picture))
                    if max((float(shape @ s) for s in self.icon_shapes), default=0.0) >= SAME_ICON:
                        continue                         # the program has come to know it since
                    self.icon_ids.append(key)
                    self.icon_shapes.append(shape)
                    self.buff_info.setdefault(key, {"name": entry.get("name", ""), "length": entry.get("length")})
        except (OSError, ValueError, TypeError):
            pass

    def save_memory(self) -> None:
        if not self.store:
            return
        (self.store / "icons").mkdir(parents=True, exist_ok=True)
        icons = {}
        for key in self.icon_ids:
            if not key.startswith("new"):
                continue
            timer = self.buffs.get(key)
            info = self.buff_info.get(key, {})
            length = timer.length if timer is not None and timer.known_length else info.get("length")
            if not length:
                continue                             # nothing is known about it, and it may be no buff at all
            if timer is not None and timer.picture is not None:
                ok, data = cv2.imencode(".png", timer.picture)
                if ok:
                    (self.store / "icons" / f"{key}.png").write_bytes(data.tobytes())
            icons[key] = {"name": info.get("name", ""), "length": length}
        data = {"windups": {k: round(v, 2) for k, v in self.banners.memory.items()}, "icons": icons}
        (self.store / "learned.json").write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")

    # ---- input -----------------------------------------------------------------------------------

    def update(self, r: HudReading) -> Banner | None:
        """Feed one reading. Returns a new boss banner whose text should be recognised."""
        fresh, wanted = None, self.paces()           # the last picture may still carry what has just been closed
        if r.skills is not None:
            self._skills(r.skills, r.t)
        if r.buffs is not None:
            self._buffs(r.buffs, r.t)
        if r.boss_read:
            self._boss(r.boss, r.t)
        if r.party is not None and wanted["party"]:
            self._party(r.party, r.t)
        if r.prompt_read and wanted["prompt"]:
            fresh = self.banners.update(r.prompt, r.t)
            if r.prompt is not None:
                self.low = r.prompt.low
            on = self.banners.current
            if r.prompt is not None and on is not None and on.id in self.meanings and self.meanings[on.id].sure:
                self.prompt_seen = r.t
            if r.prompt is not None and on is not None:
                self._marks = min(self._marks + 1, 8) if r.marked else max(self._marks - 1, 0)
                if self._marks >= 5:                 # for the rest of this prompt: the call moves once and not back
                    self._kept_free.add(on.id)
        self._in_the_scene(r)
        b = self.banners.current
        if b is not None and b.id in self.meanings and self.meanings[b.id].sure:
            self._fight, self._fight_seen = self.meanings[b.id].fight, r.t
        self._light(r, bool(wanted["lamp"]))
        self._second_stage(r.t)
        self._in_order(r.t)
        self._voice(r.t)
        return fresh

    # ---- what the player wants to see ------------------------------------------------------------

    def watch(self, areas: set[str]) -> None:
        """Only these areas are open. What is not read any more is forgotten, or it would stand there as it was last seen."""
        if "alert" in areas and "alert" not in self.open:        # what was due while nobody could hear it is still to be said
            self._nagged, self.umbrella_missing_since, self._kept = False, None, False
        self.open = frozenset(areas)
        paces = self.paces()
        if not paces["prompt"]:
            self.banners.current = self.banners.previous = self.banners.gone = None
            self._staged = self.follow = self.bombs_clock = None
            self.bombs.clear()
            self.course.clear()
        if not paces["party"]:
            self.members, self.places, self.called = [], [], []

    def paces(self, look: str = "") -> dict[str, int]:
        """In how many pictures each part of the screen is read once; about thirty come in a second, 0 is never. What the player
        has closed is not read, except for what an open area cannot do without, and that only as often as it has to be."""
        strip, alert, party, after = (a in self.open for a in AREAS)
        healer = self._healer
        # the second press of the circle lights up for a moment only, and when the bombs go off everything depends on it
        bombs = alert and healer and self.bombs_end is not None and -4 < self.bombs_end - self._updated < 6
        return {
            "skills": 1 if strip else 2 if bombs else 6 if self.open else 0,         # they also tell a fight from a menu and who is a healer
            "buffs": 2 if strip else 6 if alert and healer else 0,   # is the umbrella out?
            "prompt": 1 if alert else 3 if after else 0,
            "boss": 2 if alert or after else 6 if self.open else 0,  # is there a fight at all?
            # who is marked; is anybody hurt; are all of them dead. Never by the role alone: that is read here as well
            "party": 2 if party else 3 if alert else 10 if strip or after else 0,
            "meter": 80 if party or alert and healer else 0,         # whom to revive first
            "field": {"dice": 2, "beads": 6}.get(look, 0) if alert else 0,
            "lamp": 10 if alert and self._in_fight(self._updated) == "天禄" else 0,
        }

    def _in_fight(self, t: float) -> str:
        return self._fight if t - self._fight_seen < SAME_FIGHT else ""

    def _light(self, r: HudReading, wanted: bool) -> None:
        """How much light the lamp of 天禄 has left."""
        if r.lamp_read and wanted:
            self._lamps.append(r.lamp)
        elif not wanted:
            self._lamps.clear()
        seen = sorted(x for x in self._lamps if x is not None)
        self.lamp = seen[len(seen) // 2] if len(seen) > 1 else None
        if not wanted or self.lamp is not None and self.lamp < 0.01:
            self._dark = r.t

    def _feeds(self, t: float) -> bool:
        """It is the player's turn to fetch light."""
        return self.lamp is not None and 0.01 <= self.lamp < (LAMP_ROOM if self._healer else LAMP_LOW) and t - self._dark > LIGHTING

    def _answering(self, t: float) -> bool:
        """A prompt of the boss, or what follows it, has to be dealt with first."""
        b = self.banners.current
        return self.follow is not None or b is not None and b.id in self.meanings and self.meanings[b.id].sure and b.status(t)[0] == "windup"

    def _lamp_call(self, t: float) -> None:
        """Sends the player for light whenever nothing else is going on, and tells everybody once when the lamp is nearly out.
        Until it burns and when it is out the boss has a prompt of his own for it."""
        if self.lamp is None or self.lamp > LAMP_OUT + 0.1:
            self._lamp_out = False
        if not self._feeds(t):
            return
        if self.lamp < LAMP_OUT and not self._lamp_out and not self._reacting(t):
            self._lamp_out = True
            self._say("灯快灭了", t, gap=8)
        elif not self._answering(t):
            self._say("去补灯", t, gap=LAMP_AGAIN)

    def _shield(self, there: bool, t: float) -> None:
        """Takes what the bar of the boss shows. One picture is no proof, neither for it nor against it."""
        if self._in_fight(t) not in SHIELDS:
            self._shield_since, self._shield_seen = None, 0
            return
        self._shield_seen = max(0, min(4, self._shield_seen + (1 if there else -1)))
        if self._shield_seen == 4 and self._shield_since is None:
            self._shield_since, self._shield_told, self._hits_told = t, False, 0
            known = [self.meanings[b.id].text for b in (self.banners.current, self.banners.gone) if b is not None and b.id in self.meanings and t - b.last_seen < 10]
            self._shield_hidden = GUQIN not in known
        elif self._shield_seen == 0:
            self._shield_since = None

    def _shield_left(self, t: float) -> float | None:
        if self._shield_since is None or self._in_fight(t) not in SHIELDS:
            return None
        return max(0.0, self._shield_since + SHIELDS[self._fight][0] - t)

    def _shield_call(self, t: float) -> None:
        """Said when the game does not say it, and once more when little time is left."""
        left = self._shield_left(t)
        if left is None or self._reacting(t):
            return
        if self._shield_hidden and not self._shield_told:
            self._shield_told = True
            self._say(SHIELDS[self._fight][1], t, gap=20)
        elif 9 < left < 10:
            self._say("快打", t, gap=20)
        hit = self._hidden_hit(t)
        if hit is not None and hit[0] >= self._hits_told:
            self._hits_told = hit[0] + 1
            self._say(HIDDEN[hit[0]][3], t, gap=1)

    def _hidden_hit(self, t: float) -> tuple[int, float] | None:
        """Which of the hits nobody tells comes next, and in how many seconds."""
        if self._shield_since is None or not self._shield_hidden or self._in_fight(t) not in SHIELDS:
            return None
        gone = t - self._shield_since
        return next(((i, hit[0] - gone) for i, hit in enumerate(HIDDEN) if 0 <= hit[0] - gone <= WARN), None)

    # ---- what comes next -------------------------------------------------------------------------

    def _in_order(self, t: float) -> None:
        """Keeps the known order of attacks in step with the fight."""
        passed, self._updated = min(max(0.0, t - self._updated), 0.5), t
        gone = t - max(self.boss_seen, self.prompt_seen)
        # a glance at another window does not end a fight, nor does the drum: who beats it sees neither the boss's bar nor a prompt for half a minute
        if self._all_down() or gone > (4 if self.course.health < 0.04 else 45):
            self.course.clear()
            return
        b = self.banners.current
        if b is not None and b.id == self._heard[0]:
            self.course.shown(b.last_seen)
            if b.begun is not None and abs(b.begun - self.course.since) > 1:
                self.course.correct(b.begun)
        if self.exhausted_since is not None:
            self.course.pause(passed)

    def _place_it(self, b: Banner, meaning: Meaning) -> None:
        """Tells the order which prompt this is, once, and again when it is known better."""
        if meaning.known and self._heard != (b.id, meaning.known) and self.open & {"alert", "next"}:
            self._heard = b.id, meaning.known
            self.course.heard(meaning.known, b.begun or b.started)

    def _all_down(self) -> bool:
        return len(self.members) > 1 and all(m.down_since is not None for m in self.members)

    def _keep(self, t: float) -> float | None:
        """Seconds until nearly everybody is hurt, when the healing circle would not be back for that if it was cast now."""
        if not self._healer or not self._alive() or not self._fighting(t):
            return None
        living = [m.health for m in self.members if m.down_since is None]
        most = KEEP_HURT if 2 * sum(h < 0.65 for h in living) >= max(1, len(living)) else KEEP
        nearest = min((w for w in self.course.wounds(t) if abs(t + w - self._hit_for) > 4), default=None)
        return nearest if nearest is not None and nearest < most else None

    # ---- things in the scene itself --------------------------------------------------------------

    def looking(self, t: float) -> str:
        """What has to be found in the scene now. Nothing most of the time, and then it costs nothing."""
        b = self.banners.current if "alert" in self.open else None
        meaning = self.meanings.get(b.id) if b is not None else None
        if meaning is None or not meaning.sure:
            return ""
        if meaning.dice and (b.hit_at is None or t < b.hit_at):
            return "dice"
        if not meaning.beads or not self._healer or not self._alive():
            return ""
        # the clock knows it better, the number is only compared with it; without the start of the prompt it is all there is
        return "beads" if self._bombs_of == b.id and (self.bombs_clock is None or -1 < self.bombs_clock - t < 14) else ""

    def _in_the_scene(self, r: HudReading) -> None:
        if self._all_down() or not self._fighting(r.t):         # no bombs any more, and none in the next pull
            self.bombs_clock = None
            self.bombs.clear()
        b = self.banners.current
        meaning = self.meanings.get(b.id) if b is not None else None
        if meaning is None:
            return
        if meaning.dice and self._dice_of != b.id:
            self.dice, self._dice_of, self._dice_told = DiceTimer(meaning.dice, meaning.own, b.started + meaning.throw), b.id, 0
        if meaning.dice and b.hit_at is not None and r.t >= b.hit_at:
            self.dice.land(b.hit_at)
        elif r.dice is not None and meaning.dice:
            self.dice.update(r.dice, r.t)
            first = self.dice.numbers(r.t)[0]
            if first not in (0, self._dice_told) and (b.hit_at is None or b.hit_at - r.t > 0.6):
                self._dice_told = first
                self._say(GROUND[first - 1], r.t, gap=0.0)
        if meaning.beads:
            if self._bombs_of != b.id:
                self._bombs_of = b.id
                if max(self.bombs_clock or 0.0, self.bombs.end or 0.0) < r.t:      # else it is the same prompt, back in sight
                    self.bombs_clock = None
                    self.bombs.clear()
            if b.begun is not None and (self.bombs_clock is None or abs(b.begun + meaning.beads - self.bombs_clock) > 1):
                self.bombs_clock = b.begun + meaning.beads
            if r.beads is not None:
                self.bombs.update(r.beads, r.t)

    def _numbers(self, b: Banner, t: float) -> tuple[int, ...]:
        """What the dice for this prompt say, 0 for a number that is not certain; empty when none is."""
        dice = self.dice.numbers(t) if self.dice is not None and self._dice_of == b.id else ()
        return dice if any(dice) else ()

    def _where(self, b: Banner, die: int, t: float) -> tuple[str, str]:
        """Which ground to go to for one hit, written and spoken; empty as long as its number is not certain."""
        dice = self._numbers(b, t)
        if not 0 < die <= len(dice) or not dice[die - 1]:
            return "", ""
        if die > 1 and dice[die - 1] == dice[die - 2]:
            return f"留在{self._name(dice[die - 1])}再卸", "原地再卸"
        return f"去{self._name(dice[die - 1])}卸", GROUND[dice[die - 1] - 1]

    @staticmethod
    def _name(ground: int) -> str:
        return f" {ground} 号地「{WRITTEN[ground - 1]}」"

    def _next_hits(self, b: Banner, die: int, t: float) -> str:
        """Where the hits after this one land. It goes into the small line: the large one only says what to do now."""
        dice = self._numbers(b, t)
        rest = dice[die:] if die else ()
        if not any(rest):
            return ""
        if len(rest) == 1:
            return ("最后一下还在" if rest[0] == dice[die - 1] else "最后一下去") + self._name(rest[0])
        if rest[0] == rest[1]:
            return "后两下都在" + self._name(rest[0])
        return "后两下依次去 " + " → ".join(f"{n}「{WRITTEN[n - 1]}」" if n else "?" for n in rest)

    def _tell(self, stage: Stage, b: Banner, t: float) -> None:
        ground = self._where(b, stage.die, t)[1]
        self._say(ground or stage.say, t, gap=2 if ground else 3)       # three hits come 2.5 s apart, maybe all on one ground

    def _fan_q(self) -> SkillTimer | None:
        return next((h.skills["Q"] for h in self.hands if h.role == "fan"), None)

    @property
    def bombs_end(self) -> float | None:
        """When the bombs go off. They always do so the same time after the prompt appeared; the red number on them only
        counts where it says something else, because then the prompt was not seen from its start."""
        clock, read = self.bombs_clock, self.bombs.end
        return read if clock is None or read is not None and abs(read - clock) > 1 else clock

    def _bomb_step(self, t: float) -> str:
        """What a healer should do about the bombs: keep the circle, cast it, hold the second press back, press again."""
        end = self.bombs_end
        if end is None or not self._healer or not self._alive() or not -3.0 < end - t < AHEAD:
            return ""
        q, left = self._fan_q(), end - t
        second = q.second_left(t) if q is not None else None
        if second is None or second <= 0:
            self._dew_then = self.dew or 0.0
        if second is not None and second > max(left, 0.0):       # cast a moment ago: it still counts when they go off
            # with less than half a second left for it, it is better to call for any other heal
            if q.status(t)[0] == "again" and q.follow_seen - q.follow_since >= 0.05 and (left > 0 or second > 0.5 or self._healed_for == end):
                self._lit_at = t
                if left > 0:
                    return "wait"
                self._healed_for = end               # it could be pressed after they went off, and that is all there is to do
                return "again"
            if SECOND_PRESS - second < 0.6:          # it takes up to half a second to light up
                return "wait" if self._dew_then > 1.5 else "single"
            if left > 0:
                return "single"
        if left <= 0:
            return "late" if left > -1.5 and (self._healed_for is None or abs(self._healed_for - end) > 2) else ""
        state, cooldown = q.status(t) if q is not None else ("unknown", 0.0)
        if state in ("cooldown", "again") and cooldown > min(left - 0.2, 0.3):
            return "none" if cooldown > left - 0.2 else "soon" if left <= CIRCLE else "keep"
        return "cast" if left <= CIRCLE else "keep"

    def _bomb_alert(self, step: str, t: float) -> Alert:
        end = self.bombs_end
        left, since = max(0.0, end - t), end - CIRCLE
        self._dry = self.dew is not None and self.dew < (DEW - 0.05 if self._dry else DEW - 0.5)      # it comes in small steps
        if step == "again":
            return Alert("再按扇Q", "趁二段还在，把全队抬满", "heal", "now", self._fan_q().second_left(t), SECOND_PRESS, end)
        if step == "late":
            return Alert("马上抬血", "", "heal", "now", None, None, end)
        if step in ("wait", "single"):
            why = "第二下已经用掉了" if t - self._lit_at < SECOND_PRESS else "露水不够 3 滴，按不出第二下"
            call, hint = ("等炸完 再按", "第二下留到炸完，现在先别按") if step == "wait" else ("等炸完 抬血", why + "，准备别的奶")
            return Alert(call, hint, "heal", "windup", left, NEAR, since)
        if step in ("cast", "soon"):
            return Alert("放奶圈 扇Q" if step == "cast" else "扇Q 一好就放", "炸完马上再按一次", "heal", "windup", left, NEAR, since)
        if step == "none":
            return Alert("准备抬血" if left <= 3 else "算珠要炸", "炸完全队只剩两成血；扇Q 没转好，准备别的奶", "heal", "windup", left, NEAR, end - (3 if left <= 3 else NEAR))
        hint = "攒够 3 滴露水，不然扇Q 按不出第二下" if self._dry else "留着扇Q 和 3 滴露水；炸前两秒放，炸完再按"
        if left < 6 and self.held is not None and self.held.role != "fan":
            hint = "先按 TAB 换到扇子"
        return Alert("算珠 留着奶圈", hint, "heal", "windup", left, NEAR, end - NEAR)

    def _bomb_calls(self, t: float) -> None:
        """Spoken: keep it, a warning some seconds before they go off, the last seconds, and what to do right after."""
        step, end = self._bomb_step(t), self.bombs_end
        left = end - t if step else 0.0
        if step == "none" and 0 < left <= 3:
            step = "ready"
        if step != self._bomb_said:
            self._bomb_said = step
            if step == "cast" and left < 0.9:        # too late to be followed, and it would talk over what comes at zero
                step = ""
            self._say({"keep": "先留奶圈", "cast": "放奶圈", "ready": "准备抬血", "soon": "准备抬血", "again": "再按一次", "late": "抬血"}.get(step, ""), t, gap=15 if step == "keep" else 2)
        if step == "keep" and left < 5 and self.held is not None and self.held.role != "fan":
            self._say("换扇子", t, gap=15)
        n = math.ceil(left)
        if left > 0 and (n == 1 or n == 2 and step == "ready"):
            self._say(COUNT[n - 1], t, gap=3)

    def set_text(self, banner: Banner, title: str, text: str, score: float, t: float, final: bool = True) -> bool:
        """Takes what was read. While it is not `final`, doubtful words are shown but not spoken: they may still be
        fading in or be covered. May be called again with a better reading. True when nothing is left to learn."""
        meaning = self.book.explain(title, text, score, self._healer)
        old = self.meanings.get(banner.id)
        if old is not None and (old.sure or not meaning.sure):
            meaning = old                            # nothing better than before
        banner.settled = meaning.sure
        if meaning is not old:
            if not self._learn(banner, title, meaning):
                return True                          # it was the prompt before, seen again
        if meaning.sure or final:
            self._place_it(banner, meaning)
        phase, left = banner.status(t)
        # not when it is over in a moment: after a revival a prompt may be seen first when its line is nearly full
        late = phase == "windup" and len(banner.points) >= 2 and min(b for _, b in banner.points[-2:]) > 0.9
        useful = (t - banner.started < 2.0 and not late) or (phase == "windup" and left is not None and left > 1.0)
        ready = meaning.sure or final or not meaning.doubt
        if ready and self._called.get(banner.id) != meaning.say:         # also when it turns out to be another one
            self._called[banner.id] = meaning.say
            if meaning.then is not None and phase == "strike":
                self._second_stage(t)                # first seen when the first part was already over
            elif meaning.say and useful and self._believable(banner, t):
                self._say(meaning.say, t, gap=0.0)
        return meaning.sure

    def _learn(self, banner: Banner, title: str, meaning: Meaning) -> bool:
        banner.title, banner.text, banner.key = title.strip("·. "), meaning.text, meaning.key
        if self.banners.rejoin(banner):
            joined = self.banners.current
            if joined is None:
                return False
            if joined.id in self.meanings and self.meanings[joined.id].sure:
                if self.meanings[joined.id].done is not None and self._landed.get(joined.id) is self.meanings[joined.id].done:
                    del self._landed[joined.id]      # it was only covered, the task goes on
                    self.follow = None
                if self.meanings[joined.id].then is not None and joined.id not in self._landed:
                    self._staged = joined            # it had been given up when it seemed to be gone
                return False
            banner = joined                          # the first half never got its words
            banner.title, banner.text, banner.key = title.strip("·. "), meaning.text, meaning.key
        p = self.banners.gone
        if p is not None and p is not banner and p.key and p.key == meaning.key and p.id in self._landed and banner.started - p.last_seen < 8 and banner.points and banner.points[0][1] > 0.05:
            # in sight again while its line runs back: the attack is over, there is nothing more to call
            self.meanings[banner.id], self._landed[banner.id], self._called[banner.id] = meaning, self._landed[p.id], meaning.say
            return True
        self.banners.recall(banner)
        self.meanings[banner.id], banner.early = meaning, meaning.early
        if self._staged is banner:
            self._staged = None                      # belonged to the earlier reading
        if meaning.comes:
            stage = Stage(meaning.kind, meaning.call, "", meaning.tip, meaning.comes, then=meaning.then)
            self.follow, self._landed[banner.id] = Follow(stage, banner, banner.started), stage
        elif meaning.then is not None:
            self._staged = banner
        return True

    def _second_stage(self, t: float) -> None:
        """Starts the second stage of a prompt when its line is full, and ends it."""
        b = self._staged
        if b is not None:
            stage = self.meanings[b.id].then
            on_screen = b is self.banners.current
            full = b.hit_at if b.burning_since is not None else None
            if full is None and b.full_at is not None and b.speed_known and b.last_seen > b.hit_at - 0.7:
                full = b.hit_at                      # it may leave the screen in the very moment it is full
            if full is not None and t >= full - stage.lead and t - full < 1.0:
                self._tell(stage, b, t)
            if full is not None and t >= full:
                self.follow, self._staged = Follow(stage, b, full), None
                self._landed[b.id] = stage
            elif not on_screen and (b.full_at is None or t > b.hit_at + 1 or b.last_seen < b.hit_at - 0.7):
                self._staged = None                  # broken off
        self._solved(t)
        f = self.follow
        if f is not None and f.stage.sealed:
            self._locked_up(f, t)
            return
        if f is not None and f.due is not None and f.stage.then is not None and t >= f.due:
            f = self.follow = Follow(f.stage.then, f.banner, f.due)
            self._landed[f.banner.id] = f.stage
            self._tell(f.stage, f.banner, t)
        if f is not None:
            over = t > f.due + 0.3 if f.due is not None else f.banner is not self.banners.current
            if over or self._broken_off(f, t) or not self._fighting(t):
                self.follow = None

    def _solved(self, t: float) -> None:
        """A task of the group ends before its line is full: the prompt just goes away, and something follows at once."""
        if t - max(self.hud_seen, self.boss_seen) > 0.4:
            return                                   # everything is gone: a death, a film or a menu
        b = self.banners.gone
        meaning = self.meanings.get(b.id) if b is not None and b.id not in self._landed else None
        if meaning is None or meaning.done is None or not SOLVED <= t - b.last_seen < meaning.done.after or self.banners.current is not None:
            return
        early = b.full_at is None or b.last_seen < b.hit_at - 0.7
        if early and b.last_seen - (b.begun or b.started) >= meaning.least and self.boss_health > 0.02 and self._fighting(t):
            self.follow = Follow(meaning.done, b, b.last_seen)
            self._landed[b.id] = meaning.done
            self._tell(meaning.done, b, t)

    def _locked_up(self, f: Follow, t: float) -> None:
        """Nobody can use a skill, until he has found the way out. That takes some players twice as long as others."""
        if self._grouped(t) and not self._all_down():
            self.prompt_seen = t                     # the bar of the boss is often not to be read in the fog, the list of players is
        if t - self.hud_seen > 0.3:
            self._back = None                        # the grey flash of a death looks like skills for a moment
        elif self._back is None:
            self._back = t
        out = t - f.since > 3 and self._back is not None and t - self._back >= 0.5
        if out and f.stage.then is not None and self._fighting(t):
            self.follow = Follow(f.stage.then, f.banner, t)
            self._landed[f.banner.id] = f.stage.then
            self._tell(f.stage.then, f.banner, t)
        elif out or t - f.since > LOCKED or not self._fighting(t):
            self.follow = None

    def _struck(self, b: Banner, t: float) -> bool:
        """Its attack is over although the game still shows it, and nothing comes after it."""
        if b.id in self._landed:
            return self.follow is None and self._landed[b.id].after is not None
        if b.hit_at is None:
            return False
        if b.burning_since is not None:
            return b.over_at is not None and t > b.over_at + 0.35
        full = b.early > 0 or (b.points and b.points[-1][1] > 0.9)
        return bool(full) and t > b.hit_at + 0.5

    def _broken_off(self, f: Follow, t: float) -> bool:
        """The game took its prompt away long before a long attack should be over."""
        b = f.banner
        if (f.stage.after or 0) < 12 or b is self.banners.current or b.over_at is None:
            return False
        return t - b.last_seen > 3 and b.last_seen < b.over_at - 3

    def _skills(self, s: SkillsReading, t: float) -> None:
        if not s.visible or s.hand is None:
            return
        hand = max(self.hands, key=lambda h: float(h.look @ s.hand), default=None)
        known = hand is not None and float(hand.look @ s.hand) >= SAME_WEAPON
        if not known and not s.sure:
            return                                   # a loading bar or a light menu page, not a weapon
        self.hud_seen = t
        if s.dew is not None:
            # the drops fade while weapons are swapped; the skill that uses them up takes three at once
            fell = self.dew is not None and s.dew < self.dew - 0.5
            self._dew_fell = (self._dew_fell or t) if fell else None
            if not fell or t - self._dew_fell > 0.3:
                self.dew, self._dew_fell = s.dew, None
        if not known:
            self._new_hand.append(s.hand)
            steady = len(self._new_hand) >= 5 and float(self._new_hand[-1] @ self._new_hand[-4]) > 0.97
            if not steady:
                return
            hand = _Hand(s.hand)
            near = [s.hand] if s.tab is None else emblems_near(s.tab)
            for role, look in self.healer_looks.items():
                if max(float(look @ e) for e in near) >= SAME_WEAPON:
                    self._take_for(hand, role)       # the other one is its usual partner; its own skills say in a moment whether that is right
            away = bool(self.hands) and t - max(h.last_held for h in self.hands) > AWAY
            if away or len(self.hands) == 2:
                for m in self.members:
                    m.role = ""                      # another character or style; the list says it again if it is still there
            if away:
                self.hands.clear()                   # the skills were gone and come back with a new weapon
            self.hands.append(hand)
            self.keys.doubt()                        # and maybe with other keys
            if len(self.hands) > 2:
                self.hands.remove(min(self.hands[:-1], key=lambda h: h.last_held))
        self._new_hand.clear()
        if hand is not self.held:
            for timer in self.held.skills.values() if self.held is not None else ():
                timer.follow_seen = -1e9             # the last pictures of a swap show the new weapon under the name of the old
            self.held, self._hand_since = hand, t
        hand.last_held = t
        if t - self._hand_since >= 0.25:             # a tile that still dissolves says nothing by itself
            self._prove(hand, s.slots)
        if t - self._hand_since >= 0.15:
            for name, timer in hand.skills.items():
                if name in s.slots:
                    timer.update(s.slots[name], t)
        if bool(s.first_page) != self.both_pages:
            self.both_pages = not self.both_pages
            self.mystic.clear()                      # what was taken for one page belongs to the other
        if s.page is not None and not self.both_pages:
            self.page = s.page
        for page, slots in ((0, s.first_page), (1, s.slots)) if self.both_pages else ((self.page, s.slots),):
            for name in MYSTIC_SLOTS:
                if name in slots:
                    timer = self.mystic.get((page, name))
                    if timer is None:
                        timer = self.mystic[page, name] = SkillTimer()
                        timer.looks = self.mystic_looks
                    timer.update(slots[name], t)

    def _take_for(self, hand: _Hand, role: str) -> None:
        hand.role = role
        for key, timer in hand.skills.items():
            pictures = self.first_pictures[role][key] if role else []
            timer.picture, timer.drawing, timer.looks, timer.second_picture = pictures[0] if pictures else None, None, [(drawing_of(p), p) for p in pictures], None
            timer.second_for = timer.usual_total = None
        if role == "fan":
            hand.skills["Q"].second_picture = self.second_look

    def _prove(self, hand: _Hand, slots: dict) -> None:
        """What a weapon is, by its own skills. The tile for swapping only shows the other one, and that stays the same when the
        player exchanges this one in the menu, so the question is never closed."""
        seen = {key: slots[key].drawing for key in ("Q", "E") if key in slots and slots[key].state == "ready" and slots[key].drawing is not None}

        def alike(role: str, key: str) -> float:
            return max(float(d @ seen[key]) for d in self.looks[role][key])

        found = next((role for role, key in (("fan", "Q"), ("fan", "E"), ("umbrella", "Q")) if key in seen and alike(role, key) >= SAME_SKILL), "")
        if not found and "E" in seen and alike("umbrella", "E") >= SAME_SKILL and (
                any(h.role == "fan" and h.proof["fan"] >= PROVEN for h in self.hands) or any(m.me and m.role == "healer" for m in self.members)):
            found = "umbrella"                       # beside the healer's own fan, or in the hands of a healer, it can only be the healer's
        if found:
            hand.proof[found] = min(hand.proof[found] + self.step, PROVEN)
            hand.proof[""] = 0
            if hand.proof[found] >= PROVEN and hand.role != found:
                self._take_for(hand, found)
        elif hand.role and any(alike(hand.role, key) < OTHER_SKILL for key in seen):
            hand.proof[""] += self.step              # one skill that is not its own says that it is something else
            if hand.proof[""] >= (10 if hand.proof[hand.role] >= PROVEN else 5) * PROVEN:
                hand.proof[hand.role] = 0
                self._take_for(hand, "")

    def _buffs(self, readings: list, t: float) -> None:
        if readings or t - self.hud_seen > 0.3:
            self._no_buffs_since = None
        elif self._no_buffs_since is None:
            self._no_buffs_since = t
        if readings or (self._no_buffs_since is not None and t - self._no_buffs_since > 0.5):
            self.buffs_seen_at = t                   # with the skills on the screen an empty row is really empty
        for r in readings:
            scores = np.array([shape @ r.shape for shape in self.icon_shapes])
            best = int(scores.argmax()) if len(scores) else -1
            # thin drawings vary more, above all while they darken: such an icon may bring its own limits
            limits = self.buff_info.get(self.icon_ids[best], {}) if best >= 0 else {}
            running = best >= 0 and self.icon_ids[best] in self.buffs and t - self.buffs[self.icon_ids[best]].last_seen < 0.6
            alike = limits.get("keep" if running and "keep" in limits else "alike", SAME_ICON)
            if best < 0 or scores[best] < alike:
                if r.mismatch > 0.05 or (best >= 0 and scores[best] > 0.62):
                    continue                        # covered or fading, not a new icon
                if t - self.hud_seen > 0.3:
                    continue                        # without the skills it is a menu: robes and planks pass for icons
                self.unknown_icons.append((str(t), r.shape))
                twins = [1 for _, shape in self.unknown_icons[-40:] if float(shape @ r.shape) > 0.93]
                if len(twins) < 8:
                    continue
                key = f"new{max((int(i[3:]) for i in self.icon_ids if i.startswith('new')), default=0) + 1}"
                self.icon_ids.append(key)
                self.icon_shapes.append(r.shape)
                self.buff_info[key] = {"name": ""}
                best = len(self.icon_ids) - 1
            key = self.icon_ids[best]
            info = self.buff_info.get(key, {})
            timer = self.buffs.get(key)
            if timer is None:
                timer = self.buffs[key] = BuffTimer(key, info.get("length"))
                if info.get("varies"):               # with the equipment: start from what is usual and measure
                    timer.known_length = False
            timer.update(r, t)

    def _active(self, key: str, t: float) -> BuffTimer | None:
        timer = self.buffs.get(key)
        if timer is None:
            return None
        if self.buffs_seen_at - timer.last_seen > 0.35:
            return None                              # the row is there and the icon is not
        left = timer.remaining(t)
        if t - self.buffs_seen_at > 0.5 and (left is None or left <= 0):
            return None                              # row hidden: trust the clock only
        return timer if t - timer.last_seen < 90 else None

    def _boss(self, b, t: float) -> None:
        if b is None:
            if t - self.boss_seen > 1:               # what was nearly empty then says nothing any more
                self.near_since, self._few = None, 0
            if t - self.boss_seen > 3:               # it died while it was exhausted
                self.exhausted_since = None
            return
        self.boss_seen = t
        if b.health is not None:
            self.boss_health = b.health
            self.course.see(b.health, t)
        self._shield(b.health is None and not b.locked, t)
        if b.locked:                                 # it can be neither hurt nor exhausted now
            self.near_since, self._few, self._glow = None, 0, 0
            return
        if b.exhausted:
            if self._glow == 0:
                self._glow_since = t
            self._glow += 1
            self._recovered = 0
            # sparks and gold behind the bar look the same for a moment; a break comes when little was left
            needed = 0.2 if self._stamina_before < 0.25 else 0.6
            if self.exhausted_since is None and self._glow >= 3 and t - self._glow_since >= needed:
                self.exhausted_since = self._glow_since
        else:
            self._glow = 0
            if b.stamina is not None:
                self._stamina_before = b.stamina
            if self.exhausted_since is not None and b.stamina is not None and b.stamina > 0.04:
                self._recovered += 1
                if self._recovered >= 2:
                    self.exhausted_since = None
        if self.exhausted_since is None:
            self.hits = 0
        elif b.hits > self.hits:
            self.hits, self._hit_at = b.hits, t
        # five percent are about seven seconds; ten were anything from nine to thirty-six
        if self.exhausted_since is not None or (not b.exhausted and b.stamina is not None and b.stamina > 0.07):
            self.near_since = None
        elif b.stamina is not None and b.stamina < 0.05:
            self._few += 1
            if self._few >= 3:                       # a single picture may be wrong
                self.near_since = self.near_since or t
        if b.exhausted or b.stamina is None or b.stamina >= 0.05:
            self._few = 0
        if b.stamina is not None and (not b.exhausted or self.exhausted_since is not None):
            self.stamina = b.stamina if self.stamina is None or abs(b.stamina - self.stamina) < 0.2 else 0.5 * (self.stamina + b.stamina)

    def _party(self, readings: list, t: float) -> None:
        if not readings:
            return
        if len(readings) != len(self.members):
            self._party_doubt = getattr(self, "_party_doubt", 0) + 1
            if self.members and self._party_doubt < 6:
                return
            self.members = [_Member() for _ in readings]
            self.places, self.called = [], []
        self._party_doubt = 0
        self.party_seen = t
        for m, r in zip(self.members, readings):
            m.name = r.name
            if r.role and r.role != m.badge[0]:
                m.badge = r.role, t
            if r.role and (not m.role or t - m.badge[1] > NEW_ROLE):
                m.role = r.role
            if r.sure or r.down:                    # a flash can cover a tile: keep what was last seen
                m.health = r.health
            if r.me is not None:
                m.me = r.me
            elif r.sure and not r.marked:            # the red of a mark tints the names as well
                colour = r.name.astype(np.int16)
                ink = colour.max(axis=2) > 170
                if ink.sum() > 60:
                    m.warmth += 0.2 * (float(np.median(colour[ink][:, 2] - colour[ink][:, 0])) - m.warmth)
            if r.down:
                m.down_since = m.down_since or t
            elif r.sure:
                m.down_since = None
            if r.marked and not r.down:
                if m.marked_since is None or t - m.mark_seen > 0.6:
                    m.marked_since, m.announced = t, False
                m.mark_seen = t
            elif t - m.mark_seen > 0.6:
                m.marked_since = None
            hurt = m.health < LOW and m.down_since is None
            m.low_since = (m.low_since or t) if hurt else None
            if m.health < 0.9 or m.down_since is not None:
                self.hurt_at = m.hurt_at = t
        self._healths.append((t, sum(m.health for m in self.members) / len(self.members)))
        if all(r.me is None for r in readings):      # only the player's own name is orange
            warmest = max(self.members, key=lambda m: m.warmth)
            for m in self.members:
                m.me = m is warmest and m.warmth > 40

    def rank(self, ranked: list[str], members: list[str]) -> bool:
        """Takes the names in the damage panel, first place first, and those of the party, empty where one could not be
        read: the row of a fallen player is dark. True when the ranking has changed."""
        if len(members) != len(self.members):
            return False
        self.called = [new or old for new, old in zip(members, self.called or [""] * len(members))]
        found = places(ranked, self.called)
        if sum(p is not None for p in found) < 2 or found == self.places:
            return False
        self.places = found
        return True

    # ---- facts used by the rules -----------------------------------------------------------------

    def _marked(self, t: float) -> list[int]:
        return [i for i, m in enumerate(self.members) if m.marked_since is not None and t - m.mark_seen < 0.5 and m.mark_seen - m.marked_since >= 0.15]

    @property
    def _many(self) -> int:
        """How many hurt players call for a group heal."""
        return 2 if len(self.members) <= 5 else 3

    @property
    def _heals(self) -> bool:
        """What the badge in the list says; without it fan and umbrella, although they also belong to a damage style."""
        me = next((m for m in self.members if m.me), None)
        return me.role == "healer" if me is not None and me.role else any(h.role for h in self.hands)

    @property
    def _healer(self) -> bool:
        """The one the advice about the umbrella is for."""
        return self._heals and any(h.role for h in self.hands)

    def _fighting(self, t: float) -> bool:
        # a known prompt says so as well: with a bomb in hand the skills, the party and even the red of the boss bar go
        return t - max(self.boss_seen, self.prompt_seen) < 5

    def _engaged(self, t: float) -> bool:
        """Also while the boss bar turns gold or is covered, up to a quarter of a minute in one of the raid's phases: the
        list of players is still there then. A bar that was empty when it left means the boss is dead."""
        return self._fighting(t) or (t - self.boss_seen < 60 and self.boss_health > 0.03 and self._grouped(t))

    def _grouped(self, t: float) -> bool:
        return t - self.party_seen < 2 and len(self.members) >= 2

    def _believable(self, b: Banner, t: float) -> bool:
        """Boss prompts come with a boss bar or with a list of players. Without both, only known words count."""
        meaning = self.meanings.get(b.id)
        return self._engaged(t) or self._grouped(t) or (meaning is not None and meaning.sure)

    def _fallen(self, t: float) -> list[int]:
        return [i for i, m in enumerate(self.members) if m.down_since is not None and t - m.down_since > 0.5 and not m.me]

    def _first_to_revive(self, t: float) -> int | None:
        """Of the team-mates who are down the one with the most damage."""
        place = self.places if len(self.places) == len(self.members) else [None] * len(self.members)
        return min(self._fallen(t), key=lambda i: (place[i] or 99, i), default=None)

    def _alive(self) -> bool:
        me = next((m for m in self.members if m.me), None)
        return me is None or me.down_since is None

    @property
    def _throws(self) -> bool:
        """A healer who has the umbrella with him, seen and not only supposed: a fan goes with a sword as well, and then there is
        nothing to throw, to call back or to put up again."""
        return self._healer and any(h.role == "umbrella" and h.proof["umbrella"] >= PROVEN for h in self.hands)

    def _umbrella_out(self, t: float) -> bool:
        return self._active("qianshi", t) is not None

    # ---- sound -----------------------------------------------------------------------------------

    def _say(self, what: str, t: float, gap: float) -> None:
        """Every call belongs to the prompts of the boss and is silent with them; that many are nearly dead, to the health of the party as well."""
        heard = "alert" in self.open or what == "#low" and "party" in self.open
        if what and heard and t - self._said.get(what, -1e9) >= gap:
            self._said[what] = t
            self.sounds.append((t, what))

    def _voice(self, t: float) -> None:
        if not self._fighting(t) or not self._alive():
            return
        if t - max(self.hud_seen, self.party_seen, self.boss_seen, self.prompt_seen) > 1:
            return                                   # the screen of a fallen player, a film, a loading picture
        marked = [i for i in self._marked(t) if not self.members[i].announced]
        if len(marked) in (1, 2) and self._reacting(t) and not any(self.members[i].me for i in marked):
            marked = []                              # somebody else: as soon as the hit is over
        if marked:
            for i in marked:
                self.members[i].announced = True
            if any(self.members[i].me for i in marked):
                self._say("全体点名" if len(marked) >= 3 and len(self.members) <= 5 else "点你了", t, gap=2)
            elif len(self.members) > 5:
                pass                                # ten players: the red frame shows it, only your own is called out
            elif len(marked) >= 3:
                self._say("队友点名", t, gap=4)      # everybody but the player
            else:
                self._say(f"{marked[0] + 1}号点名", t, gap=20)       # the frame shows it all the time
        low = sum(m.low_since is not None and t - m.low_since >= 0.5 for m in self.members) if t - self.party_seen < 1 else 0
        if low < self._many:
            self._told_low = False
        elif not self._told_low and t - self._said.get("#low", -1e9) >= 12:
            self._told_low = True                    # only when it gets bad, not while it stays bad
            self._say("#low", t, gap=12)
        b = self.banners.current
        if b is not None:
            phase, left = b.status(t)
            meaning = self.meanings.get(b.id)
            then = meaning.then if meaning is not None else None
            # the full line is the moment that counts, or the one from which on the ground kills
            timed = meaning is not None and meaning.count and (meaning.kind in TIMED or meaning.beep or (then is not None and (then.kind == "dodge" or then.kind in TIMED and not then.after)))
            if phase == "windup" and left is not None and timed:
                self._count(str(b.id), left, t, t - b.started, meaning.sure, meaning.dice > 0)
        self._bomb_calls(t)
        self._keep_call(t)
        self._lamp_call(t)
        self._shield_call(t)
        f = self.follow
        if f is not None and f.due is not None and (f.stage.kind in TIMED or f.stage.count):
            self._count(f"{f.banner.id} {f.since:.2f}", f.due - t, t, t - f.since, True, self.meanings[f.banner.id].dice > 0)
        if self.exhausted_since is not None:
            step = self._break_step(t)
            if step != self._step:
                self._step, self._step_since = step, t
            # recalled just before the break, the umbrella still counts as out for a third of a second
            if step and (step != "收伞" or t - self._step_since >= 0.5):
                self._say(step, t, gap=15)
        elif self.near_since is not None and t - self.near_since > 0.2:
            self._say("快气竭了", t, gap=45)
        if t - self.hud_seen > 1:
            self.umbrella_missing_since = None       # the skills were gone: start counting when they are back
        if self._throws and t - self.hud_seen < 0.6 and t - self.buffs_seen_at < 0.6:
            little = self.stamina is not None and self.stamina < 0.15      # it would have to come back at once
            busy = self.near_since is not None or little or (self.exhausted_since is not None and self._break_step(t) != "补伞")
            if self._umbrella_out(t) or busy:
                self.umbrella_missing_since, self._nagged = None, False
            else:
                self.umbrella_missing_since = self.umbrella_missing_since or t
                # and not while everybody still waits for the start
                quiet = self.banners.current is None and self.follow is None and 0.03 < self.boss_health < 0.995
                if t - self.umbrella_missing_since > 8 and not self._nagged and quiet:
                    self._say("补伞", t, gap=60)
                    self._nagged = True

    def _keep_call(self, t: float) -> None:
        """Spoken: keep the circle, once for every such hit and only when the player could cast it before that; and to heal
        when it has landed. The clock says what to wait for, the health of the group that it is there."""
        left, q = self._keep(t), self._fan_q()
        state, cooldown = q.status(t) if q is not None else ("unknown", 0.0)
        if left is not None:
            if abs(t + left - self._kept_for) > 8:
                self._kept = False                   # that is another one
            self._kept_for = t + left
            if not self._kept and left > 3 and not self._bomb_step(t) and (state == "ready" or state == "cooldown" and cooldown < min(1.5, left - 2)):
                self._kept = True
                self._say("先留奶圈", t, gap=6)
        if self._kept and abs(t - self._kept_for) < 4 and self._struck_all(t):
            self._kept, self._hit_for = False, self._kept_for
            if state == "ready":
                self._say("抬血", t, gap=3)

    def _struck_all(self, t: float) -> bool:
        """The group has just lost a fifth of all its health or more."""
        recent = [h for at, h in self._healths if t - at < 1.5]
        return len(recent) > 2 and max(recent) - recent[-1] >= 0.2

    def _count(self, what: str, left: float, t: float, running: float, known: bool, dice: bool) -> None:
        """Three, two, one before the moment that counts, for attacks whose time is known; not into the call that has only
        just begun. Where grounds are called by their number it ticks instead. For all others a beep in the last second."""
        n = math.ceil(max(left, 0.01))
        if n > 3 or n >= self._counted.get(what, 4):
            return
        self._counted[what] = n
        if n == 1 and known and running < 0.3:
            return                                   # the call itself is being spoken
        if n == 1:
            self._say(COUNT[0] if known and not dice else "#beep", t, gap=0.3)
        elif known and running > 1.4 and left > n - 0.5:
            self._say("#tick" if dice else COUNT[n - 1], t, gap=0.3)

    def _reacting(self, t: float) -> bool:
        """Something has to be deflected, dodged or jumped within moments."""
        b = self.banners.current
        meaning = self.meanings.get(b.id) if b is not None else None
        phase, left = b.status(t) if b is not None else ("", None)
        return meaning is not None and meaning.kind in TIMED and phase == "windup" and left is not None and left < 3

    def _break_step(self, t: float) -> str:
        """What a healer should do with the umbrella while the boss is exhausted."""
        if self.exhausted_since is None:
            return ""
        gone = t - self.exhausted_since
        if not self._throws:
            return "气竭" if self._break_left(t) > 0 else ""
        if not self._alive() or t - self.hud_seen > 1.5:
            return ""                                # on the ground or held: nothing can be thrown
        out = self._umbrella_out(t)
        if out != self._out_now:
            self._out_now, self._out_changed = out, t
        settled = t - self._out_changed > 0.4 or gone < 0.4
        if self._break_id != self.exhausted_since:
            self._break_id, self._had_in_hand, self._break_done = self.exhausted_since, False, False
        if settled and not out:
            self._had_in_hand = True
        if settled and out and self._had_in_hand:
            self._break_done = True                  # thrown (or the player decided otherwise) and put back up
        if self._break_done or gone > BREAK + PER_HIT * HITS or (out and self._had_in_hand):
            return ""
        # done with ten hits, or let go earlier; and too late to begin when it could not be finished any more
        thrown = self.hits >= HITS or (self.hits and t - self._hit_at > 1.2)
        if thrown or (not self.hits and gone > 8.5):
            return "" if out else "补伞"
        return "收伞" if out and not self.hits and not self._coming_back(t) else "丢伞"

    def _umbrella_skill(self, key: str) -> SkillTimer | None:
        return next((h.skills[key] for h in self.hands if h.role == "umbrella"), None)

    def _coming_back(self, t: float) -> bool:
        """Both umbrella skills call it in; its buff goes half a second later."""
        return any(s is not None and s.status(t)[0] == "cooldown" and t - s.lit_at < 1 for s in map(self._umbrella_skill, "QE"))

    def _break_left(self, t: float) -> float:
        gone = t - self.exhausted_since
        # a healer's throw is counted on until it is too late for it
        hits = HITS if self._throws and (self._break_step(t) in ("收伞", "丢伞")) else self.hits
        return max(0.0, BREAK + PER_HIT * hits - gone)

    def _break_hint(self, step: str, t: float) -> str:
        if step == "丢伞" and self.hits:
            return f"按住别松  {self.hits}/{HITS}"
        tab = "先按 TAB，" if self.held is not None and self.held.role == "fan" else ""
        q = self._umbrella_skill("Q")                # makes everybody hit harder for as long as a break lasts
        quick = q is not None and q.status(t)[0] == "ready" and self._break_left(t) > 6
        if step == "收伞":
            return tab + ("放伞Q（会自动收伞），再长按重击" if quick else "按伞E收回，再长按重击")
        return {"丢伞": tab + ("先放伞Q，再长按重击" if quick else "手持伞，长按重击"), "补伞": "伞E 重新放出", "气竭": "首领虚弱，集中输出"}.get(step, "")

    def take_sounds(self) -> list[tuple[float, str]]:
        out = list(self.sounds)
        self.sounds.clear()
        return out

    # ---- output ----------------------------------------------------------------------------------

    def scene(self, t: float) -> Scene:
        s = Scene(t)
        # swinging on a thread or held by the boss, the game takes the skills away for a long time: just then the
        # prompts and the party matter most
        fight = self._engaged(t)
        s.visible = t - self.hud_seen < (6 if fight else 1.2) or (self._fighting(t) and (self._alive() or t - self.hud_seen < 12))
        # a loading screen, a menu or a film takes everything away at once, and so does this
        if t - max(self.hud_seen, self.boss_seen, self.party_seen, self.prompt_seen) > 0.8:
            s.visible = False
        s.stamina, s.held_since, s.low = self.stamina, self._hand_since, self.low
        if any(h.role for h in self.hands):          # other weapons have none, and dark ground in its place looks empty
            s.dew = self.dew
        s.exhausted_for = t - self.exhausted_since if self.exhausted_since is not None else None
        s.cells = self._cells(t)
        s.chips = self._chips(t)
        place = self.places if len(self.places) == len(self.members) else [None] * len(self.members)
        s.party = [
            Row(i + 1, m.health, (t - m.marked_since) if i in self._marked(t) and m.marked_since is not None else None, m.down_since is not None and t - m.down_since > 0.5, m.me, m.name, m.role, place[i])
            for i, m in enumerate(self.members)
        ] if (t - self.party_seen < 6 if fight else self._grouped(t) and t - self.hurt_at < 4) else []
        first = self._first_to_revive(t)
        for r in s.party:
            r.first = first is not None and r.number == first + 1 and r.place is not None
            if r.me and (fight or t - self.members[r.number - 1].hurt_at < 4):
                s.own = r
        s.healer = self._heals
        s.alert, s.side = self._alerts(t)
        s.names, s.words = self._names, self._words(t)
        s.coming = self.course.coming(t) if fight else []
        return s

    def _cells(self, t: float) -> list[Cell]:
        cells: list[Cell] = []
        living = [m.health for m in self.members if m.down_since is None]
        hurt = sum(h < 0.65 for h in living)
        lowest = min(living, default=1.0)
        # fixed places from the first second on: fan left, umbrella right; others in the order seen, where there is room
        places_of = {"fan": 0, "umbrella": 1}
        free = [n for n in (0, 1) if n not in [places_of.get(h.role) for h in self.hands]]
        for hand in self.hands:
            n = places_of[hand.role] if hand.role else free.pop(0)
            held = hand is self.held
            for key, timer in hand.skills.items():
                state, left = timer.status(t)
                picture = timer.second_picture if state == "again" and timer.second_picture is not None else timer.picture
                cell = Cell(key, f"hand{n}", state, left, timer.total, picture, held, False, None, timer.ready_at, label=self.keys.names.get(key, key))
                if hand.role == "umbrella" and key == "Q":
                    active = self._active("zengshang", t)
                    cell.effect = active.remaining(t) if active else None
                    # another healer's buff counts: it does not stack. Near a break it is worth keeping.
                    saving = self.stamina is not None and self.stamina < 0.12 and self.exhausted_since is None
                    cell.good = state == "ready" and (cell.effect is None or cell.effect < 1.0) and not saving
                elif hand.role == "umbrella" and key == "E":
                    active = self._active("qianshi", t)
                    cell.effect = active.remaining(t) if active else None
                    if len(timer.looks) == 2 and t - self.buffs_seen_at < 1:
                        cell.picture = timer.looks[1 if active else 0][1]        # upright while it is out
                    if not held and state == "blocked":
                        cell.state = state = "ready"
                    little = self.exhausted_since is None and self.stamina is not None and self.stamina < 0.12
                    cell.good = active is None and state == "ready" and self._break_step(t) != "丢伞" and self.near_since is None and not little
                elif hand.role == "fan" and key == "Q":
                    timer.second_for, timer.usual_total = SECOND_PRESS, 20.0
                    cell.second = timer.second_left(t) if state == "again" else None
                    cell.keep = (self.bombs_end - t if self._bomb_step(t) == "keep" else self._keep(t)) if state == "ready" else None
                    cell.good = state == "ready" and (hurt >= self._many or lowest < 0.35) and cell.keep is None
                elif hand.role == "fan" and key == "E":
                    if not held and self.dew is not None and state in ("ready", "blocked"):
                        cell.state = state = "ready" if self.dew >= 2.95 else "blocked"
                    # with somebody on the ground nearby this key revives, and that has a price
                    cell.good = state == "ready" and lowest < HURT and not self._fallen(t)
                if not self._fighting(t):
                    cell.good = False
                cells.append(cell)
        art = self._wanted_art() if self._fighting(t) else ""
        for page, group, mark in ((0, "mystic<", "<"), (1, "mystic", "")) if self.both_pages else ((self.page, "mystic", ""),):
            for name in MYSTIC_SLOTS:
                timer = self.mystic.get((page, name))
                if timer is not None:
                    state, left = timer.status(t)
                    label = self.keys.names.get(mark + name, "" if mark else name)
                    cells.append(Cell(name, group, state, left, timer.total, timer.picture, True, state == "ready" and self._is_art(timer, art), None, timer.ready_at, label=label))
        if t - self.hud_seen > 0.6:                  # the game shows no skills or greys them all out
            for cell in cells:
                cell.good, cell.second, cell.keep = False, None, None
                if cell.state in ("ready", "again"):
                    cell.state = "unknown"
        return cells

    def _wanted_art(self) -> str:
        """The art of the player that is called for right now."""
        b = self.banners.current
        meaning = self.meanings.get(b.id) if b is not None and b.id not in self._landed else None
        return self.follow.stage.art if self.follow is not None else meaning.art if meaning is not None else ""

    def _is_art(self, timer: SkillTimer, art: str) -> bool:
        return art in self.arts and timer.drawing is not None and float(timer.drawing @ self.arts[art]) >= SAME_SKILL

    def _art_key(self, art: str) -> str:
        """The key the player has it on, empty when it is not carried."""
        for (page, name), timer in self.mystic.items():
            if self._is_art(timer, art):
                mark = "<" if self.both_pages and page == 0 else ""
                return self.keys.names.get(mark + name, "" if mark else name)
        return ""

    def _with_key(self, tip: str, art: str) -> str:
        """A tip that names an art says which key it is on."""
        key = self._art_key(art)
        return tip.replace(ARTS[art], f"{ARTS[art]}({key})", 1) if key else tip

    def _chips(self, t: float) -> list[Chip]:
        chips = []
        for key in self.buffs:
            timer = self._active(key, t)
            if timer is None:
                continue
            info = self.buff_info.get(key, {})
            left = timer.remaining(t)
            if info.get("hide"):
                continue
            quiet = info.get("quiet_above")
            if quiet is not None and left is not None and left > quiet and (timer.stacks or 0) >= info.get("full", 0):
                continue
            if left is not None and left < -0.3:
                continue
            chips.append(Chip(key, info.get("name", ""), timer.picture, None if info.get("timeless") else left, timer.stacks, timer.plate, bool(info.get("key"))))
        chips.sort(key=lambda c: (not c.important, c.left is None, c.left or 0))
        return chips

    def _undecided(self, b: Banner, t: float) -> bool:
        """Its words are not read yet, or not for certain. Until they are, the game's own are the best there is."""
        meaning = self.meanings.get(b.id)
        return (meaning is None or meaning.doubt) and t - b.started < READING

    def _looks_up(self, b: Banner) -> bool:
        """Something the player needs is behind its words, or may be."""
        return b.id in self._kept_free or b.id in self.meanings and self.meanings[b.id].look

    def _words(self, t: float) -> Words | None:
        b = self.banners.current
        if b is None:
            return None
        meaning = self.meanings.get(b.id)
        if meaning is not None and meaning.sure:
            return Words(not self._looks_up(b), meaning.wide, len(meaning.text))
        return Words(self._undecided(b, t))          # what is running already does not step aside for a moment only

    def _alerts(self, t: float) -> tuple[Alert | None, list[str]]:
        main: Alert | None = None
        side: list[str] = []
        later = ""
        b = self.banners.current
        p = self.banners.gone
        if b is not None and b.id not in self.meanings and p is not None and p.id in self.meanings and t - b.started < READING:
            # text still being read: most likely the same prompt, half covered or lost in a flash
            midway = b.burning_since is not None or (b.points and b.points[0][1] > 0.5)
            if b.started - p.last_seen < (1.5 if midway else 0.3) and (midway or not p.full_at or p.full_at > t):
                b = p
            elif b.started - p.last_seen < 0.5:
                b = None                             # the last one fading out, or a new one whose words come in a moment
        f = self.follow
        if b is not None and self._undecided(b, t) and f is not None and f.due is not None and b is not f.banner:
            b = None                                 # what is running keeps its place until the new words are read
        if b is not None and b.last_seen - b.started >= 0.05 and self._believable(b, t) and not self._struck(b, t) and not self._undecided(b, t):
            meaning = self.meanings.get(b.id)
            phase, left = b.status(t)
            span = (b.hit_at - b.started) if b.full_at else None
            # when the words cannot be read: every red prompt asks for a deflect
            red = b.colour == "red"
            now = self._landed.get(b.id, meaning)
            if meaning is not None and not meaning.count:
                left = span = None
            die = getattr(now, "die", 0) if b.id in self._landed else 1       # the first of the dice belongs to the line itself
            later = self._next_hits(b, die, t)
            main = Alert(
                self._where(b, die, t)[0] or now.call if now else "卸势" if red else "看提示",
                (now.tip or meaning.text) if now else "",
                now.kind if now else "parry" if red else "info",
                phase, left, span, b.started, self._looks_up(b),
            )
        if f is not None:
            left = max(0.0, f.due - t) if f.due is not None else None
            urgent = left is not None and left < 3 and f.stage.kind in TIMED and (main is None or main.left is None or main.left > left)
            # what is only good to know does not push aside what has to be done until a certain moment
            aside = main is not None and main.kind == "info" and left is not None and b is not f.banner
            if b is None or b is f.banner or urgent or aside:
                if left is None and main is not None and not f.stage.lead:
                    left = main.left                 # as long as the line takes to run back; "go now" has no time left
                if (urgent or aside) and main is not None and b is not f.banner:
                    side.append(main.call if main.left is None else f"{main.call}  {main.left:.0f}")
                later = self._next_hits(f.banner, f.stage.die, t)
                main = Alert(self._where(f.banner, f.stage.die, t)[0] or f.stage.call, f.stage.tip, f.stage.kind, "windup" if f.due is not None else "strike", left, f.stage.after, f.since, self._looks_up(f.banner))
            elif left:
                side.append(f"{self._where(f.banner, f.stage.die, t)[0] or f.stage.call}  {left:.0f}")
        if later:
            side.insert(0, later)
        rest = self.banners.leftover(t)
        if rest is not None and rest.full_at is not None:
            m = self.meanings.get(rest.id)
            side.append(f"{m.call if m else rest.title or '上一条'}  {rest.hit_at - t:.0f}")
        marked = self._marked(t)
        self._names = []
        if marked:
            mine = any(self.members[i].me for i in marked)
            raid = len(self.members) > 5
            standing = sum(m.down_since is None for m in self.members)
            if mine:
                side.insert(0, "点名：你" if len(marked) < standing else "点名：全体")
            elif len(marked) >= standing:
                side.insert(0, "点名：全体")
            elif not raid and len(marked) >= 3:
                side.insert(0, "点名：你以外的人")
            elif raid and len(marked) > 2:
                side.insert(0, f"点名：{len(marked)}人")
            else:
                # ten players carry no numbers anywhere, so only their names say who it is
                side.insert(0, "点名：" + ("" if raid else "、".join(f"{i + 1}号" for i in marked)))
                self._names = [self.members[i].name for i in marked if self.members[i].name is not None and (raid or len(marked) == 1)]
        first = self._first_to_revive(t)
        if first is not None and self._healer and self._alive() and self._fighting(t):
            newest = max(self.members[i].down_since for i in self._fallen(t))
            if t - newest < 12:                      # the game revives the nearest one unless he is picked like this
                side.append(f"救{first + 1}号：按住Ctrl点绿圈" if len(self.members) <= 5 else "救人：按住Ctrl点绿圈")
        if self.exhausted_since is not None:
            step = self._break_step(t)
            if step and main is None:
                main = Alert(step, self._break_hint(step, t), "break", "now", self._break_left(t), BREAK + PER_HIT * HITS, self.exhausted_since)
            elif step:
                side.append("首领气竭" if step == "气竭" else f"气竭：{step}")
        elif self.near_since is not None and self._fighting(t) and self._alive() and t - self.hud_seen < 1.5:
            hint = "留好爆发" if not self._throws else "准备收伞" if self._umbrella_out(t) else "准备丢伞"
            if main is None:
                main = Alert("快气竭", hint, "soon", "soon", None, None, self.near_since)
            else:
                side.append(f"快气竭：{hint}")
        if self._feeds(t):
            if main is None:
                main = Alert(f"捡绿光补灯 {self.lamp:.0%}", "找地上绿光按 F，五秒内跑到灯旁；捡一次等 20 秒", "interact", "now", None, None, self._fight_seen)
            elif self.lamp < LAMP_LOW:
                side.append(f"灯 {self.lamp:.0%}")
        shield = self._shield_left(t)
        if shield is not None:
            lasts, call, tip = SHIELDS[self._fight]
            hit = self._hidden_hit(t)
            if hit is not None and (main is None or main.kind not in TIMED):
                main = Alert(HIDDEN[hit[0]][2], HIDDEN[hit[0]][4], HIDDEN[hit[0]][1], "windup", hit[1], WARN, t + hit[1] - WARN)
            if main is None:
                main = Alert(call, tip, "attack", "windup", shield, lasts, self._shield_since)
            else:
                side.append(f"{call}  {shield:.0f}")
        art = self._wanted_art()
        if main is not None and art:
            main.text = self._with_key(main.text, art)
        step = self._bomb_step(t)
        left = self.bombs_end - t if step else 0.0
        if left > NEAR:
            side.append(f"{'留着扇Q，' if step == 'keep' else ''}算珠  {left:.0f}")
        elif step and (main is None or main.kind not in TIMED):
            if main is not None:
                side.append(main.call if main.left is None else f"{main.call}  {main.left:.0f}")
            main = self._bomb_alert(step, t)
        elif left > 0:
            side.append(f"算珠  {left:.0f}")
        return main, side


def _load_on_dark(path: Path) -> np.ndarray:
    image = cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), cv2.IMREAD_UNCHANGED)
    solid = image[..., 3:].astype(np.float32) / 255
    return (image[..., :3] * solid + 20 * (1 - solid)).astype(np.uint8)


def _load(path: Path) -> np.ndarray:
    data = np.frombuffer(path.read_bytes(), np.uint8)       # cv2.imread cannot open non-ASCII paths
    image = cv2.imdecode(data, cv2.IMREAD_UNCHANGED)
    return image[..., :3].copy()
