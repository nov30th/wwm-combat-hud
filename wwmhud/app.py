"""The program: capture -> read -> track -> draw and speak, plus a tray icon to control it."""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import sys
import threading
import time
from collections import deque
from datetime import datetime
from pathlib import Path

os.environ.setdefault("QT_ENABLE_HIGHDPI_SCALING", "0")      # work in real screen pixels
os.environ.setdefault("OMP_NUM_THREADS", "2")

import cv2  # noqa: E402
import numpy as np  # noqa: E402
from PySide6.QtCore import Qt, QTimer  # noqa: E402
from PySide6.QtGui import QAction, QActionGroup, QColor, QIcon, QPainter, QPixmap  # noqa: E402
from PySide6.QtWidgets import QApplication, QMenu, QSystemTrayIcon  # noqa: E402

from . import ABOUT, VIDEO, __author__, __version__  # noqa: E402
from .capture import BUILD, FULL, OLDEST, PACED, RATES, WINDOWS_11, Capture, Shot  # noqa: E402
from .keys import read_key  # noqa: E402
from .ranking import Names, is_damage  # noqa: E402
from .reader import HudReader  # noqa: E402
from .timers import Banner  # noqa: E402
from .tracker import Scene, Tracker  # noqa: E402
from .ui.overlay import PANELS, UNDER, Panel  # noqa: E402
from .ui.paint import ground_of  # noqa: E402
from .update import PAGE, newest, numbers  # noqa: E402
from .voice import COUNT, FIXED, Voice, file_name, synthesise  # noqa: E402

FROZEN = getattr(sys, "frozen", False)
ASSETS = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parent.parent)) / "assets"
HOME = Path(sys.executable).resolve().parent if FROZEN else Path(__file__).resolve().parent.parent
DATA = HOME / "data"


class Log:
    def __init__(self, folder: Path):
        folder.mkdir(parents=True, exist_ok=True)
        self.path = folder / f"{datetime.now():%Y%m%d-%H%M%S}.log"
        self._lock = threading.Lock()
        for old in sorted(folder.glob("*.log"))[:-15]:
            old.unlink(missing_ok=True)

    def __call__(self, line: str) -> None:
        stamped = f"{datetime.now():%H:%M:%S.%f}"[:-4] + "  " + line
        try:
            with self._lock, self.path.open("a", encoding="utf-8") as f:
                f.write(stamped + "\n")
        except OSError:
            pass                                     # a full disk must not stop the overlay
        if sys.stdout is not None:
            print(stamped, flush=True)


class Settings:
    DEFAULTS = {"scale": 1.0, "voice": True, "whole_screen": False, "hide_in_recordings": False, "hidden": [], "party": "auto", "offsets": {}, "calls": "over", "countdown": True, "tones": True, "updates": True, "server": "cn", "speaker": "standard", "look": "dark", "rate": FULL}

    def __init__(self, path: Path):
        self.path = path
        self.values = dict(self.DEFAULTS)
        try:
            found = json.loads(path.read_text(encoding="utf-8"))
            self.values.update({"calls": "under", **{k: v for k, v in found.items() if self._makes_sense(k, v)}})
        except (OSError, ValueError, AttributeError):
            pass
        if "party" in self.values["hidden"]:         # up to 0.3.4 the list was either shown or not
            self.values["party"] = "off"
            self.values["hidden"] = [n for n in self.values["hidden"] if n != "party"]
        moved = self.values["offsets"].get("alert")
        if self.values["calls"] != "over" and moved and any(moved):              # up to 0.3.5 they stood under the game's words
            self.values["offsets"] = {**self.values["offsets"], "alert": [moved[0], moved[1] + UNDER]}      # where he has put them
        self.values["calls"] = "over"

    @classmethod
    def _makes_sense(cls, name: str, value) -> bool:  # noqa: ANN001
        """A file that somebody has edited must not keep the program from starting."""
        if name == "offsets":
            return isinstance(value, dict) and all(isinstance(v, (list, tuple)) and len(v) == 2 and all(isinstance(n, (int, float)) for n in v) for v in value.values())
        usual = cls.DEFAULTS.get(name)
        if isinstance(usual, (int, float)) and not isinstance(usual, bool):
            return isinstance(value, (int, float)) and not isinstance(value, bool) and value > 0
        allowed = {"party": [v for _, v in WHOSE], "server": [v for _, v in SERVERS], "speaker": [v for _, v in SPEAKERS], "look": ["dark", "light"]}.get(name)
        return usual is None or type(value) is type(usual) and (allowed is None or value in allowed)

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(self.values, ensure_ascii=False, indent=1), encoding="utf-8")


class Engine:
    """Recognition on its own thread. Always works on the newest shot and drops the rest."""

    def __init__(self, log: Log):
        self.log = log
        self.reader = HudReader(ASSETS)
        self.tracker = Tracker(ASSETS, DATA)
        self.lock = threading.Lock()
        # for "save this moment": the last half minute twice a second, small enough to keep, and the newest picture as it was
        self.history: deque[tuple[float, dict[str, bytes], str]] = deque(maxlen=60)
        self.newest: dict[str, np.ndarray] = {}
        self.ground: np.ndarray | None = None        # what lies behind the boss prompt, see Scene.ground
        self._remembered = 0.0
        self.busy_ms = 0.0
        self._next: Shot | None = None
        self._wake = threading.Event()
        self._texts: deque[Banner] = deque()
        self._meter: tuple | None = None             # the ranking panel and the names of the party, not read yet
        self._plates: dict[str, np.ndarray] = {}     # the keys as the game writes them, not read yet
        self._plates_at = 0.0
        self._text_wake = threading.Event()
        self._spoken: list[tuple[float, str]] = []
        self._told: dict[str, object] = {}
        self.look = ""                               # what has to be found in the scene, see Tracker.looking
        self.paces = self.tracker.paces()            # how often each part of the screen is read, see there
        threading.Thread(target=self._read_loop, name="reader", daemon=True).start()
        threading.Thread(target=self._text_loop, name="text", daemon=True).start()

    def submit(self, shot: Shot) -> None:
        old, self._next = self._next, shot
        if old is not None:
            shot.regions = {**{k: v for k, v in old.regions.items() if k not in shot.regions}, **shot.regions}
        self._wake.set()

    def _read_loop(self) -> None:
        cv2.setNumThreads(2)
        while True:
            self._wake.wait()
            self._wake.clear()
            shot, self._next = self._next, None
            if shot is None:
                continue
            started = time.perf_counter()
            try:
                reading = self.reader.read(shot.regions, shot.t, self.look)
                with self.lock:
                    fresh = self.tracker.update(reading)
                    self._spoken += self.tracker.take_sounds()
                    self.look = self.tracker.looking(shot.t)
                    self.paces = self.tracker.paces(self.look)
                self._log_scene(shot.t)
            except Exception as error:  # noqa: BLE001 - one odd frame must not end the session
                self.log(f"read error: {type(error).__name__}: {error}")
                continue
            self.newest.update(shot.regions)
            for name in [n for n in self.newest if not self.paces.get(n)]:
                del self.newest[name]                # not read any more: an old picture would only mislead
            if "prompt" in shot.regions:
                self.ground = ground_of(shot.regions["prompt"])
            if shot.t - self._remembered >= 0.5:
                self._remembered = shot.t
                self._remember(shot.t)
            if reading.meter is not None and self.tracker.members:
                self._meter = reading.meter, [m.name for m in self.tracker.members if m.name is not None]
                self._text_wake.set()
            skills = reading.skills                  # not from a loading screen, whose light band also passes for the skill bar
            if skills is not None and skills.sure and skills.labels and "strip" in self.tracker.open and shot.t - self._plates_at >= (0.4 if self.tracker.keys.open else 2.0):
                self._plates, self._plates_at = skills.labels, shot.t
                self._text_wake.set()
            if fresh is not None:
                self._texts.append(fresh)
                self._text_wake.set()
            self.busy_ms += 0.05 * ((time.perf_counter() - started) * 1000 - self.busy_ms)

    def speak(self, server: str) -> None:
        """Which client the game is: "cn", or "global" with its English prompts. The calls stay Chinese."""
        with self.lock:
            self.tracker.speak(server == "global")
            self.reader.prompt.wide = server == "global"

    def set_rate(self, rate: int) -> None:
        """So many pictures come in a second. What is believed after a third of a second must not take six of them then."""
        self.reader.slots.step = self.tracker.step = min(4, max(1, round(FULL / rate)))

    def watch(self, areas: set[str]) -> None:
        """Only these areas are open; nothing is read for the others."""
        with self.lock:
            self.tracker.watch(areas)
            self.look = self.look if "alert" in areas else ""
            self.paces = self.tracker.paces(self.look)

    def _log_scene(self, t: float) -> None:
        """What was found in the scene and what is expected next, once each, to check it against a recording later."""
        with self.lock:                              # the other thread reads the words, and they move the place in the script
            ahead, since = self.tracker.course.coming(t, 1), self.tracker.course.since
        if ahead and (since, ahead[0].name) != self._told.get("next"):
            self._told["next"] = since, ahead[0].name
            self.log(f"next: {ahead[0].name} in {ahead[0].left:.1f} s")
        dice, clock, read = self.tracker.dice, self.tracker.bombs_clock, self.tracker.bombs.end
        numbers = dice.numbers(t) if dice is not None else ()
        if any(numbers) and numbers != self._told.get("dice"):
            self._told["dice"] = numbers
            self.log("dice: " + " ".join(str(n or "?") for n in numbers))
        if clock is not None and clock != self._told.get("clock"):
            self._told["clock"] = clock
            self.log(f"bombs: by the clock they go off in {clock - t:.1f} s")
        if read is not None and abs(read - self._told.get("read", -99.0)) > 3:
            self._told["read"] = read
            self.log(f"bombs: the red number says in {read - t:.1f} s" + ("" if clock is None else f", {read - clock:+.1f} s against the clock"))

    def _text_loop(self) -> None:
        from .vision.text import TextReader, tight

        reader = TextReader()
        reader.read(np.full((60, 600, 3), 90, np.uint8))     # the first call is slow; have it before the fight
        self.log("text recognition ready")
        names = Names(reader.read)
        open_: list[list] = []                       # [banner, not before, what was logged last]
        while True:
            self._text_wake.wait(0.02 if open_ else None)
            self._text_wake.clear()
            while self._texts:
                open_.append([self._texts.popleft(), 0.0, ""])
            for job in list(open_):
                if time.monotonic() < job[1]:
                    continue
                try:
                    if self._read_words(reader, tight, job):
                        open_.remove(job)
                except Exception as error:  # noqa: BLE001
                    self.log(f"text error: {type(error).__name__}: {error}")
                    open_.remove(job)
            if not open_ and self._meter is not None:            # prompts come first
                meter, self._meter = self._meter, None
                try:
                    self._read_ranking(names, *meter)
                except Exception as error:  # noqa: BLE001
                    self.log(f"ranking error: {type(error).__name__}: {error}")
            if not open_ and self._plates:
                plates, self._plates = self._plates, {}
                try:
                    self._read_keys(reader, plates)
                except Exception as error:  # noqa: BLE001
                    self.log(f"key error: {type(error).__name__}: {error}")

    def _read_ranking(self, names: Names, panel, party: list[np.ndarray]) -> None:  # noqa: ANN001
        if not is_damage(names(panel.title)):
            return                                   # what was seen on the damage page last stays
        ranked, members = [names(p) for p in panel.names], [names(p) for p in party]
        with self.lock:
            changed = self.tracker.rank(ranked, members)
        if changed and self.tracker.places != self._told.get("places"):
            self._told["places"] = self.tracker.places
            self.log("damage ranking: " + " ".join(f"{i + 1}={p or '-'}" for i, p in enumerate(self.tracker.places)))

    def _read_keys(self, reader, plates: dict[str, np.ndarray]) -> None:  # noqa: ANN001
        keys, new = self.tracker.keys, False
        with self.lock:
            wanted = keys.wanted(list(plates))
        for slot in wanted:
            if self._texts:
                break                                # a prompt cannot wait
            name = read_key(reader.read, plates[slot])
            with self.lock:
                new = keys.heard(slot, name) or new
        if new:
            self.log("keys: " + " ".join(f"{slot}={name}" for slot, name in sorted(keys.names.items())))

    def _read_words(self, reader, tight, job: list) -> bool:  # noqa: ANN001
        """Reads a banner at once and again until it is clear which prompt it is. True when there is no more to do."""
        banner = job[0]
        line, score = reader.read(tight(banner.line_image))
        clear = score >= 0.80 and len(line) >= 4
        book = self.tracker.book
        with self.lock:                              # the player may be changing the server at this moment
            wanted = not clear or book.needs_title(line, score)
        title = reader.read(tight(banner.title_image, 150))[0] if wanted else ""
        now = time.monotonic()
        age = now - banner.started
        with self.lock:
            over = banner is not self.tracker.banners.current
            guess = book.explain(title, "", 0.0)
            known = clear or guess.sure or book.english and bool(guess.known) and age >= 0.5
            done = self.tracker.set_text(banner, title, line if clear else "", score, now, final=age >= 0.5) if known else False
            self._spoken += self.tracker.take_sounds()
        said = f"{title} | {line} ({score:.2f}, {banner.colour})"
        if known and said != job[2] and (done or not job[2]):
            self.log(f"boss prompt: {said}, read {age:.2f} s after it appeared")
            job[2] = said
        # fading in: look again at once. Later something covers it or nobody knows it: now and then is enough
        job[1] = now + (0.03 if age < 0.4 else 0.15)
        return done or over or age > (2.0 if known else 6.0)

    def scene(self, t: float) -> tuple[Scene, list[str]]:
        with self.lock:
            scene = self.tracker.scene(t)
            sounds, self._spoken = [s for _, s in self._spoken], []
        scene.ground = self.ground
        return scene, sounds

    def _remember(self, t: float) -> None:
        with self.lock:
            scene = self.tracker.scene(t)
        pictures = {}
        for name, picture in self.newest.items():
            ok, data = cv2.imencode(".jpg", picture, [cv2.IMWRITE_JPEG_QUALITY, 88])
            if ok:
                pictures[name] = data.tobytes()
        lines = [f"{c.group} {c.key} {c.state} {c.left:.1f} good={c.good} effect={c.effect} second={c.second} keep={c.keep}" for c in scene.cells]
        lines += [f"buff {c.key} {c.name} {c.left} x{c.stacks}" for c in scene.chips]
        lines += [f"alert {scene.alert}", f"side {scene.side}", f"stamina {scene.stamina} exhausted {scene.exhausted_for} dew {scene.dew} visible {scene.visible}"]
        lines += [f"party {r.number} {r.role} {r.health:.2f} marked={r.marked_for} down={r.down} me={r.me}" for r in scene.party]
        lines += [f"next {c.name} {c.left:.1f}" for c in scene.coming]
        self.history.append((t, pictures, "\n".join(lines)))

    def save_moment(self, folder: Path) -> Path:
        """The last half minute of the HUD regions and what was understood at the time: what is needed to fix a
        mistake. By the time somebody has opened the menu, the mistake is several seconds old. Written on the side."""
        target = folder / f"{datetime.now():%Y%m%d-%H%M%S}"
        target.mkdir(parents=True, exist_ok=True)
        now, history, newest = time.monotonic(), list(self.history), {n: p for n, p in dict(self.newest).items() if self.paces.get(n)}

        def write() -> None:
            try:
                for name, picture in newest.items():
                    ok, data = cv2.imencode(".png", picture)
                    if ok:
                        (target / f"now_{name}.png").write_bytes(data.tobytes())
                text = []
                for t, pictures, understood in history:
                    ago = f"{now - t:05.1f}s_ago"
                    for name, data in pictures.items():
                        (target / f"{ago}_{name}.jpg").write_bytes(data)
                    text.append(f"===== {ago}\n{understood}\n")
                (target / "understood.txt").write_text("\n".join(text), encoding="utf-8")
            except OSError as error:
                self.log(f"saving failed: {error}")

        threading.Thread(target=write, name="save", daemon=True).start()
        return target


# what the player can close, and how it is called in the menu; the health of the party has more than one way to be open
CLOSABLE = (("strip", "脚下的技能、CD 和 buff"), ("alert", "首领提示，和几乎所有语音"), ("next", "首领下一招和倒计时"))
# whose health is shown, see Scene.rows
WHOSE = (("自动：治疗看全队，其他只看自己", "auto"), ("全队", "all"), ("只显示自己", "me"), ("不显示", "off"))
SERVERS = (("国服", "cn"), ("国际服（按英文提示来认）", "global"))
SPEAKERS = (("标准", "standard"), ("HOHO（作者本人的声音）", "hoho"))           # who speaks the calls; the files of hoho are in assets/voice_hoho


def tray_icon(colour: str) -> QIcon:
    pixmap = QPixmap(64, 64)
    pixmap.fill(Qt.GlobalColor.transparent)
    p = QPainter(pixmap)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    p.setBrush(QColor(colour))
    p.setPen(Qt.PenStyle.NoPen)
    p.translate(32, 32)
    p.rotate(45)
    p.drawRect(-19, -19, 38, 38)
    p.end()
    return QIcon(pixmap)


HIDING = 19041              # Windows 10 2004: before that a window left out of recordings is a black box in them


def older_windows(build: int) -> tuple[str, str]:
    """A line for the menu and some words for the message at the start, where Windows cannot do all that is asked of it."""
    if build < OLDEST:
        return "这台 Windows 太旧，截不到画面", "要 Windows 10 1903 或更新的版本，先更新系统再用。"
    if build < WINDOWS_11:
        return "兼容方式：Windows 10", "Windows 10 改用兼容方式读取画面，功能一样，只是游戏四周会多一圈黄边。"
    if build < PACED:
        return "兼容方式：Win11 没到 24H2", "这台 Win11 没到 24H2，改用兼容方式读取画面，功能一样。"
    return "", ""


class Program:
    def __init__(self, app: QApplication, options: argparse.Namespace):
        self.app = app
        self.muted = options.mute
        self.log = Log(DATA / "logs")
        build = options.build or BUILD
        self.log(f"wwm-hud {__version__} by {__author__} starting, Windows build {build}")
        self.settings = Settings(DATA / "settings.json")
        if options.screen:
            self.settings.values["whole_screen"] = True
        self.engine = Engine(self.log)
        self.engine.speak(str(self.settings.values["server"]))
        self.rate = min(FULL, max(RATES[-1], int(self.settings.values["rate"])))
        self.engine.set_rate(self.rate)
        self.voice = Voice(self._spoken_by(str(self.settings.values["speaker"])), bool(self.settings.values["voice"]) and not options.mute, self.log, DATA / "音效")
        self.voice.tones = bool(self.settings.values["tones"])
        self._prepare_voice()
        self.capture = Capture(self.engine.submit, bool(self.settings.values["whole_screen"]), self.log, lambda: self.engine.paces, build, self.rate)
        self._watch()
        offsets = self.settings.values["offsets"]
        self.panels = {name: Panel(name, tuple(offsets.get(name, (0, 0)))) for name in PANELS}
        self.can_hide = build >= HIDING
        for panel in self.panels.values():
            panel.set_private(self.can_hide and bool(self.settings.values["hide_in_recordings"]))
        self.icons = {"waiting": tray_icon("#8a8a8a"), "on": tray_icon("#56b4e9"), "off": tray_icon("#d55e00")}
        self.visible = True
        self.moving = False
        self.always = options.always
        self._looked, self._in_view = 0.0, True
        self.newer: str | None = None                # a version that is newer than this one
        self._closing = threading.Event()
        self.state = ("启动中…", "waiting")           # what the program is doing, and its colour
        self.older, notice = older_windows(build)
        self.items: dict[str, QAction] = {}          # the entries of the menu that are on or off
        self.choices: dict[str, dict[object, QAction]] = {}              # and those of which one is chosen
        self.window = None                           # with the settings; made when it is opened for the first time
        self._tray(self.older)
        usage = "进游戏后自动显示。单击托盘里的菱形图标打开设置，右键可以退出。"
        if build < OLDEST:
            self._tell(self.older, notice, 15000)
        elif notice:                                 # Windows shows four lines, so here the author stands in the title
            self._tell(ABOUT, f"{notice}\n{usage}", 5000)
        else:
            self._tell(f"燕云悬浮窗 {__version__} 已启动", f"{usage}\n作者 {__author__}", 5000)
        self.capture.start()
        threading.Thread(target=self._look_for_newer, name="update", daemon=True).start()
        self._frames, self._checked, self._status = 0, time.monotonic(), ""
        self.timer = QTimer()
        self.timer.setTimerType(Qt.TimerType.PreciseTimer)
        self.timer.timeout.connect(self.tick)
        self.timer.start(33)
        app.aboutToQuit.connect(self.close)

    def _prepare_voice(self) -> None:
        phrases = FIXED + self.engine.tracker.book.phrases()
        missing = [p for p in phrases if not (ASSETS / "voice" / file_name(p)).exists()]
        if missing:
            threading.Thread(target=synthesise, args=(missing, DATA / "voice"), daemon=True).start()
        threading.Thread(target=self.voice.prepare, args=(self.engine.tracker.book.levels(), DATA / "voice" / "mixed"), name="tones", daemon=True).start()

    def _look_for_newer(self, waits: tuple[float, ...] = (8, 60, 600, 3600)) -> None:
        """Once after the start, when the first message has gone. Asked again only if nobody answered: the network may come later."""
        for wait in waits:
            if self._closing.wait(wait) or not self.settings.values["updates"]:
                return
            try:
                found = newest()
            except OSError as error:
                self.log(f"update: no answer: {error}")
                continue
            self.log(f"update: the newest version is {found}, this is {__version__}")
            if found and numbers(found) > numbers(__version__):
                self.newer = found                   # the window thread tells it
            return

    def _tell(self, title: str, text: str, ms: int, action=None) -> None:  # noqa: ANN001
        """A message beside the clock. `action` is what a click on it does."""
        self._clicked = action
        self.tray.showMessage(title, text, self.icons["on"], ms)

    def _tray(self, older: str = "") -> None:
        self.tray = QSystemTrayIcon(self.icons["waiting"])
        self.tray.messageClicked.connect(lambda: self._clicked and self._clicked())
        self.tray.activated.connect(lambda reason: reason == QSystemTrayIcon.ActivationReason.Trigger and self.open_settings())
        menu = QMenu()
        menu.addAction(ABOUT).setEnabled(False)
        self.status_line = menu.addAction("启动中…")
        self.status_line.setEnabled(False)
        if older:                                    # the message at the start is easily missed, and a game keeps it away
            menu.addAction(older).setEnabled(False)
        self.newer_item = menu.addAction("")
        self.newer_item.triggered.connect(self._open_page)
        self.newer_item.setVisible(False)
        settings = menu.addAction("打开设置界面")
        settings.triggered.connect(self.open_settings)
        menu.setDefaultAction(settings)
        menu.addSeparator()

        def toggle(name: str, label: str, on: bool, action) -> QAction:  # noqa: ANN001
            item = self.items[name] = menu.addAction(label)
            item.setCheckable(True)
            item.setChecked(on)
            item.toggled.connect(lambda on: (action(on), self._show_changes()))
            return item

        def choice(name: str, title: str, options, now, action) -> None:  # noqa: ANN001
            """One of several."""
            entries = menu.addMenu(title)
            group = QActionGroup(entries)
            self.choices[name] = {}
            for label, value in options:
                item = self.choices[name][value] = entries.addAction(label)
                item.setCheckable(True)
                item.setChecked(value == now)
                item.triggered.connect(lambda _=False, v=value: (action(v), self._show_changes()))
                group.addAction(item)

        toggle("shown", "显示悬浮窗", True, self._set_visible)
        toggle("voice", "语音", bool(self.settings.values["voice"]), self._set_voice)
        toggle("tones", "口令前的警告音", bool(self.settings.values["tones"]), self._set_tones)
        toggle("countdown", "3、2、1 倒数", bool(self.settings.values["countdown"]), self._set_countdown)
        menu.addSeparator()
        menu.addAction("显示哪些区（关掉的不再识别，省 CPU）").setEnabled(False)
        for name, what in CLOSABLE:
            toggle(name, f"{PANELS[name][2]}（{what}）", name not in self.settings.values["hidden"], lambda on, n=name: self._set_panel(n, on))
        choice("party", "小队血量条", WHOSE, self.settings.values["party"], self._set_party)
        choice("server", "服务器", SERVERS, self.settings.values["server"], self._set_server)
        choice("speaker", "音声", SPEAKERS, self.settings.values["speaker"], self._set_speaker)
        choice("rate", "识别频率（调低省 CPU，提示会晚一点）", [(f"每秒 {rate} 次" + ("（默认）" if rate == FULL else ""), rate) for rate in RATES], self.rate, self._set_rate)
        menu.addSeparator()
        self.move_item = toggle("moving", "移动位置（拖完再点一次）", False, self._set_moving)
        choice("scale", "大小", [(f"{percent}%", percent / 100) for percent in (70, 85, 100, 125, 150)], round(self.settings.values["scale"], 2), self._set_scale)
        menu.addSeparator()
        toggle("screen", "识别整个屏幕（放录像测试用）", bool(self.settings.values["whole_screen"]), self._set_screen)
        hide = toggle("private", "录屏和截图时隐藏悬浮窗", self.can_hide and bool(self.settings.values["hide_in_recordings"]), self._set_private)
        if not self.can_hide:
            hide.setText(hide.text() + "（要 Windows 10 2004 以上）")
            hide.setEnabled(False)
        menu.addAction("保存刚才的画面（反馈问题用）").triggered.connect(self._save_moment)
        menu.addAction("打开数据文件夹").triggered.connect(lambda: os.startfile(DATA))
        toggle("updates", "启动时查有没有新版", bool(self.settings.values["updates"]), self._set_updates)
        menu.addAction("看介绍视频（B 站）").triggered.connect(lambda: os.startfile(VIDEO))
        menu.addSeparator()
        menu.addAction("退出").triggered.connect(self.app.quit)
        self.menu = menu
        self.tray.setContextMenu(menu)
        self.tray.setToolTip(ABOUT)
        self.tray.show()

    # ---- the settings window ---------------------------------------------------------------------

    def open_settings(self) -> None:
        began = time.perf_counter()
        try:
            if self.window is None:
                from .board import Board
                from .ui.settings import SettingsWindow

                self.window = SettingsWindow(Board(self, DATA), ASSETS)
            self.window.open()
            self.log(f"settings window: open after {1000 * (time.perf_counter() - began):.0f} ms")
        except Exception as error:  # noqa: BLE001 - the calls in a fight do not depend on it
            self.log(f"settings window: {type(error).__name__}: {error}")
            self.window = None
            self._tell("设置界面打不开", "右键点这个图标，菜单里也能改。", 8000)

    def _show_changes(self) -> None:
        if self.window is not None:
            self.window.refresh()

    def listen(self, phrase: str) -> None:
        """One of the tones, because the player wants to know what it is like."""
        if not self.muted:
            self.voice.listen(phrase)

    def keep_places(self) -> None:
        self.settings.values["offsets"] = {n: [round(v) for v in p.offset] for n, p in self.panels.items()}
        self.settings.save()

    # ---- menu actions ----------------------------------------------------------------------------

    def _set_visible(self, on: bool) -> None:
        self.visible = on

    def _set_voice(self, on: bool) -> None:
        self.settings.values["voice"] = on
        self.voice.enabled = on and not self.muted
        self.settings.save()

    def _set_tones(self, on: bool) -> None:
        self.voice.tones = self.settings.values["tones"] = on
        self.settings.save()

    def _set_countdown(self, on: bool) -> None:
        self.settings.values["countdown"] = on
        self.settings.save()

    def _set_panel(self, name: str, on: bool) -> None:
        hidden = set(self.settings.values["hidden"])
        hidden.discard(name) if on else hidden.add(name)
        self.settings.values["hidden"] = sorted(hidden)
        self.settings.save()
        self._watch()

    def _set_party(self, whose: str) -> None:
        self.settings.values["party"] = whose
        self.settings.save()
        self._watch()

    @staticmethod
    def _spoken_by(speaker: str) -> list[Path]:
        """Where its calls are; what it does not have is spoken by the usual voice."""
        return [*([ASSETS / f"voice_{speaker}"] if speaker != "standard" else []), ASSETS / "voice", DATA / "voice"]

    def _set_speaker(self, speaker: str) -> None:
        self.settings.values["speaker"] = speaker
        self.settings.save()
        self.voice.folders = self._spoken_by(speaker)
        self._prepare_voice()
        self.listen("准备抬血")                      # so that one hears at once who it is
        self.log(f"speaker: {speaker}")

    def _set_server(self, server: str) -> None:
        self.settings.values["server"] = server
        self.settings.save()
        self.engine.speak(server)
        self._prepare_voice()                        # a few calls are for its bosses only
        self.log(f"server: {server}")

    def _set_rate(self, rate: int) -> None:
        self.rate = self.settings.values["rate"] = rate
        self.settings.save()
        self.engine.set_rate(rate)
        self.capture.set_rate(rate)
        self.log(f"rate: {rate} a second")

    def _open(self) -> set[str]:
        """The areas the player wants to see."""
        closed = {*self.settings.values["hidden"], *(["party"] if self.settings.values["party"] == "off" else [])}
        return set(PANELS) - closed

    def _watch(self) -> None:
        self.engine.watch(self._open())
        self.log("open: " + (" ".join(n for n in PANELS if n in self._open()) or "nothing") + ", read: " + " ".join(f"{n}/{every}" for n, every in self.engine.paces.items() if every))

    def _set_scale(self, value: float) -> None:
        self.settings.values["scale"] = value
        self.settings.save()

    def _set_moving(self, on: bool) -> None:
        self.moving = on
        for panel in self.panels.values():
            panel.set_moving(on)
        if not on:
            self.keep_places()

    def _set_screen(self, on: bool) -> None:
        self.settings.values["whole_screen"] = on
        self.settings.save()
        self.capture.restart(on)

    def _set_private(self, on: bool) -> None:
        self.settings.values["hide_in_recordings"] = on
        self.settings.save()
        for panel in self.panels.values():
            panel.set_private(on)

    def _save_moment(self) -> None:
        target = self.engine.save_moment(DATA / "captures")
        self.log(f"saved {target}")
        self._tell("已保存", f"画面和识别结果在 {target}", 4000)

    def _set_updates(self, on: bool) -> None:
        self.settings.values["updates"] = on
        self.settings.save()

    def _open_page(self) -> None:
        os.startfile(PAGE)                           # in the browser

    def _tell_newer(self) -> None:
        self.newer_item.setText(f"有新版 {self.newer}，点这里打开下载页")
        self.newer_item.setVisible(True)
        self._show_changes()
        self._tell(f"有新版 {self.newer}", f"点这里打开下载页。现在用的是 {__version__}，以后也可以从托盘菜单最上面打开。", 10000, self._open_page)

    # ---- every 33 ms -----------------------------------------------------------------------------

    def tick(self) -> None:
        now = time.monotonic()
        scene, sounds = self.engine.scene(now)
        area = self.capture.area
        if now - self._looked > 0.25:
            self._looked, self._in_view = now, self.always or self.capture.in_view
        self._speak(sounds)
        shown = self._open()
        scene.party = scene.rows(self.settings.values["party"])
        for name, panel in self.panels.items():
            show = self.moving or (self.visible and self._in_view and scene.visible and area is not None and name in shown)
            if area is not None and not panel.held:      # also while they are being moved: a new size shows at once
                # a picture of the game's window never shows what lies over it, one of the whole screen does
                panel.place(area, float(self.settings.values["scale"]), self.capture.mode != "monitor" or panel.unseen)
            elif self.moving and area is None:
                g = self.app.primaryScreen().geometry()
                panel.place((g.x(), g.y(), g.width(), g.height()), float(self.settings.values["scale"]))
            if show:
                panel.show_scene(scene)
            if show != panel.isVisible():
                panel.setVisible(show)
        if now - self._checked > 2:
            self._report(now, scene)
            if self.newer and not self.newer_item.isVisible():
                self._tell_newer()

    def _speak(self, sounds: list[str]) -> None:
        if not self.settings.values["countdown"]:    # the last second still beeps
            sounds = ["#beep" if s == COUNT[0] else s for s in sounds if s not in (*COUNT[1:], "#tick")]
        for phrase in sounds:
            if self._in_view:
                self.voice.say(phrase)
            self.log(f"sound {phrase}" + ("" if self._in_view else "  (not played: another window is in front)"))

    def _report(self, now: float, scene: Scene) -> None:
        rate = (self.capture.frames - self._frames) / (now - self._checked)
        self._frames, self._checked = self.capture.frames, now
        if self.capture.mode == "idle":
            status, icon = "四个区都关了，没有在识别", "waiting"
        elif self.capture.mode == "waiting":
            status, icon = "没找到游戏窗口", "waiting"
        elif rate < min(1, self.rate / 4):
            status, icon = "找到游戏，但没有画面", "off"
        elif not scene.visible:
            status, icon = "有画面，等待战斗界面出现", "waiting"
        else:
            status, icon = f"识别中：每秒 {rate:.0f} 次，每次 {self.engine.busy_ms:.0f} 毫秒", "on"
        self.status_line.setText(status)
        self.state = (status, icon)
        kind = status.split("：")[0]
        if kind != self._status:
            self._status = kind
            self.tray.setIcon(self.icons[icon])
            self.tray.setToolTip(f"{ABOUT}\n{kind}")
            self.log(f"status: {status} (area {self.capture.area}, mode {self.capture.mode})")

    def close(self) -> None:
        self._closing.set()
        if self.window is not None:
            self.window.close()
        self.timer.stop()
        self.capture.stop()
        with self.engine.lock:
            self.engine.tracker.save_memory()
        self.settings.save()
        self.tray.hide()
        self.log("closed")


def _already_running(name: str = "wwm-hud-one-copy") -> bool:
    """One copy at a time. The mutex disappears with the process."""
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.CreateMutexW(None, False, name)
    return ctypes.get_last_error() == 183


def main() -> int:
    parser = argparse.ArgumentParser(prog="wwm-hud")
    parser.add_argument("--screen", action="store_true", help="read the whole screen instead of the game window")
    parser.add_argument("--mute", action="store_true")
    parser.add_argument("--always", action="store_true", help="stay visible even when another window is in front (for testing)")
    parser.add_argument("--seconds", type=float, default=0, help="close by itself after this long (for testing)")
    parser.add_argument("--build", type=int, default=0, help="behave as on this build of Windows, 19045 for Windows 10 (for testing)")
    parser.add_argument("--beside", action="store_true", help="start although another copy is running (for testing)")
    parser.add_argument("--settings", action="store_true", help="open the settings at once (for testing)")
    options = parser.parse_args()
    if _already_running() and not options.beside:
        ctypes.WinDLL("user32").MessageBoxW(None, "悬浮窗已经在运行了，看右下角托盘里的菱形图标。", "燕云悬浮窗", 0x40)
        return 0
    app = QApplication(sys.argv[:1])
    app.setQuitOnLastWindowClosed(False)
    program = Program(app, options)
    # without a console window an uncaught error would leave no trace
    sys.excepthook = lambda kind, error, _trace: program.log(f"error: {kind.__name__}: {error}")
    threading.excepthook = lambda args: program.log(f"error in {args.thread.name if args.thread else '?'}: {args.exc_type.__name__}: {args.exc_value}")
    if options.settings:
        QTimer.singleShot(1500, program.open_settings)
    if options.seconds:
        QTimer.singleShot(int(options.seconds * 1000), app.quit)
    code = app.exec()
    del program
    return code
