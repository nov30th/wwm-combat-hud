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

from . import __version__  # noqa: E402
from .capture import Capture, Shot  # noqa: E402
from .reader import HudReader  # noqa: E402
from .timers import Banner  # noqa: E402
from .tracker import Scene, Tracker  # noqa: E402
from .ui.overlay import PANELS, Panel  # noqa: E402
from .voice import FIXED, Voice, file_name, synthesise  # noqa: E402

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
        with self._lock, self.path.open("a", encoding="utf-8") as f:
            f.write(stamped + "\n")
        if sys.stdout is not None:
            print(stamped, flush=True)


class Settings:
    DEFAULTS = {"scale": 1.0, "voice": True, "whole_screen": False, "hide_in_recordings": False, "hidden": [], "offsets": {}}

    def __init__(self, path: Path):
        self.path = path
        self.values = dict(self.DEFAULTS)
        try:
            self.values.update(json.loads(path.read_text(encoding="utf-8")))
        except (OSError, ValueError):
            pass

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
        self.last_shots: deque[Shot] = deque(maxlen=40)      # two seconds, for "save this moment"
        self.busy_ms = 0.0
        self._next: Shot | None = None
        self._wake = threading.Event()
        self._texts: deque[Banner] = deque()
        self._text_wake = threading.Event()
        self._spoken: list[tuple[float, str]] = []
        self._told: dict[str, object] = {}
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
                reading = self.reader.read(shot.regions, shot.t)
                with self.lock:
                    fresh = self.tracker.update(reading)
                    self._spoken += self.tracker.take_sounds()
                    self.last_shots.append(shot)
            except Exception as error:  # noqa: BLE001 - one odd frame must not end the session
                self.log(f"read error: {type(error).__name__}: {error}")
                continue
            if fresh is not None:
                self._texts.append(fresh)
                self._text_wake.set()
            self.busy_ms += 0.05 * ((time.perf_counter() - started) * 1000 - self.busy_ms)

    def _text_loop(self) -> None:
        from .vision.text import TextReader, tight

        reader = TextReader()
        reader.read(np.full((60, 600, 3), 90, np.uint8))     # the first call is slow; have it before the fight
        self.log("text recognition ready")
        while True:
            self._text_wake.wait()
            self._text_wake.clear()
            while self._texts:
                banner = self._texts.popleft()
                try:
                    # read at once and again while the banner fades in, instead of waiting for it
                    for _ in range(12):
                        line, score = reader.read(tight(banner.line_image))
                        if score >= 0.90 and len(line) >= 4:
                            break
                        time.sleep(0.03)
                    with self.lock:
                        waiting = banner is self.tracker.banners.current and time.monotonic() - banner.started < 6
                    if (score < 0.80 or len(line) < 4) and waiting:
                        self._texts.append(banner)           # something covers the words: keep trying
                        time.sleep(0.15)
                        continue
                    title = ""
                    if self.tracker.book.explain("", line, score).text not in self.tracker.book.known:
                        title, _ = reader.read(tight(banner.title_image, 150))
                except Exception as error:  # noqa: BLE001
                    self.log(f"text error: {error}")
                    continue
                with self.lock:
                    self.tracker.set_text(banner, title, line, score, time.monotonic())
                    self._spoken += self.tracker.take_sounds()
                self.log(f"boss prompt: {title} | {line} ({score:.2f}, {banner.colour}), read {time.monotonic() - banner.started:.2f} s after it appeared")

    def scene(self, t: float) -> tuple[Scene, list[str]]:
        with self.lock:
            scene = self.tracker.scene(t)
            sounds, self._spoken = [s for _, s in self._spoken], []
        return scene, sounds

    def save_moment(self, folder: Path) -> Path:
        """The last two seconds of the HUD regions and what was understood: what is needed to fix a mistake."""
        target = folder / f"{datetime.now():%Y%m%d-%H%M%S}"
        target.mkdir(parents=True, exist_ok=True)
        with self.lock:
            shots = list(self.last_shots)
            scene = self.tracker.scene(time.monotonic())
        seen: dict[str, int] = {}
        for shot in reversed(shots):
            for name, picture in shot.regions.items():
                seen[name] = seen.get(name, 0) + 1
                if seen[name] <= 6:
                    ok, data = cv2.imencode(".png", picture)
                    if ok:
                        (target / f"{name}_{seen[name]}.png").write_bytes(data.tobytes())
        lines = [f"{c.group} {c.key} {c.state} {c.left:.1f} good={c.good} effect={c.effect}" for c in scene.cells]
        lines += [f"buff {c.key} {c.name} {c.left} x{c.stacks}" for c in scene.chips]
        lines += [f"alert {scene.alert}", f"side {scene.side}", f"stamina {scene.stamina} exhausted {scene.exhausted_for} dew {scene.dew}"]
        lines += [f"party {r.number} {r.health:.2f} marked={r.marked_for} down={r.down} me={r.me}" for r in scene.party]
        (target / "understood.txt").write_text("\n".join(lines), encoding="utf-8")
        return target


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


class Program:
    def __init__(self, app: QApplication, options: argparse.Namespace):
        self.app = app
        self.log = Log(DATA / "logs")
        self.log(f"wwm-hud {__version__} starting")
        self.settings = Settings(DATA / "settings.json")
        if options.screen:
            self.settings.values["whole_screen"] = True
        self.engine = Engine(self.log)
        self.voice = Voice([ASSETS / "voice", DATA / "voice"], bool(self.settings.values["voice"]) and not options.mute)
        self._prepare_voice()
        self.capture = Capture(self.engine.submit, bool(self.settings.values["whole_screen"]), self.log)
        offsets = self.settings.values["offsets"]
        self.panels = {name: Panel(name, tuple(offsets.get(name, (0, 0)))) for name in PANELS}
        for panel in self.panels.values():
            panel.set_private(bool(self.settings.values["hide_in_recordings"]))
        self.icons = {"waiting": tray_icon("#8a8a8a"), "on": tray_icon("#56b4e9"), "off": tray_icon("#d55e00")}
        self.visible = True
        self.moving = False
        self.always = options.always
        self._looked, self._in_view = 0.0, True
        self._tray()
        self.capture.start()
        self._frames, self._checked, self._status = 0, time.monotonic(), ""
        self.timer = QTimer()
        self.timer.setTimerType(Qt.TimerType.PreciseTimer)
        self.timer.timeout.connect(self.tick)
        self.timer.start(33)
        app.aboutToQuit.connect(self.close)

    def _prepare_voice(self) -> None:
        book = self.engine.tracker.book.known
        phrases = FIXED + [e.get("say", e["call"]) for e in book.values()]
        missing = [p for p in phrases if not (ASSETS / "voice" / file_name(p)).exists()]
        if missing:
            threading.Thread(target=synthesise, args=(missing, DATA / "voice"), daemon=True).start()

    def _tray(self) -> None:
        self.tray = QSystemTrayIcon(self.icons["waiting"])
        menu = QMenu()
        self.status_line = menu.addAction("启动中…")
        self.status_line.setEnabled(False)
        menu.addSeparator()

        def toggle(label: str, on: bool, action) -> QAction:  # noqa: ANN001
            item = menu.addAction(label)
            item.setCheckable(True)
            item.setChecked(on)
            item.toggled.connect(action)
            return item

        toggle("显示悬浮窗", True, self._set_visible)
        toggle("语音", self.voice.enabled, self._set_voice)
        for name, (_, _, title) in PANELS.items():
            toggle(f"显示：{title}", name not in self.settings.values["hidden"], lambda on, n=name: self._set_panel(n, on))
        self.move_item = toggle("移动位置（拖完再点一次）", False, self._set_moving)
        sizes = menu.addMenu("大小")
        group = QActionGroup(sizes)
        for percent in (70, 85, 100, 125, 150):
            item = sizes.addAction(f"{percent}%")
            item.setCheckable(True)
            item.setChecked(abs(self.settings.values["scale"] * 100 - percent) < 1)
            item.triggered.connect(lambda _=False, v=percent / 100: self._set_scale(v))
            group.addAction(item)
        menu.addSeparator()
        toggle("识别整个屏幕（放录像测试用）", bool(self.settings.values["whole_screen"]), self._set_screen)
        toggle("录屏和截图时隐藏悬浮窗", bool(self.settings.values["hide_in_recordings"]), self._set_private)
        menu.addAction("保存刚才的画面（反馈问题用）").triggered.connect(self._save_moment)
        menu.addAction("打开数据文件夹").triggered.connect(lambda: os.startfile(DATA))
        menu.addSeparator()
        menu.addAction("退出").triggered.connect(self.app.quit)
        self.menu = menu
        self.tray.setContextMenu(menu)
        self.tray.setToolTip("燕云悬浮窗")
        self.tray.show()
        self.tray.showMessage("燕云悬浮窗已启动", "进游戏后自动显示。右键托盘里的菱形图标可以设置和退出。", self.icons["on"], 5000)

    # ---- menu actions ----------------------------------------------------------------------------

    def _set_visible(self, on: bool) -> None:
        self.visible = on

    def _set_voice(self, on: bool) -> None:
        self.voice.enabled = self.settings.values["voice"] = on
        self.settings.save()

    def _set_panel(self, name: str, on: bool) -> None:
        hidden = set(self.settings.values["hidden"])
        hidden.discard(name) if on else hidden.add(name)
        self.settings.values["hidden"] = sorted(hidden)
        self.settings.save()

    def _set_scale(self, value: float) -> None:
        self.settings.values["scale"] = value
        self.settings.save()

    def _set_moving(self, on: bool) -> None:
        self.moving = on
        for panel in self.panels.values():
            panel.set_moving(on)
        if not on:
            self.settings.values["offsets"] = {n: list(p.offset) for n, p in self.panels.items()}
            self.settings.save()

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
        self.tray.showMessage("已保存", f"画面和识别结果在 {target}", self.icons["on"], 4000)

    # ---- every 33 ms -----------------------------------------------------------------------------

    def tick(self) -> None:
        now = time.monotonic()
        scene, sounds = self.engine.scene(now)
        area = self.capture.area
        if now - self._looked > 0.25:
            self._looked, self._in_view = now, self.always or self.capture.in_view
        for phrase in sounds:
            if self._in_view:
                self.voice.say(phrase)
            self.log(f"sound {phrase}" + ("" if self._in_view else "  (not played: another window is in front)"))
        hidden = self.settings.values["hidden"]
        for name, panel in self.panels.items():
            show = self.moving or (self.visible and self._in_view and scene.visible and area is not None and name not in hidden)
            if area is not None and not self.moving:
                panel.place(area, float(self.settings.values["scale"]))
            elif self.moving and area is None:
                g = self.app.primaryScreen().geometry()
                panel.place((g.x(), g.y(), g.width(), g.height()), float(self.settings.values["scale"]))
            if show:
                panel.show_scene(scene)
            if show != panel.isVisible():
                panel.setVisible(show)
        if now - self._checked > 2:
            self._report(now, scene)

    def _report(self, now: float, scene: Scene) -> None:
        rate = (self.capture.frames - self._frames) / (now - self._checked)
        self._frames, self._checked = self.capture.frames, now
        if self.capture.mode == "waiting":
            status, icon = "没找到游戏窗口", "waiting"
        elif rate < 1:
            status, icon = "找到游戏，但没有画面", "off"
        elif not scene.visible:
            status, icon = "有画面，等待战斗界面出现", "waiting"
        else:
            status, icon = f"识别中：每秒 {rate:.0f} 次，每次 {self.engine.busy_ms:.0f} 毫秒", "on"
        self.status_line.setText(status)
        kind = status.split("：")[0]
        if kind != self._status:
            self._status = kind
            self.tray.setIcon(self.icons[icon])
            self.tray.setToolTip("燕云悬浮窗 - " + kind)
            self.log(f"status: {status} (area {self.capture.area}, mode {self.capture.mode})")

    def close(self) -> None:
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
    options = parser.parse_args()
    if _already_running():
        ctypes.WinDLL("user32").MessageBoxW(None, "悬浮窗已经在运行了，看右下角托盘里的菱形图标。", "燕云悬浮窗", 0x40)
        return 0
    app = QApplication(sys.argv[:1])
    app.setQuitOnLastWindowClosed(False)
    program = Program(app, options)
    if options.seconds:
        QTimer.singleShot(int(options.seconds * 1000), app.quit)
    code = app.exec()
    del program
    return code
