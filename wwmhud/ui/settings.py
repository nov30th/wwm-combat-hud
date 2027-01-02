"""The settings window: a hand scroll. In its middle hangs a picture of the game in which the real panels fight a made-up boss; they are
switched and dragged right there. The sheet beside it explains whatever the pointer or the keyboard is on.

Window is everything but the look: the program behind it (only known as a Board), scaling, pointer, keyboard, explanations, time.
SettingsWindow is the scroll: where everything stands and how it is drawn. All measures are logical pixels; one painter scales them.
"""

from __future__ import annotations

import ctypes
import math
import sys
import time
import wave
from ctypes import wintypes
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Protocol

import cv2
import numpy as np
from PySide6.QtCore import QEvent, QPointF, QRect, QRectF, QSize, Qt, QTimer
from PySide6.QtGui import QAccessible, QAccessibleEvent, QColor, QCursor, QGuiApplication, QIcon, QLinearGradient, QPainter, QPainterPath, QPen, QPixmap, QPolygonF, QRegion
from PySide6.QtWidgets import QWidget

from .. import __author__, __version__
from ..tracker import Scene
from ..voice import file_name
from . import ink, paint
from .demo import Demo
from .ink import BLACK, BOLD, BRUSH, CARVED, FAINT, INK, MEDIUM, PAGE, RED, SANS, SERIF, SILK, SLIP, SOFT, WHITE, diamond, font, glyph, say, tell, whole, width


class Board(Protocol):
    """All the window can ask of the program and tell it."""

    about: str

    def get(self, name: str): ...  # noqa: ANN201
    def set(self, name: str, value) -> None: ...  # noqa: ANN001
    def can(self, name: str) -> bool: ...
    def do(self, name: str) -> None: ...
    def offset(self, area: str) -> tuple[float, float]: ...
    def move(self, area: str, x: float, y: float, done: bool) -> None: ...
    def status(self) -> tuple[str, str]: ...
    def notes(self) -> tuple[str, str]: ...


# ---- words -----------------------------------------------------------------------------------------

BRUSHED = "燕云悬浮窗看听认"                              # the signs written with the brush, and the carved ones; the font tool reads both
CUT = "开关三二一卸势"
TITLE = "燕云悬浮窗 设置"

# what it is called, and all there is to say about it
TELL = {
    "": ("画里就是游戏里的样子", "点一个区，打开或关掉它；按住它，拖到别处。鼠标停在哪里，这里就细说哪里。"),
    "strip": ("技能区", "两把武器的 Q、E、奇术和 buff 都排在角色脚下，亮着就是能按，数字是还要几秒，不用再看右下角。关掉后这部分不再识别，省 CPU。"),
    "alert": ("Boss 提示区", "盖在游戏原来的提示上，用更短的话告诉你做什么、还剩几秒。红色菱形要马上反应，黄色圆形是要去做的事。几乎所有语音也靠它，关掉就基本没声音了。"),
    "health": ("小队血量", "谁血少、谁被点名、谁倒了，一眼看到。血少了变黄，快没了变红；被点名的整行加红框；没事的人变淡。"),
    "next": ("后续技能区", "认得 18 个首领的出招顺序，跟着这场的打法随时调整，提前告诉你接下来三招。绿色十字是全队会掉血，准备抬。没收录的首领不显示。"),
    "shown": ("显示悬浮窗", "总开关。关掉后画面上什么都不显示，识别和语音照常；再点一次就回来。重开程序时总是开着的。"),
    "scale": ("大小", "四个区一起放大或缩小，画里马上看到。游戏窗口多大都没关系，悬浮窗会跟着它走。"),
    "party": ("小队血量看谁", "自动：治疗看全队，其他职业只看自己。想一直看全队就选「全队」。选「不显示」和关掉小队血量是一回事。"),
    "private": ("录屏和截图时隐藏", "直播、录像和截图里看不到悬浮窗，你自己照常看得到。想把效果录给别人看，就关掉它。"),
    "voice": ("语音", "用中文喊口令，例如「卸势」「躲开」「抬血」。重要的会打断不重要的，晚了就不喊。游戏不在最前面时不出声。"),
    "speaker": ("音声", "谁来喊口令。标准是程序自带的声音，HOHO 是作者本人的声音。点一下就换，马上念一句给你听。你放进音效文件夹的，始终优先。"),
    "tones": ("口令前的警告音", "先响一声再喊，听声音就知道多严重。致命是躲不掉就团灭的，危险是要卸、要躲、要跳的，点名是点到你了，提示是其他要做的事。点一下就能听。"),
    "countdown": ("3、2、1 倒数", "已知招的最后三秒报数，跟着数就能卡准时间。关掉后，最后 1 秒还会嘀一声。"),
    "sounds": ("换成自己的音效", "打开音效文件夹，里面有说明。把音频放进去，文件名照说明写，重开程序生效。wav、mp3、ogg、m4a 都行。"),
    "server": ("服务器", "国际服的提示是英文，选了它程序就按英文来认，口令和语音还是中文。选错了会认不出首领的招，技能和血条不受影响。"),
    "rate": ("识别频率", "默认每秒 30 次，提示最快。电脑吃力就往下调：15 次和 10 次几乎感觉不到差别；5 次提示大约晚 0.2 秒；2 次最省，常常晚半秒，快招可能漏掉。倒计时的数字照样走得平滑。"),
    "screen": ("识别整个屏幕", "平时不用开。想放一段录像试效果，或者抓不到游戏窗口时再开；开着的时候别让其他窗口盖住游戏。"),
    "updates": ("启动时查新版", "启动后去 GitHub 看一眼有没有新版，有就提示，点一下打开下载页。只看版本号，不会自动下载。"),
    "reset": ("位置", "在画里按住一个区就能拖，游戏里的位置跟着变。拖回原位附近会自动吸回去。"),
    "save": ("保存刚才的画面", "把最近半分钟的画面和识别结果存进数据文件夹，反馈问题时用得上。"),
    "data": ("打开数据文件夹", "日志、设置和保存的画面都在这里。"),
    "film": ("看介绍视频", "在浏览器里打开 B 站上的介绍视频。"),
    "page": ("有新版", "点一下，在浏览器里打开下载页。程序不会自己下载，也不会自己换。"),
    "quit": ("退出程序", "悬浮窗和语音一起关掉。只想收起这个窗口，点右上角的叉就行。"),
    "close": ("收起这个窗口", "只关这个窗口，悬浮窗和语音照常。要再打开，点一下托盘里的菱形图标。"),
}
TOO_OLD = "这台 Windows 太旧，做不到，要 Windows 10 2004 以上。"
# the line that is always there
SHORT = {
    "strip": "脚下的技能、冷却和 buff", "alert": "该卸、该躲、该跳，写在首领头上", "health": "队友血条放到视线边上", "next": "首领下一招是什么、还有几秒",
    "shown": "关掉后画面上什么都不显示，语音照常。", "scale": "四个区一起放大或缩小，画里马上看到", "party": "自动：治疗看全队，其他只看自己",
    "private": "直播、录像和截图里看不到悬浮窗，你自己照常看得到。", "voice": "用中文喊口令，如「卸势」「躲开」「抬血」", "tones": "先响一声再喊，听声音就知道多严重",
    "countdown": "已知招的最后三秒报数；关掉后最后 1 秒还会嘀一声。", "sounds": "把音频放进文件夹，重开生效", "server": "国际服的提示是英文，选了就按英文认",
    "rate": "每秒看几次画面；调低省 CPU，提示会晚一点",
    "screen": "平时不用开；想放录像试效果，或者抓不到游戏窗口时再开。", "reset": "在画里按住一个区就能拖；拖回原位附近会自动吸回去。",
}
SIZES = {0.7: "70%", 0.85: "85%", 1.0: "100%", 1.25: "125%", 1.5: "150%"}
WHOSE = {"auto": "自动", "all": "全队", "me": "只看自己", "off": "不显示"}
SERVERS = {"cn": "国服", "global": "国际服"}
SPEAKERS = {"standard": "标准", "hoho": "HOHO"}
TONES = {"deadly": "致命", "danger": "危险", "mark": "点名", "notice": "提示"}
RATES = {n: f"每秒 {n} 次" for n in (30, 15, 10, 5, 2)}
CHOICES = {"scale": SIZES, "party": WHOSE, "server": SERVERS, "speaker": SPEAKERS, "rate": RATES}
NUMBERS = {"scale": lambda v: f"{round(v * 100)}%", "rate": lambda v: f"每秒 {v:g} 次"}         # the settings file may hold another one
SWITCHES = ("shown", "private", "voice", "tones", "countdown", "screen", "updates")

AREAS = {"alert": (paint.ALERT, paint.alert), "party": (paint.PARTY, paint.party), "next": (paint.NEXT, paint.coming), "strip": (paint.STRIP, paint.strip)}
NEAR = 40                                               # dropped this close to its usual place, an area goes back there
ALIGN = 16                                              # and this close to a guide line it follows the line
STEP, LEAP = 40, 200                                    # one press of an arrow key, and with Shift

OPENING = {"unroll": (0.0, 0.50), "soak": (0.36, 0.52)}         # when it begins and how long it takes: the scroll opens, the colour soaks in
PRESS, STROKE, FADE = 0.12, 0.22, 0.14                  # a seal comes down, a ring is drawn, one explanation gives way to the next
SURE = 4.0                                              # the second click on "quit" has to follow within this time
FIRST = 3.4                                             # the fight is at this moment when the window opens: every area shows something


@dataclass
class Item:
    """Something that can be clicked. `name` is the topic, and for one of several the value: "scale 0.85", "tone mark", "area strip"."""

    name: str
    box: QRectF

    @property
    def topic(self) -> str:
        first, _, rest = self.name.partition(" ")
        return {"party": "health"}.get(rest, rest) if first == "area" else "tones" if first == "tone" else first

    @property
    def value(self) -> str:
        return self.name.partition(" ")[2]

    @property
    def stop(self) -> str:
        """Items with the same stop are one station of the Tab key."""
        return self.name if self.name.startswith("area") else self.name.partition(" ")[0]


def box_of(area: str, scale: float, offset: tuple[float, float] = (0, 0)) -> QRectF:
    """Where an area is on the 3840x2160 picture. The same rules as Panel.place."""
    (x, y, w, h), _ = AREAS[area]
    if area == "alert":
        c = paint.call_box(w, scale)
        return QRectF(x + c.x() + offset[0], y + c.y() + offset[1], c.width(), c.height())
    return QRectF(x + w / 2 - w * scale / 2 + offset[0], y + h / 2 - h * scale / 2 + offset[1], w * scale, h * scale)


def animated() -> bool:
    """False when somebody has switched off the animations of Windows."""
    on = wintypes.BOOL(True)
    ctypes.WinDLL("user32").SystemParametersInfoW(0x1042, 0, ctypes.byref(on), 0)        # SPI_GETCLIENTAREAANIMATION
    return bool(on.value)


def envelope(path: Path, n: int = 46, long: float = 0.95) -> np.ndarray:
    """How loud a warning tone is at `n` moments."""
    with wave.open(str(path)) as f:
        a = np.frombuffer(f.readframes(f.getnframes()), "<i2").astype(np.float32).reshape(-1, f.getnchannels()).mean(axis=1) / 32768
        size = int(long * f.getframerate())
    a = np.pad(a, (0, max(0, size - len(a))))[:size]
    return np.array([np.sqrt((c**2).mean()) for c in np.array_split(a, n)])


def ease(x: float) -> float:
    return 1 - (1 - min(1.0, max(0.0, x))) ** 3


def spaced(before: str, after: str) -> str:
    """Numbers stand a little apart from Chinese words."""
    return f"{before} {after}" if after[:1].isascii() else before + after


class Window(QWidget):
    """What every look of the settings window has in common."""

    WIDE, HIGH = 1240, 830
    SCREEN = QRectF(0, 0, 1240, 697.5)                  # where the picture of the game hangs

    def __init__(self, board: Board, assets: Path, parent: QWidget | None = None):
        super().__init__(parent)
        self.board, self.assets = board, assets
        self.setWindowFlags(Qt.WindowType.Window | Qt.WindowType.FramelessWindowHint | Qt.WindowType.WindowMinimizeButtonHint | Qt.WindowType.WindowSystemMenuHint)
        self.setAttribute(Qt.WidgetAttribute.WA_OpaquePaintEvent)
        self.setAttribute(Qt.WidgetAttribute.WA_QuitOnClose, False)
        self.setWindowTitle(TITLE)
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.k = 0.0                                    # real pixels for one logical pixel; 0: nothing is made yet
        self.motion = True
        self.demo: Demo | None = None
        self.items: list[Item] = []
        self.state: dict[str, object] = {}
        self.offsets: dict[str, tuple[float, float]] = {n: (0.0, 0.0) for n in AREAS}
        self._whose = "auto"                            # what was chosen before the health of the party was closed
        self._words = ("", "off"), ("", "")             # status and notes
        self._over: str | None = None                   # under the pointer
        self._focus: str | None = None                  # where the keyboard is, and whether it is being used
        self._keys = False
        self._told = ""                                 # what is being explained
        self._moves: dict[str, tuple[float, float]] = {}        # what is being animated: when it began, how long it takes
        self._old: dict[str, object] = {}               # what stood there before
        self._held: Item | None = None                  # the button is down on it
        self._grab: QPointF | None = None               # the window is being moved, by this spot
        self._from = QPointF(), (0.0, 0.0)              # where the pointer and the area were when it was taken
        self._dragged: str | None = None
        self._guides: list[tuple[str, float]] = []      # lines the dragged area follows, on the 3840x2160 picture
        self._home = False                              # let go now, it goes back to its usual place
        self._unsaved: str | None = None                # an area is being moved with a key that is still down
        self._sure = 0.0                                # when "quit" was clicked for the first time
        self._began = 0.0
        self._asked = 0.0
        self.timer = QTimer(self)
        self.timer.setTimerType(Qt.TimerType.PreciseTimer)
        self.timer.timeout.connect(self.tick)

    # ---- what a look has to bring ------------------------------------------------------------------

    def _make_pictures(self) -> None:
        """All that is kept while the window is open, for the size self.k."""

    def _drop_pictures(self) -> None:
        """They are large, and a game needs the memory."""

    def _arrange(self) -> None:
        """Set self.items in reading order, as the state and the offsets ask for."""

    def _retell(self, fade: bool = True) -> None:
        """Explain self._told."""

    def _paint(self, p: QPainter, region: QRegion) -> None:
        """Draw this part of the window."""

    def _where(self, what: str) -> QRegion:
        """What has to be drawn again when this item or switch changes, or this animation runs."""
        return QRegion(self.rect())

    def _alive(self) -> QRegion:
        """What the fight changes."""
        return QRegion()

    def _under(self, spot: QPointF) -> Item | None:
        return next((i for i in self.items if i.box.contains(spot)), None)

    # ---- open and close ----------------------------------------------------------------------------

    def open(self) -> None:
        if self.isVisible():
            if self.isMinimized():
                self.showNormal()
            self.raise_()
            self.activateWindow()
            return
        screen = QGuiApplication.screenAt(QCursor.pos()) or QGuiApplication.primaryScreen()
        free = screen.availableGeometry()
        self.motion = animated()
        self._over = self._focus = None
        self._keys, self._told, self._sure = False, "", 0.0
        self.prepare(self.factor_for(screen.logicalDotsPerInch(), free.size()))
        self.move(free.x() + (free.width() - self.width()) // 2, free.y() + (free.height() - self.height()) // 2)
        now = time.monotonic()
        self._moves = {what: (now + begins, long) for what, (begins, long) in OPENING.items()} if self.motion else {}
        self.setWindowIcon(self.icon())
        self.show()
        self.raise_()
        self.activateWindow()

    @classmethod
    def factor_for(cls, dpi: float, free: QSize) -> float:
        """The size of everything else on that screen, but never larger than the screen."""
        return min(dpi / 96, free.width() / cls.WIDE, free.height() / cls.HIGH)

    @staticmethod
    def icon() -> QIcon:
        """The diamond of the tray."""
        pixmap = QPixmap(64, 64)
        pixmap.fill(Qt.GlobalColor.transparent)
        p = QPainter(pixmap)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setBrush(QColor("#56b4e9"))
        p.setPen(Qt.PenStyle.NoPen)
        p.drawPolygon(diamond(32, 32, 26.9))
        p.end()
        return QIcon(pixmap)

    def prepare(self, k: float) -> None:
        """Everything that can be made before it is shown."""
        ink.load_fonts(self.assets / "settings")
        if self.demo is None:
            self.demo = Demo(self.assets)
            levels = {n: envelope(self.assets / "voice" / file_name("#" + n)) for n in TONES}
            top = max(v.max() for v in levels.values())
            self.levels = {n: (v / top) ** 0.8 for n, v in levels.items()}
        if self.k == 0:
            self._began = time.monotonic() - FIRST
        self.k = k
        self.setFixedSize(math.floor(self.WIDE * k), math.floor(self.HIGH * k))
        self._ask()
        self._make_pictures()
        self._arrange()
        self._retell(False)

    def showEvent(self, _e: object) -> None:  # noqa: N802 - Qt name
        if self.k == 0:
            self.prepare(1.0)
        if sys.platform == "win32" and QGuiApplication.platformName() == "windows":
            corner = ctypes.c_int(3)                    # Windows 11: small round corners, and with them a shadow
            ctypes.WinDLL("dwmapi").DwmSetWindowAttribute(wintypes.HWND(int(self.winId())), 33, ctypes.byref(corner), 4)
        self._pace()

    def closeEvent(self, _e: object) -> None:  # noqa: N802
        self._rest()
        self._moves.clear()
        self.k = 0.0
        self._drop_pictures()

    def hideEvent(self, _e: object) -> None:  # noqa: N802
        self._rest()

    def changeEvent(self, e: QEvent) -> None:  # noqa: N802
        if e.type() == QEvent.Type.WindowStateChange:
            self._pace()

    def _rest(self) -> None:
        self.timer.stop()
        self._let_go()

    def _pace(self) -> None:
        """How often there is something to do: nothing at all while nobody can see it."""
        if not self.isVisible() or self.isMinimized() or self.k == 0:
            self.timer.stop()
            return
        every = 16 if self._moves else 33 if self.motion else 250
        if not self.timer.isActive() or self.timer.interval() != every:
            self.timer.start(every)

    # ---- what the program says ---------------------------------------------------------------------

    def refresh(self) -> None:
        """Something was changed, here or elsewhere."""
        if self.k == 0:
            return
        old = self.state
        self._ask()
        for name, value in self.state.items():
            if old.get(name) != value:
                self._animate(name, STROKE if name in CHOICES else PRESS, old.get(name))
        self._arrange()
        if self._told and self._item(self._told) is None:
            self._told = ""                             # what was explained is no longer there
        self._retell(False)
        self.update()

    def _ask(self) -> None:
        """The switches and choices, for every area whether it is on and where it is, and the lines of words."""
        get = self.board.get
        state = {n: bool(get(n)) for n in (*SWITCHES, "strip", "alert", "next")}
        state |= {"party": get("party") if get("party") in WHOSE else "auto", "scale": float(get("scale")), "rate": float(get("rate")), "server": get("server"), "speaker": get("speaker")}
        state["health"] = state["party"] != "off"       # the area in the picture and "whose" are one and the same
        state["private"] = state["private"] and self.board.can("private")
        self.state = state
        if state["health"]:
            self._whose = str(state["party"])
        if self._dragged is None:
            self.offsets = {n: tuple(self.board.offset(n)) for n in AREAS}
        self._words = self.board.status(), self.board.notes()

    def _on(self, area: str) -> bool:
        return bool(self.state["health" if area == "party" else area])

    def _set(self, name: str, value: object) -> None:
        self.board.set(name, value)
        self.refresh()

    def _item(self, name: str | None) -> Item | None:
        return next((i for i in self.items if i.name == name), None)

    # ---- time --------------------------------------------------------------------------------------

    def _animate(self, what: str, length: float, before: object = None) -> None:
        if self.motion and self.isVisible():
            self._moves[what], self._old[what] = (time.monotonic(), length), before
            self._pace()

    def _progress(self, what: str) -> float:
        """0 to 1; 1 as well for what does not move at all."""
        if what not in self._moves:
            return 1.0
        began, length = self._moves[what]
        return min(1.0, max(0.0, (time.monotonic() - began) / length))

    def _skip(self) -> None:
        """Nobody has to wait for the opening."""
        if any([self._moves.pop(what, None) for what in OPENING]):
            self.update()

    def _scene(self, area: str = "") -> Scene:
        """The made-up fight; with `area` a moment in which there is something to see of it."""
        t = time.monotonic() - self._began if self.motion else FIRST
        return self.demo.example(area, t) if area else self.demo.scene(t)

    def tick(self) -> None:
        now, dirty = time.monotonic(), QRegion()
        for what in self._moves:
            dirty += self._where(what)
        for what in [n for n, (began, length) in self._moves.items() if now >= began + length]:
            del self._moves[what]
            self._old.pop(what, None)
        if self._sure and now - self._sure > SURE:
            self._sure = 0.0
            self._arrange()
            self._retell(False)
            dirty += self._where("quit")
        if now - self._asked > 0.5:                     # the status line, and what changes without anybody telling
            self._asked = now
            if self._fit():
                return
            words = self.board.status(), self.board.notes()
            if words[1] != self._words[1]:
                self.refresh()
            elif words != self._words:
                self._words = words
                self._arrange()
                dirty += self._where("status")
        if self.motion:
            dirty += self._alive()
        if not dirty.isEmpty():
            self.update(dirty)
        self._pace()

    # ---- drawing -----------------------------------------------------------------------------------

    def _real(self, box: QRectF) -> QRect:
        """Whole pixels of the screen."""
        x, y = whole(box.x() * self.k), whole(box.y() * self.k)
        return QRect(x, y, whole(box.right() * self.k) - x, whole(box.bottom() * self.k) - y)

    def _painter(self, on: QPixmap | QWidget, corner: QPointF = QPointF(0, 0)) -> QPainter:
        p = QPainter(on)
        p.setRenderHints(QPainter.RenderHint.Antialiasing | QPainter.RenderHint.SmoothPixmapTransform)
        p.translate(-whole(corner.x() * self.k), -whole(corner.y() * self.k))
        p.scale(self.k, self.k)
        return p

    def _make(self, box: QRectF, draw: Callable[[QPainter], None], solid: bool = False) -> QPixmap:
        """This part of the window as a picture of its own."""
        pixmap = QPixmap(self._real(box).size())
        if not solid:
            pixmap.fill(Qt.GlobalColor.transparent)
        p = self._painter(pixmap, box.topLeft())
        try:
            draw(p)
        finally:
            p.end()
        return pixmap

    def paintEvent(self, e) -> None:  # noqa: ANN001, N802
        if self.k == 0:
            return
        p = self._painter(self)
        try:
            self._paint(p, e.region())
        finally:
            p.end()

    def _draw_area(self, p: QPainter, name: str, scene: Scene, scale: float, offset: tuple[float, float] = (0, 0)) -> None:
        """What the program does in the game: the same function, the same place, in the units of a 3840x2160 picture."""
        (x, y, w, h), draw = AREAS[name]
        p.save()
        if name == "alert":
            room = max(w, paint.CALL * scale + 160)
            p.translate(x + w / 2 - room / 2 + offset[0], y + offset[1])
            draw(p, scene, room, scale, max(map(abs, offset)) < NEAR)
        else:
            p.translate(x + w / 2 + offset[0], y + h / 2 + offset[1])
            p.scale(scale, scale)
            p.translate(-w / 2, -h / 2)
            draw(p, scene)
        p.restore()

    # ---- explanations ------------------------------------------------------------------------------

    def _about(self, item: Item | None) -> tuple[str, str, bool, str, str]:
        """Heading, state, whether that is "on", the long text, and what a click does."""
        if item is None:
            return TELL[""][0], "", False, TELL[""][1], ""
        topic, state = item.topic, self.state
        head, text = TELL[topic]
        if item.name.startswith("area"):
            on = self._on(item.value)
            if self._dragged == item.value:
                hint = "松手就回到原位" if self._home else "松手就放在这里"
            elif self._keys and self._focus == item.name:
                hint = ("空格关掉" if on else "空格打开") + "，方向键挪，Shift 挪得快"
            else:
                hint = "单击关掉，按住拖走" if on else "单击打开，按住拖走"
            return head, "现在开着" if on else "现在关着", on, text, hint
        if topic in SWITCHES:
            if not self.board.can(topic):
                return head, "用不了", False, TOO_OLD if topic == "private" else text, ""
            on = bool(state[topic])
            hint = f"点一下听「{TONES[item.value]}」" if item.value else "点一下关掉" if on else "点一下打开"
            return head, "现在开着" if on else "现在关着", on, text, hint
        if topic in CHOICES:
            values = CHOICES[topic]
            now = values.get(state[topic]) or NUMBERS[topic](state[topic])
            mine = next(words for v, words in values.items() if str(v) == item.value)
            return head, spaced("现在选的是", now), True, text, "现在就是它" if mine == now else spaced("点一下换成", mine)
        if topic == "reset":
            moved = sum(tuple(o) != (0, 0) for o in self.offsets.values())
            return head, f"挪动过 {moved} 个区" if moved else "都在原位", False, text, "点一下，全部回到原位" if moved else "现在不用恢复"
        if topic == "page":
            return head, self._words[1][1], False, text, f"现在用的是 {__version__}"
        hints = {"sounds": "点一下打开文件夹", "save": "点一下保存", "data": "点一下打开", "film": "点一下打开浏览器", "close": "点一下收起，按 Esc 也行"}
        return head, "", False, text, hints.get(topic) or ("再点一次就退出" if self._sure else "要点两下，免得点错")

    def _speak(self) -> None:
        """The same for somebody who has it read out."""
        head, state, _, text, hint = self._about(self._item(self._told))
        name = "，".join(x for x in (head, state) if x)
        if name != self.accessibleName():
            self.setAccessibleName(name)
            self.setAccessibleDescription(text + hint)
            if self._keys and self.isVisible():
                QAccessible.updateAccessibility(QAccessibleEvent(self, QAccessible.Event.NameChanged))

    # ---- pointer -----------------------------------------------------------------------------------

    def _at(self, e) -> QPointF:  # noqa: ANN001
        return e.position() / self.k

    def _touch(self, name: str | None) -> None:
        """Draw it again."""
        if name:
            self.update(self._where(name))

    def _hover(self, item: Item | None) -> None:
        name = item.name if item else None
        if name == self._over:
            return
        self._touch(self._over)
        self._over = name
        self._touch(name)
        self.setCursor(Qt.CursorShape.PointingHandCursor if name else Qt.CursorShape.ArrowCursor)
        if name and name != self._told:                 # over nothing, the last one stays
            self._told = name
            self._retell()

    def mouseMoveEvent(self, e) -> None:  # noqa: ANN001, N802
        if self.k == 0:
            return
        if self._grab is not None:
            self.move((e.globalPosition() - self._grab).toPoint())
            self._fit()
            return
        spot = self._at(e)
        if self._held is None:
            self._hover(self._under(spot))
            return
        if not self._held.name.startswith("area"):
            return
        start, offset = self._from
        way = spot - start
        if self._dragged is None:
            if math.hypot(way.x(), way.y()) < 4:
                return
            self._dragged = self._held.value
            self.setCursor(Qt.CursorShape.SizeAllCursor)
        unit = self.SCREEN.width() / 3840
        self._carry(self._dragged, offset[0] + way.x() / unit, offset[1] + way.y() / unit)

    def _inside(self, area: str, x: float, y: float) -> tuple[float, float]:
        """An area stays on the screen."""
        home = box_of(area, float(self.state["scale"]))
        return min(max(x, -home.left()), 3840 - home.right()), min(max(y, -home.top()), 2160 - home.bottom())

    def _carry(self, area: str, x: float, y: float) -> None:
        """An area on its way: it follows the guide lines and snaps back to its usual place."""
        middle = box_of(area, float(self.state["scale"])).center()
        (x, y), was, self._guides = self._inside(area, x, y), self._home, []
        self._home = max(abs(x), abs(y)) < NEAR
        if self._home:
            x = y = 0.0
        else:
            for goal in (0.0, 1920 - middle.x()):       # straight above or below its usual place, or the middle of the screen
                if abs(x - goal) < ALIGN:
                    x = goal
                    self._guides.append(("x", middle.x() + x))
                    break
            if abs(y) < ALIGN:
                y = 0.0
                self._guides.append(("y", middle.y()))
        self.offsets[area] = x, y
        self.board.move(area, x, y, False)
        self._arrange()
        if was != self._home or self._told != f"area {area}" or self._over != f"area {area}":
            self._told = self._over = f"area {area}"
            self._retell(False)
        self._touch(f"area {area}")

    def mousePressEvent(self, e) -> None:  # noqa: ANN001, N802
        if e.button() != Qt.MouseButton.LeftButton or self.k == 0:
            return
        self._skip()
        item = self._under(self._at(e))
        if self._keys:
            self._keys = False
            self._touch(self._focus)
        if item is None:
            self._grab = e.position()
            return
        self._focus, self._held = item.name, item
        if item.name.startswith("area"):
            self._from = self._at(e), self.offsets[item.value]

    def mouseReleaseEvent(self, e) -> None:  # noqa: ANN001, N802
        if e.button() != Qt.MouseButton.LeftButton or self.k == 0:
            return
        held, dragged = self._held, self._dragged
        self._let_go()
        under = self._under(self._at(e))
        if dragged is None and held is not None and under is not None and under.name == held.name:
            self.press(held.name)
        elif held is not None:
            self._hover(under)

    def _let_go(self) -> None:
        """Whatever was held is dropped where it is."""
        area, was = self._dragged or self._unsaved, self._dragged
        self._dragged = self._held = self._grab = self._unsaved = None
        self._guides, self._home = [], False
        if area is not None:
            self.board.move(area, *self.offsets[area], True)
            self.refresh()
        if was:
            self.setCursor(Qt.CursorShape.PointingHandCursor)

    def leaveEvent(self, _e: object) -> None:  # noqa: N802
        if self._held is None:
            self._hover(None)

    # ---- keyboard ----------------------------------------------------------------------------------

    def event(self, e: QEvent) -> bool:
        if e.type() == QEvent.Type.KeyPress and e.key() in (Qt.Key.Key_Tab, Qt.Key.Key_Backtab) and self.k:
            self._skip()
            back = e.key() == Qt.Key.Key_Backtab or bool(e.modifiers() & Qt.KeyboardModifier.ShiftModifier)
            self._step(-1 if back else 1)
            return True
        return super().event(e)

    def _step(self, way: int) -> None:
        stops = list(dict.fromkeys(i.stop for i in self.items))
        now = self._item(self._focus)
        if now is None:
            stop = stops[0 if way > 0 else -1]
        elif not self._keys:
            stop = now.stop                             # the keyboard begins where the pointer was
        else:
            stop = stops[(stops.index(now.stop) + way) % len(stops)]
        group = [i for i in self.items if i.stop == stop]
        if stop in NUMBERS:                             # it may be one that is not in the row
            self._go(min(group, key=lambda i: abs(float(i.value) - float(self.state[stop]))))
        else:
            self._go(next((i for i in group if stop in CHOICES and i.value == self.state[stop]), group[0]))

    def _go(self, item: Item) -> None:
        self._touch(self._focus)
        self._keys, self._focus, self._told = True, item.name, item.name
        self._touch(item.name)
        self._retell()

    def keyPressEvent(self, e) -> None:  # noqa: ANN001, N802
        if self.k == 0:
            return
        self._skip()
        key, item = e.key(), self._item(self._focus) if self._keys else None
        arrows = {Qt.Key.Key_Left: (-1, 0), Qt.Key.Key_Right: (1, 0), Qt.Key.Key_Up: (0, -1), Qt.Key.Key_Down: (0, 1)}
        if key == Qt.Key.Key_Escape:
            self.close()
        elif item is None:
            super().keyPressEvent(e)
        elif key in (Qt.Key.Key_Space, Qt.Key.Key_Return, Qt.Key.Key_Enter):
            if not e.isAutoRepeat():
                self.press(item.name)
        elif key in arrows and item.name.startswith("area"):
            self._nudge(item.value, arrows[key], LEAP if e.modifiers() & Qt.KeyboardModifier.ShiftModifier else STEP)
        elif key in arrows:
            group = [i for i in self.items if i.stop == item.stop]
            there = group.index(item) + sum(arrows[key])
            if len(group) > 1 and 0 <= there < len(group):
                self._go(group[there])
                if item.stop in CHOICES:
                    self.press(group[there].name)
        else:
            super().keyPressEvent(e)

    def _nudge(self, area: str, way: tuple[int, int], step: int) -> None:
        x, y = self.offsets[area]
        x, y = self._inside(area, x + way[0] * step, y + way[1] * step)
        self.offsets[area] = (0.0, 0.0) if max(abs(x), abs(y)) < NEAR else (x, y)
        self.board.move(area, *self.offsets[area], False)
        self._unsaved = area                            # for good when the key comes up
        self._arrange()
        self._touch(f"area {area}")

    def keyReleaseEvent(self, e) -> None:  # noqa: ANN001, N802
        if self._unsaved and not e.isAutoRepeat():
            self._let_go()

    def focusOutEvent(self, _e: object) -> None:  # noqa: N802
        if self._unsaved:
            self._let_go()

    # ---- what a click does -------------------------------------------------------------------------

    def press(self, name: str) -> None:
        item = self._item(name)
        if item is None:
            return
        first, value, sure = name.partition(" ")[0], item.value, bool(self._sure)
        self._sure = 0.0
        if first == "quit":
            if sure:
                self.board.do("quit")
            else:
                self._sure = time.monotonic()
        elif first == "area":
            if value == "party":
                self._set("party", "off" if self._on("party") else self._whose)
            else:
                self._set(value, not self._on(value))
        elif first in CHOICES:
            new = next(v for v in CHOICES[first] if str(v) == value)
            if self.state[first] != new:
                self._set(first, new)
        elif first in SWITCHES:
            if self.board.can(first):
                self._set(first, not self.state[first])
        elif first == "tone":
            self.board.do(name)
            heard = np.flatnonzero(self.levels[value] > 0.05)[-1] + 2
            self._animate(name, 0.95 * float(heard) / len(self.levels[value]))
        elif first == "close":
            self.close()
        else:
            self.board.do(first)
        if (first == "quit" or sure or first not in (*CHOICES, *SWITCHES, "area", "tone")) and self.k:
            self.refresh()

    # ---- another screen ----------------------------------------------------------------------------

    def _fit(self) -> bool:
        """The size belongs to the screen the window is on. True if it has changed."""
        screen = self.screen()
        if screen is None or not self.isVisible():
            return False
        k = self.factor_for(screen.logicalDotsPerInch(), screen.availableGeometry().size())
        if abs(k - self.k) < 0.005:
            return False
        ratio = k / self.k
        self.prepare(k)
        if self._grab is not None:                      # it stays under the pointer
            self._grab *= ratio
            self.move(QCursor.pos() - self._grab.toPoint())
        self.update()
        return True


# ---- the look: a scroll --------------------------------------------------------------------------------

W, H = Window.WIDE, Window.HIGH
TOP, END = 38, 510                                      # the scroll, from edge to edge of the window
PIC = QRectF(336, 62, 720, 405)
NOTE = QRectF(66, 62, 250, 405)                         # the sheet where everything is explained
NAME = QRectF(1076, 62, 128, 405)                       # the title sheet
BAND = QRectF(0, TOP - 30, W, END - TOP + 62)           # the scroll with its rods and its shadow
STRIP = QRectF(0, 0, W, TOP - 2)
PLATE = QRectF(NOTE.x(), NOTE.y(), NOTE.width(), 156)   # the picture at the top of the explanation
UNIT = PIC.width() / 3840
LOOK, HEAR, READ = 118, 524, 902                        # left edges of the three columns
ROWS = (550, 649, 748)                                  # baselines of their headings
SIDES = {"strip": "left", "alert": "right", "party": "left", "next": "right"}     # where a slip stands if there is room

# a closer look at each area: middle of it from the area's corner, size, and two things to point at (words, way of the line from there)
DETAIL = {
    "strip": ((325, 132), 0.37, (("还要几秒", ((76, 222),)), ("亮着，能按", ((466, 234),)))),
    "alert": ((700, 176), 0.265, (("做什么", ((326, 152),)), ("还剩几秒", ((1076, 156),)))),
    "party": ((165, 148), 0.46, (("没事，变淡", ((2, 90), (-46, 90))), ("血少了", ((328, 204), (376, 204))))),
    "next": ((170, 118), 0.60, (("下一招", ((14, 76),)), ("还有几秒", ((338, 36), (362, 36))))),
}


def on_sheet(b: QRectF) -> QRectF:
    """From the 3840x2160 picture to the window."""
    return QRectF(PIC.x() + b.x() * UNIT, PIC.y() + b.y() * UNIT, b.width() * UNIT, b.height() * UNIT)


def overlap(a: QRectF, b: QRectF) -> float:
    c = a.intersected(b)
    return max(0.0, c.width()) * max(0.0, c.height())


def place_slips(boxes: dict[str, QRectF], sizes: dict[str, tuple[float, float]], before: dict[str, tuple] | None = None) -> dict[str, tuple[QRectF, tuple]]:
    """Every area has a slip of paper with its name. It stands beside it: on its own side if there is room, else on another, never
    over an area or another slip and never outside of the picture. `before`: the places until now, kept as long as they are free."""
    sheet, gap, out = PIC.adjusted(5, 5, -5, -5), 8, {}
    for name, b in boxes.items():
        w, h = sizes[name]
        across = {"top": b.top() - 1, "middle": b.center().y() - h / 2, "bottom": b.bottom() - h + 1}
        along = {"start": b.left() - 1, "middle": b.center().x() - w / 2, "end": b.right() - w + 1}
        rows = ("middle", "top", "bottom") if name == "strip" else ("top", "middle", "bottom")
        spots = {("left", r): (b.left() - w - gap, across[r]) for r in rows} | {("right", r): (b.right() + gap, across[r]) for r in rows}
        spots |= {("above", c): (along[c], b.top() - h - gap) for c in along} | {("below", c): (along[c], b.bottom() + gap) for c in along}
        order = sorted(spots, key=lambda s: (s != (before or {}).get(name), s[0] != SIDES[name], ("left", "right", "above", "below").index(s[0])))
        taken = [*(x.adjusted(-5, -5, 5, 5) for x in boxes.values()), *(x.adjusted(-4, -4, 4, 4) for x, _ in out.values())]
        found = None
        for spot in order:
            box = QRectF(*spots[spot], w, h)
            if sheet.contains(box) and not any(t.intersects(box) for t in taken):
                found = box, spot
                break
        if found is None:                               # crowded: the nearest free place, or else the one that hides least
            grid = [QRectF(x, y, w, h) for y in np.arange(sheet.top(), sheet.bottom() - h, 9) for x in np.arange(sheet.left(), sheet.right() - w, 12)]
            far = lambda r: math.hypot(r.center().x() - b.center().x(), r.center().y() - b.center().y())  # noqa: E731
            found = min(grid, key=lambda r: (sum(overlap(r, t) for t in taken), far(r))), ("free", "")
        out[name] = found
    return out


def line(p: QPainter, colour: QColor, thick: float, *points: tuple[float, float]) -> None:
    p.setPen(QPen(colour, thick, Qt.PenStyle.SolidLine, Qt.PenCapStyle.FlatCap, Qt.PenJoinStyle.MiterJoin))
    p.setBrush(Qt.BrushStyle.NoBrush)
    p.drawPolyline(QPolygonF([QPointF(*q) for q in points]))


def shape(p: QPainter, colour: QColor, *points: tuple[float, float]) -> None:
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(colour)
    p.drawPolygon(QPolygonF([QPointF(*q) for q in points]))


def rhombus(p: QPainter, colour: QColor, cx: float, cy: float, r: float) -> None:
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(colour)
    p.drawPolygon(diamond(cx, cy, r))


class SettingsWindow(Window):
    """The scroll."""

    SCREEN = PIC

    def __init__(self, board: Board, assets: Path, parent: QWidget | None = None):
        super().__init__(board, assets, parent)
        self.boxes: dict[str, QRectF] = {}              # the areas in the picture, and their slips
        self.slips: dict[str, tuple[QRectF, tuple]] = {}
        self._live: Callable[[QPainter], None] | None = None        # what moves in the explanation
        self._beat = False
        self._note = self._before = None                # the explanation, and the one that is fading

    # ---- pictures that are kept --------------------------------------------------------------------

    def _make_pictures(self) -> None:
        folder = self.assets / "settings"
        self.craft = ink.Craft(folder, self.k)
        raw = {"still": ink.read(folder / "still.jpg"), "ink": ink.read(folder / "ink.jpg")} | {n: ink.read(folder / f"{n}.png", cv2.IMREAD_GRAYSCALE) for n in ("alive", "soak")}
        size = self._real(PIC).width(), self._real(PIC).height()
        self._raw = {n: cv2.resize(a, size, interpolation=cv2.INTER_AREA if size[0] < a.shape[1] else cv2.INTER_CUBIC) for n, a in raw.items()}
        self._large = raw["still"]
        x, y, w, h = paint.ALERT                        # the colours behind a call, as the program has them in the game
        self._ground = cv2.resize(self._large[(y - 20) // 2 : (y + h) // 2, x // 2 : (x + w) // 2], (w // paint.CELL, (h + 20) // paint.CELL), interpolation=cv2.INTER_AREA)
        self._slip_sizes = {n: (width(TELL["health" if n == "party" else n][0], font(13, SERIF)) + 42, 28.0) for n in AREAS}
        self._page = self._make(QRectF(0, 0, W, H), self._draw_page, True)
        self._scroll = self._make(BAND, self._draw_scroll)
        self._roll = self._make(QRectF(0, BAND.y(), 72, BAND.height()), self._draw_roll)
        self._base = QPixmap(self._page)
        p = self._painter(self._base)
        self.craft.put(p, self._scroll, BAND.x(), BAND.y())
        self.craft.put(p, self._roll, 0, BAND.y())
        p.end()

    def _drop_pictures(self) -> None:
        self._live = self._note = self._before = None
        self.craft = self._raw = self._large = self._page = self._scroll = self._roll = self._base = None

    # ---- places ------------------------------------------------------------------------------------

    def _arrange(self) -> None:
        (words, _), (older, newer) = self._words
        self.items = items = []

        def add(name: str, x: float, y: float, w: float, h: float) -> None:
            items.append(Item(name, QRectF(x, y, w, h)))

        # the strip at the top: status and quit at the left, what is done once at the right, and news between them
        f = font(13)
        self._status_room = 232
        x = 84 + min(self._status_room, math.ceil(width(words, font(13, MEDIUM)) / 24) * 24) + 24         # in steps, or "quit" would tremble
        self._quit_words = "再点一次就退出" if self._sure else "退出程序"
        add("quit", x - 7, 8, width(self._quit_words, f) + 14, 25)
        x += width("再点一次就退出", f) + 22
        if newer:
            self._ribbon = f"有新版 {ink.shorten(newer, font(13, MEDIUM), 60)}，点这里下载"
            w = width(self._ribbon, font(13, MEDIUM)) + 34
            add("page", x, 6.5, w, 26)
            x += w + 16
        self._older_x, right, self._links = x, 1168.0, {}
        links = {"film": "看介绍视频（B 站）", "data": "打开数据文件夹", "save": "保存刚才的画面（反馈问题用）"}
        if older or newer:                              # room for the news; the sheet tells the rest
            links = {n: words.partition("（")[0] for n, words in links.items()}
        at = len(items)
        for name, link in links.items():
            w = width(link, f)
            right -= w
            self._links[name] = link, right
            items.insert(at, Item(name, QRectF(right - 7, 8, w + 14, 25)))
            right -= 28
        self._older_room = right - x
        add("close", 1184, 5, 30, 30)
        # the picture
        scale = float(self.state["scale"])
        self.boxes = {n: on_sheet(box_of(n, scale, self.offsets[n])).adjusted(-3, -3, 3, 3) for n in AREAS}
        inside = {n: b.intersected(PIC) if b.intersects(PIC) else b for n, b in self.boxes.items()}
        moving = self._dragged or self._unsaved
        self.slips = place_slips(inside, self._slip_sizes, {n: s for n, (_, s) in self.slips.items()} if moving else None)
        items += [Item(f"area {n}", b) for n, b in inside.items()]
        add("reset", PIC.right() - 112, 475, 112, 26)
        add("updates", NAME.x() + 6, NAME.y() + 254, NAME.width() - 12, 28)
        add("shown", NAME.x() + 6, NAME.y() + 292, NAME.width() - 12, 104)
        # the three columns
        y1, y2, y3 = ROWS
        for i, v in enumerate(SIZES):
            add(f"scale {v}", LOOK - 4 + i * 62, y1 + 6.5, 60, 68)
        for i, v in enumerate(WHOSE):
            add(f"party {v}", LOOK - 4 + i * 79, y2 + 6.5, 74, 68)
        add("private", LOOK - 7, y3 - 21, 346, 84)
        add("voice", HEAR - 7, y1 - 21, 318, 48)
        for i, v in enumerate(SPEAKERS):
            add(f"speaker {v}", HEAR + 196 + i * 62, y1 - 20, 58, 26)
        add("sounds", HEAR, y1 + 37, width(TELL["sounds"][0], font(13, MEDIUM)) + 34, 26)
        add("tones", HEAR - 7, y2 - 21, 318, 48)
        for i, v in enumerate(TONES):
            add(f"tone {v}", HEAR + 34 + i * 66, y2 + 28, 63, 52)
        add("countdown", HEAR - 7, y3 - 21, 318, 84)
        for i, v in enumerate(SERVERS):
            add(f"server {v}", READ - 3, y1 + 11.5 + i * 32, 252, 30)
        for i, v in enumerate(RATES):
            add(f"rate {v}", READ - 3 + i * 54, y2 + 25, 52, 55)
        add("screen", READ - 7, y3 - 21, 312, 84)

    def _under(self, spot: QPointF) -> Item | None:
        if PIC.contains(spot):
            names = [n for n, (b, _) in self.slips.items() if b.contains(spot)]
            names += sorted((n for n, b in self.boxes.items() if b.contains(spot)), key=lambda n: self.boxes[n].width() * self.boxes[n].height())
            return self._item(f"area {names[0]}") if names else None
        found = [i for i in self.items if not i.name.startswith("area") and i.box.contains(spot)]
        return min(found, key=lambda i: i.box.width() * i.box.height(), default=None)

    def _where(self, what: str) -> QRegion:
        if what in OPENING:
            boxes = [BAND if what == "unroll" else PIC]
        elif what == "note":
            boxes = [NOTE]
        elif what in ("quit", "status"):
            boxes = [STRIP]
        elif what.startswith("area") or what in ("health", "strip", "alert", "next"):
            boxes = [PIC]
        else:                                           # the item itself, or all of one of several
            boxes = [i.box.adjusted(-14, -14, 14, 14) for i in self.items if i.name == what or what in CHOICES and i.stop == what]
            boxes += [PLATE] if what.startswith("tone ") else [PIC] if what in ("shown", "scale") else []
        out = QRegion()
        for box in boxes:
            out += self._real(box)
        return out

    def _reach(self, name: str, box: QRectF) -> QRectF:
        """All an area draws on: the glass behind a call hides the game's own words, so it can be larger than the call."""
        if name != "alert" or max(map(abs, self.offsets[name])) >= NEAR:
            return box
        (x, y, w, _), scale = paint.ALERT, float(self.state["scale"])
        room = max(w, paint.CALL * scale + 160)
        return box.united(on_sheet(QRectF(x + w / 2 - room / 2, y, room, 300 * max(1.0, scale))))

    def _alive(self) -> QRegion:
        out = QRegion()
        if self.state["shown"] and not any(what in self._moves for what in OPENING):
            for name, box in self.boxes.items():
                if self._on(name):
                    out += self._real(self._reach(name, box).intersected(PIC))
        self._beat = not self._beat                     # the closer look needs fewer pictures; a light that runs does not
        if self._live is not None and (self._beat or self._told.startswith(("tone", "rate"))):
            out += self._real(PLATE)
        return out

    # ---- the page: all that never changes ------------------------------------------------------------

    def _draw_page(self, p: QPainter) -> None:
        c = self.craft
        c.fill(p, QRectF(0, 0, W + 1, H + 1), "paper", PAGE, 0.9)
        # no sheet of paper is equally light everywhere
        soft = cv2.resize(ink.noise(20, 30, 4, 52), (240, 160), interpolation=cv2.INTER_CUBIC)
        p.drawPixmap(QRectF(0, 0, W, H), ink.picture(np.repeat(((soft > 0) * 255)[..., None], 3, axis=2), np.abs(soft) * 9), QRectF(0, 0, 240, 160))
        p.setPen(QPen(QColor(60, 80, 84, 90), 1))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawRect(QRectF(0.5, 0.5, self.width() / self.k - 1, self.height() / self.k - 1))
        for x, sign in ((60, "看"), (466, "听"), (844, "认")):
            c.paint(p, "group" + sign, x, ROWS[0] - 23, 52, 58, lambda d, s=sign: glyph(d, s, font(46, BRUSH), 26, 29, 0.9), INK, 0.42, ord(sign), 5)
        self._page_look(p)
        self._page_hear(p)
        self._page_read(p)

    def _heading(self, p: QPainter, x: float, y: float, topic: str) -> None:
        """The name of an option, and for one of several the line beside it."""
        w = say(p, x, y, TELL[topic][0], font(15.5, SERIF))
        if topic == "rate":                             # too long for that
            say(p, x, y + 20, SHORT[topic], font(13), SOFT)
        elif topic in CHOICES and topic in SHORT:
            say(p, x + w + 12, y, SHORT[topic], font(13), SOFT)

    def _words_of(self, p: QPainter, x: float, y: float, topic: str, room: float) -> None:
        """Beside a seal: a name, and a line that is always there."""
        self._heading(p, x + 40, y, topic)
        tell(p, x + 40, y + 20, SHORT[topic], font(13), room - 40, 18)

    def _page_look(self, p: QPainter) -> None:
        x, (y1, y2, y3) = LOOK, ROWS
        self._heading(p, x, y1, "scale")
        art = paint.skill_image(self.demo.skills["hand0", "Q"], False, True)
        for i, size in enumerate(SIZES):
            cx, cy, d = x + 26 + i * 62, y1 + 31, 25 * size
            rhombus(p, QColor(20, 26, 28, 205), cx, cy, d / 2 + 2.2)
            p.drawImage(QRectF(cx - d / 2, cy - d / 2, d, d), art)
        self._heading(p, x, y2, "party")
        for i, who in enumerate(WHOSE):
            self.craft.paint(p, "who" + who, x + 33 + i * 79 - 26, y2 + 13, 52, 36, lambda d, w=who: self._bars(d, w), INK, 0.3, 60 + i, 8)
        self._words_of(p, x, y3, "private", 206)
        box = QRectF(x + 218, y3 - 14, 112, 52)
        self._split(p, box)
        for i, words in enumerate(("你看", "录像")):
            say(p, box.x() + 28 + i * 56, box.bottom() + 15.5, words, font(13), SOFT, "c")

    @staticmethod
    def _bars(d: QPainter, who: str) -> None:
        """Whose health: the whole list, one bar, either of them, or an empty place."""
        full = (30, 24, 28, 17, 26)
        bar = lambda x, y, w, h: d.fillRect(QRectF(x, y, w, h), BLACK)  # noqa: E731
        if who == "auto":
            for j, w in enumerate(full):
                bar(2, 4 + j * 6, w * 0.62, 3.4)
            bar(32, 16, 18, 3.6)
            line(d, BLACK, 1, (23, 34), (30, 2))
        elif who == "all":
            for j, w in enumerate(full):
                bar(10, 4 + j * 6, w, 3.4)
        elif who == "me":
            bar(10, 16, 32, 3.8)
        else:
            d.setPen(QPen(BLACK, 1, Qt.PenStyle.DashLine))
            d.drawRect(QRectF(10, 4, 32, 28))

    def _split(self, p: QPainter, box: QRectF) -> None:
        """The same moment twice in one picture: at the left as the player sees it, at the right as it is recorded."""
        k, c = box.width() / 1060, self.craft
        c.shadow(p, box, 1.8, 0.6, 110)
        left, top = 1920 - 530, 452 - box.height() / k / 2
        c.put(p, self._cut(box, left, top, k), box.x(), box.y())
        scene = self.demo.scene(FIRST)
        scene.ground = self._ground
        p.save()
        p.setClipRect(QRectF(box.x(), box.y(), box.width() / 2, box.height()))
        p.translate(box.x() - left * k, box.y() - top * k)
        p.scale(k, k)
        self._draw_area(p, "alert", scene, 1.0)
        p.restore()
        line(p, WHITE, 1.4, (box.center().x(), box.y()), (box.center().x(), box.bottom()))
        r = 2.4 + 2.4 * box.width() / 250               # the red light of a recorder
        p.setPen(QPen(WHITE, 0.8))
        p.setBrush(RED)
        p.drawEllipse(QPointF(box.right() - 4 - r, box.y() + 4 + r), r, r)

    def _cut(self, box: QRectF, left: float, top: float, k: float) -> QPixmap:
        """A piece of the game picture, as large as `box`; `k` logical pixels for one of the 3840x2160 picture."""
        size, large, real = self._real(box).size(), self._large, k * self.k * 2
        turn = np.float32([[real, 0, -left * k * self.k], [0, real, -top * k * self.k]])
        if real < 0.6:                                  # much smaller: average first, or it gets grainy
            large = cv2.resize(large, None, fx=real, fy=real, interpolation=cv2.INTER_AREA)
            turn[0, 0] = turn[1, 1] = 1
        how = cv2.INTER_LINEAR if real <= 1 else cv2.INTER_CUBIC
        return ink.picture(cv2.warpAffine(large, turn, (size.width(), size.height()), flags=how, borderMode=cv2.BORDER_REPLICATE))

    def _tone(self, tone: str, wide: float = 52, mid: float = 16, tall: float = 14) -> QPainterPath:
        """A tone as the stroke of a brush: as thick as it is loud."""
        v = self.levels[tone]
        n = int(np.flatnonzero(v > 0.05)[-1]) + 2
        xs, hi = np.linspace(2, 2 + wide, len(v))[:n], tall * (0.025 + v[:n])
        path = QPainterPath()
        path.addPolygon(QPolygonF([QPointF(a, mid - b) for a, b in zip(xs, hi)] + [QPointF(a, mid + b) for a, b in zip(xs[::-1], hi[::-1])]))
        path.closeSubpath()
        return path

    def _page_hear(self, p: QPainter) -> None:
        x, c, (y1, y2, y3) = HEAR, self.craft, ROWS
        self._words_of(p, x, y1, "voice", 318)
        b = self._tab(p, x, y1 + 37, TELL["sounds"][0], 12)
        say(p, b.right() + 11, y1 + 54.8, SHORT["sounds"], font(13), SOFT)
        self._words_of(p, x, y2, "tones", 318)
        for i, (tone, words) in enumerate(TONES.items()):
            bx = x + 40 + i * 66
            c.paint(p, "tone" + tone, bx - 2, y2 + 28, 58, 32, lambda d, t=tone: d.fillPath(self._tone(t), BLACK), INK, 0.5, 80 + i, 5)
            shape(p, INK, (bx + 1, y2 + 64), (bx + 9, y2 + 69), (bx + 1, y2 + 74))
            say(p, bx + 14, y2 + 73.5, words, font(13, MEDIUM))
        self._words_of(p, x, y3, "countdown", 218)
        for i, sign in enumerate("三二一"):
            c.paint(p, "count" + sign, x + 226 + i * 29, y3 + 2, 30, 34, lambda d, s=sign: glyph(d, s, font(25, CARVED), 15, 17), INK, 0.4, 90 + i)

    def _tab(self, p: QPainter, x: float, y: float, words: str, seed: int, on_silk: bool = False, over: bool = False) -> QRectF:
        """A button: a silk ribbon on paper, a paper slip on silk. Its right end is cut like a swallow's tail."""
        f = font(13, MEDIUM)
        w, h = width(words, f) + 34, 26
        path = QPainterPath()
        path.addPolygon(QPolygonF([QPointF(x, y), QPointF(x + w, y), QPointF(x + w - 7, y + h / 2), QPointF(x + w, y + h), QPointF(x, y + h)]))
        path.closeSubpath()
        p.save()
        p.translate(0, 2.0 if over else 1.2)
        p.fillPath(path, QColor(30, 45, 50, 110 if over else 60))
        p.restore()
        p.save()
        p.setClipPath(path, Qt.ClipOperation.IntersectClip)
        self.craft.fill(p, QRectF(x, y, w, h), "paper" if on_silk else "silk", ink.SHEET if on_silk else (196, 198, 180), 1.0 if on_silk else 0.7, seed)
        if over:
            p.fillRect(QRectF(x, y, w, h), QColor(255, 255, 255, 90))
        p.restore()
        p.setPen(QPen(QColor(40, 62, 68, 190 if over else 120), 0.9))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawPath(path)
        say(p, x + 13, y + 17.8, words, f)
        return QRectF(x, y, w, h)

    @staticmethod
    def _prompt(p: QPainter, box: QRectF, english: bool, size: float = 13) -> None:
        """The prompt as the game shows it: white on a dark band that fades out to both sides."""
        g = QLinearGradient(box.x(), 0, box.right(), 0)
        for at, a in ((0, 0), (0.05, 240), (0.95, 240), (1, 0)):
            g.setColorAt(at, QColor(30, 34, 38, a))
        p.fillRect(box, g)
        say(p, box.center().x(), box.center().y() + size * 0.36, "Deflect to avoid the attack!" if english else "注意卸势！", font(size if english else size + 0.5, MEDIUM if english else SERIF), WHITE, "c")

    @staticmethod
    def _call(p: QPainter, cx: float, cy: float, k: float = 1.0) -> None:
        """What the program makes of it."""
        rhombus(p, paint.DANGER, cx, cy - 10 * k, 14 * k)
        say(p, cx, cy - 5.2 * k, "卸", font(13.5 * k, BOLD), WHITE, "c")
        say(p, cx, cy + 21 * k, "卸势", font(14 * k, BOLD), INK, "c")

    def _page_read(self, p: QPainter) -> None:
        x, (y1, y2, y3) = READ, ROWS
        self._heading(p, x, y1, "server")
        for i in range(2):
            self._prompt(p, QRectF(x + 60, y1 + 14 + i * 32, 188, 25), i == 1)
        my = y1 + 42.5
        p.setPen(QPen(INK, 1.1))
        p.setBrush(Qt.BrushStyle.NoBrush)
        for by in (my - 16, my + 16):
            path = QPainterPath(QPointF(x + 249, by))
            path.cubicTo(x + 258, by, x + 252, my, x + 263, my)
            p.drawPath(path)
        self._call(p, x + 284, my)
        self._heading(p, x, y2, "rate")
        for i, n in enumerate(RATES):
            self.craft.paint(p, f"rate{n}", x + 23 + i * 54 - 22, y2 + 34, 44, 20, lambda d, n=n: self._second(d, n, 4, 15, 36, 9), INK, 0.2, 100 + i, 8)
        say(p, x + 302, y2 + 73.5, "次/秒", font(13), SOFT, "r")
        self._words_of(p, x, y3, "screen", 212)
        self._ink_screen(p, x + 224, y3 - 8, 1.0)

    @staticmethod
    def _second(d: QPainter, looks: int, x: float, y: float, long: float, high: float) -> None:
        """One second, and a mark on it for every look at the screen."""
        line(d, BLACK, 0.7 + high * 0.03, (x, y), (x + long, y))
        for i in range(looks):
            d.fillRect(SettingsWindow._mark(i, looks, x, y, long, high), BLACK)

    @staticmethod
    def _mark(i: int, looks: int, x: float, y: float, long: float, high: float) -> QRectF:
        thick = min(1.3 + high * 0.05, long / looks * 0.52)
        return QRectF(x + (i + 0.5) * long / looks - thick / 2, y - high, thick, high)

    def _ink_screen(self, p: QPainter, x: float, y: float, k: float) -> None:
        """The whole screen is read, not only the window in it."""
        def draw(d: QPainter) -> None:
            d.scale(k, k)
            d.setPen(QPen(BLACK, 1.5))
            d.drawRect(QRectF(1, 1, 74, 45))
            line(d, BLACK, 1.5, (38, 46), (38, 54))
            line(d, BLACK, 1.5, (24, 54.5), (52, 54.5))
            d.setPen(QPen(BLACK, 1, Qt.PenStyle.DashLine))
            d.drawRect(QRectF(5, 5, 66, 37))
            d.fillRect(QRectF(20, 13, 36, 21), QColor(0, 0, 0, 70))
            rhombus(d, BLACK, 38, 23.5, 6)
        self.craft.paint(p, f"screen{k}", x, y, 77 * k, 57 * k, draw, INK, 0.2, 95, 8)

    def _ink_scrolls(self, p: QPainter, x: float, y: float, k: float) -> None:
        """This version, and a newer one beside it."""
        def draw(d: QPainter) -> None:
            d.scale(k, k)
            for sx, sy, h, pen in ((4, 11, 34, Qt.PenStyle.SolidLine), (42, 3, 46, Qt.PenStyle.SolidLine)):
                for y_ in (sy, sy + h):
                    d.fillRect(QRectF(sx, y_, 30, 4), BLACK)
                d.setPen(QPen(BLACK, 1.2, pen))
                d.drawRect(QRectF(sx + 3, sy + 4, 24, h - 4))
            for j, w in enumerate((15, 11, 15)):
                d.fillRect(QRectF(11, 22 + j * 7, w, 1.8), QColor(0, 0, 0, 150))
        self.craft.paint(p, f"scrolls{k}", x, y, 77 * k, 57 * k, draw, INK, 0.2, 96, 8)
        say(p, x + 57 * k, y + 33.5 * k, "新", font(15 * k, SERIF), INK, "c")

    # ---- the scroll: silk, the sheets on it, and what is still rolled up -------------------------------

    def _draw_scroll(self, p: QPainter) -> None:
        c, h = self.craft, END - TOP
        c.shadow(p, QRectF(-20, TOP, W + 40, h), 9, 4, 85)
        c.fill(p, QRectF(0, TOP, W + 1, h), "silk", SILK)
        for y, colour in ((TOP + 3.5, QColor(255, 255, 255, 90)), (END - 3.5, QColor(255, 255, 255, 90)), (TOP + 4.5, QColor(40, 60, 62, 60)), (END - 4.5, QColor(40, 60, 62, 60))):
            line(p, colour, 1, (0, y), (W, y))
        c.sheet(p, PIC, 33)
        c.put(p, self._soaked(1.0), PIC.x(), PIC.y())
        c.sheet(p, NOTE, 32)
        c.sheet(p, NAME, 31)
        w = say(p, PIC.x(), 492.5, TELL["reset"][0], font(14.5, SERIF))
        say(p, PIC.x() + w + 12, 492.5, SHORT["reset"], font(13), INK)
        self._tab(p, PIC.right() - width("恢复默认位置", font(13, MEDIUM)) - 34, 475, "恢复默认位置", 15, True)

        def title(d: QPainter) -> None:
            y = 2.0                                     # equal air between the signs, not equal steps
            for sign in BRUSHED[:5]:
                tall = ink.outline(sign, font(42, BRUSH)).boundingRect().height() / ink.FINE
                glyph(d, sign, font(42, BRUSH), 36, y + tall / 2, 0.7)
                y += tall + 5
        c.paint(p, "title", NAME.center().x() - 36, NAME.y() + 13, 72, 250, title, INK, 0.28, 3, 7)
        x, y = NAME.x() + 14, NAME.y()
        say(p, x, y + 226, __version__, font(13, MEDIUM))
        say(p, x + 100, y + 226, "个人自用", font(13), SOFT, "r")
        say(p, x, y + 244, "作者", font(13), SOFT)
        say(p, x + 100, y + 244, __author__, font(13.5, MEDIUM, 0.3), INK, "r")
        say(p, x + 101, y + 273, TELL["updates"][0], font(12.5, SERIF), INK, "r")
        line(p, FAINT, 0.8, (x, y + 287), (x + 100, y + 287))
        say(p, x + 41, y + 313, "显示", font(14.5, SERIF))
        say(p, x + 41, y + 330, "悬浮窗", font(14.5, SERIF))
        tell(p, x, y + 354, SHORT["shown"], font(13), 104, 17)

    def _soaked(self, share: float) -> QPixmap:
        """The picture: ink at first, then the colour soaks in from the fighters outwards."""
        a = self._raw["alive"]
        if share < 1:
            late = np.clip(((1 - (1 - share) ** 1.5) * 1.3 * 255 - np.arange(256)) / (0.3 * 255), 0, 1)
            a = cv2.multiply(a, cv2.LUT(self._raw["soak"], (late * 255).astype(np.uint8)), scale=1 / 255)
        wet = cv2.cvtColor(cv2.LUT(a, np.array([round(255 - 0.62 * v * (255 - v) / 255) for v in range(256)], np.uint8)), cv2.COLOR_GRAY2BGR)
        a = a.astype(np.float32) / 255                  # a wet edge is darker
        return ink.picture(cv2.multiply(cv2.blendLinear(self._raw["still"], self._raw["ink"], a, 1 - a), wet, scale=1 / 255))

    def _draw_roll(self, p: QPainter) -> None:
        w, top, end = 42, TOP - 7, END + 7
        rod = QLinearGradient(6, 0, 30, 0)
        for at, colour in ((0, "#2b211b"), (0.35, "#6b5340"), (0.55, "#8a6d55"), (1, "#2a1f19")):
            rod.setColorAt(at, QColor(colour))
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(rod)
        for y in (top - 13, end - 1):
            p.drawRoundedRect(QRectF(5, y, 26, 14), 2.5, 2.5)
        fall = QLinearGradient(w, 0, w + 26, 0)         # its shadow on the open part
        for i in range(9):
            fall.setColorAt(i / 8, QColor(24, 38, 40, round(120 * math.exp(-i / 8 * 3.7))))
        p.fillRect(QRectF(w, TOP, 26, END - TOP), fall)
        self.craft.fill(p, QRectF(0, top, w, end - top), "silk", SILK, 1.0, 8)
        light = QLinearGradient(0, 0, w, 0)
        for i in range(15):
            bright = 0.60 + 0.52 * math.sin(min(1.0, 0.18 + i / 14 * 0.86) * math.pi) ** 1.3
            light.setColorAt(i / 14, QColor(10, 22, 22, round(255 * (1 - bright))) if bright < 1 else QColor(255, 255, 255, round(600 * (bright - 1))))
        p.fillRect(QRectF(0, top, w, end - top), light)
        for y in (top, end - 2.5):                      # the paper inside the silk shows at both ends
            g = QLinearGradient(0, 0, w, 0)
            for at, colour in ((0, "#9ea6a2"), (0.45, "#f4f5ef"), (1, "#8b9490")):
                g.setColorAt(at, QColor(colour))
            p.fillRect(QRectF(0, y, w, 2.5), g)

    # ---- drawing it all ------------------------------------------------------------------------------

    def _paint(self, p: QPainter, region: QRegion) -> None:
        def hit(box: QRectF) -> bool:
            return region.intersects(self._real(box))

        rolling, edge = "unroll" in self._moves, 0.0
        p.save()
        p.resetTransform()
        for r in region:
            p.drawPixmap(r, self._page if rolling else self._base, r)
        p.restore()
        if hit(STRIP):
            self._paint_strip(p)
            self._paint_marks(p, hit, 0, TOP)
        if rolling:                                     # a hand scroll opens from right to left
            edge = (W - 42) * (1 - ease(self._progress("unroll")))
            p.save()
            p.setClipRect(QRectF(edge + 20, 0, W, H), Qt.ClipOperation.IntersectClip)
            self.craft.put(p, self._scroll, BAND.x(), BAND.y())
        if hit(PIC):
            if "soak" in self._moves:
                self.craft.put(p, self._soaked(self._progress("soak")), PIC.x(), PIC.y())
            self._paint_picture(p, hit)
        if hit(NOTE):
            self._paint_note(p)
        if hit(NAME):
            self._seal(p, NAME.x() + 13, NAME.y() + 258, 20, "updates", 66)
            self._seal(p, NAME.x() + 13, NAME.y() + 300, 32, "shown", 77)
        if self._over == "reset" and hit(QRectF(PIC.x(), 470, PIC.width(), 36)):
            self._tab(p, self._item("reset").box.x(), 475, "恢复默认位置", 15, True, True)
        self._paint_marks(p, hit, TOP, END)
        if rolling:
            p.restore()
            self.craft.put(p, self._roll, edge, BAND.y())
        if hit(QRectF(0, END, W, H - END)):
            self._paint_options(p, hit)
            self._paint_marks(p, hit, END, H)

    def _paint_marks(self, p: QPainter, hit, top: float, bottom: float) -> None:  # noqa: ANN001
        """A faint wash under the pointer, and the frame where the keyboard is. The areas in the picture have their own."""
        for i in self.items:
            if i.name not in (self._over, self._focus) or i.name.startswith("area") or not top <= i.box.center().y() < bottom:
                continue
            if i.name == self._over and i.name not in ("reset", "sounds", "page"):
                p.setPen(Qt.PenStyle.NoPen)
                p.setBrush(QColor(60, 92, 96, 26))
                p.drawRoundedRect(i.box, 3, 3)
            if self._keys and i.name == self._focus:
                ink.frame(p, i.box.adjusted(-1, -1, 1, 1))

    def _paint_strip(self, p: QPainter) -> None:
        (words, kind), (older, newer) = self._words
        y, f = 24.5, font(13)
        rhombus(p, INK if kind == "on" else paint.DANGER if kind == "off" else SOFT, 71, y - 4.6, 5.2)
        if kind != "off":
            rhombus(p, QColor(*reversed(PAGE)), 71, y - 4.6, 1.9 if kind == "on" else 3.6)
        say(p, 84, y, ink.shorten(words, font(13, MEDIUM), self._status_room), font(13, MEDIUM))
        link = QColor(70, 90, 96, 130)
        x, colour = self._item("quit").box.x() + 7, RED if self._sure else INK
        w = say(p, x, y, self._quit_words, f, colour)
        line(p, RED if self._sure else link, 0.9, (x, y + 5), (x + w, y + 5))
        if newer:
            self._tab(p, *self._item("page").box.topLeft().toTuple(), self._ribbon, 14, over=self._over == "page")
        if older:
            say(p, self._older_x, y, ink.shorten(older, font(12), self._older_room), font(12), SOFT)
        for words, x in self._links.values():
            w = say(p, x, y, words, f)
            line(p, link, 0.9, (x, y + 5), (x + w, y + 5))
        p.setPen(QPen(INK, 1.6, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
        for a in (-5.5, 5.5):
            p.drawLine(QPointF(1199 - 5.5, 20 - a), QPointF(1199 + 5.5, 20 + a))

    def _seal(self, p: QPainter, x: float, y: float, size: float, topic: str, seed: int) -> None:
        self.craft.draw_seal(p, x, y, size, bool(self.state[topic]), seed, self._progress(topic))

    def _paint_options(self, p: QPainter, hit) -> None:  # noqa: ANN001
        y1, y2, y3 = ROWS
        for topic, x, y, seed in (("private", LOOK, y3, 61), ("voice", HEAR, y1, 62), ("tones", HEAR, y2, 63), ("countdown", HEAR, y3, 64), ("screen", READ, y3, 65)):
            if hit(QRectF(x - 6, y - 21, 40, 40)):
                p.setOpacity(1.0 if self.board.can(topic) else 0.45)
                self._seal(p, x, y - 15, 28, topic, seed)
                p.setOpacity(1.0)
        for i, (v, words) in enumerate(SIZES.items()):
            cx = LOOK + 26 + i * 62
            self._choice(p, hit, "scale", v, words, cx, y1 + 68.5, QRectF(cx - 27, y1 + 9.5, 54, 43), 5)
        for i, (v, words) in enumerate(WHOSE.items()):
            cx = LOOK + 33 + i * 79
            self._choice(p, hit, "party", v, words, cx, y2 + 68.5, QRectF(cx - 35, y2 + 9.5, 70, 43), 9)
        for i, (v, words) in enumerate(SERVERS.items()):
            self._choice(p, hit, "server", v, words, READ + 28, y1 + 31.5 + i * 32, QRectF(READ + 1, y1 + 13 + i * 32, 54, 27), 13)
        for i, (v, words) in enumerate(SPEAKERS.items()):
            cx = HEAR + 225 + i * 62
            self._choice(p, hit, "speaker", v, words, cx, y1 - 2.5, QRectF(cx - 28, y1 - 19, 56, 25), 21)
        for i, v in enumerate(RATES):
            cx = READ + 23 + i * 54
            self._choice(p, hit, "rate", v, str(v), cx, y2 + 73.5, QRectF(cx - 25, y2 + 27.5, 50, 32), 17)
        if self._over == "sounds" and hit(QRectF(HEAR, y1 + 30, 200, 40)):
            self._tab(p, HEAR, y1 + 37, TELL["sounds"][0], 12, over=True)
        for i, tone in enumerate(TONES):                # a light runs along a tone while it is heard
            if "tone " + tone in self._moves:
                p.save()
                p.translate(HEAR + 38 + i * 66, y2 + 28)
                self._light(p, tone, self._tone(tone), 52)
                p.restore()

    def _light(self, p: QPainter, tone: str, path: QPainterPath, wide: float) -> None:
        heard = path.boundingRect().right()
        p.save()
        p.setClipRect(QRectF(0, -60, heard * self._progress("tone " + tone), 240), Qt.ClipOperation.IntersectClip)
        p.fillPath(path, RED)
        p.restore()

    def _choice(self, p: QPainter, hit, topic: str, value: object, words: str, x: float, y: float, ring: QRectF, seed: int) -> None:  # noqa: ANN001
        if not hit(ring.united(QRectF(x - 35, y - 12, 70, 16)).adjusted(-9, -9, 9, 9)):
            return
        chosen, drawn = self.state[topic] == value, self._progress(topic)
        say(p, x, y, words, font(13, BOLD if chosen else SANS), INK if chosen else SOFT, "c")
        if chosen:
            self.craft.draw_ring(p, ring, seed, 1.0 if drawn >= 1 else max(0.03, ease(drawn)))
        elif drawn < 1 and self._old.get(topic) == value:
            p.setOpacity(1 - drawn)
            self.craft.draw_ring(p, ring, seed)
            p.setOpacity(1.0)

    # ---- the picture of the game -----------------------------------------------------------------------

    def _fight(self, area: str = "") -> Scene:
        scene = self._scene(area)
        scene.ground = self._ground
        if not area:
            scene.party = scene.rows(str(self.state["party"]))
        return scene

    def _draw_areas(self, p: QPainter, hit=None) -> None:  # noqa: ANN001
        """All that is open, as it stands in the game; `p` counts in pixels of the 3840x2160 picture."""
        if self.state["shown"]:
            scene = self._fight()
            for name in AREAS:
                if self._on(name) and (hit is None or hit(self._reach(name, self.boxes[name]))):
                    self._draw_area(p, name, scene, float(self.state["scale"]), self.offsets[name])

    def _paint_picture(self, p: QPainter, hit) -> None:  # noqa: ANN001
        soak = self._progress("soak")
        if soak < 0.7 or "unroll" in self._moves:
            return
        p.save()
        p.setClipRect(PIC, Qt.ClipOperation.IntersectClip)
        p.save()
        p.translate(whole(PIC.x() * self.k) / self.k, whole(PIC.y() * self.k) / self.k)
        p.scale(UNIT, UNIT)
        self._draw_areas(p, hit)
        p.restore()
        p.setOpacity((soak - 0.7) / 0.3)
        if self._dragged or self._unsaved:
            self._paint_guides(p, self._dragged or self._unsaved)
        for name, box in self.boxes.items():
            self._paint_frame(p, name, box)
        for i, (name, (box, _)) in enumerate(self.slips.items()):
            if hit(box.adjusted(-8, -8, 8, 10)):
                topic, on = "health" if name == "party" else name, self._on(name)
                around = QRectF(-8, -8, box.width() + 16, box.height() + 18)

                def draw(q: QPainter, i: int = i, topic: str = topic, on: bool = on, size: QRectF = QRectF(0, 0, box.width(), box.height())) -> None:
                    self.craft.sheet(q, size, 40 + i, SLIP, 1.4)
                    say(q, 32, 18.8, TELL[topic][0], font(13, SERIF), INK if on else SOFT)
                self.craft.put(p, self.craft.keep(("slip", name, on), lambda: self._make(around, draw)), box.x() - 8, box.y() - 8)  # noqa: B023 - used at once
                self._seal(p, box.x() + 5, box.y() + 4, 20, topic, 40 + i)
        if not self.state["shown"]:
            self._paint_hidden(p)
        p.restore()

    def _paint_frame(self, p: QPainter, name: str, b: QRectF) -> None:
        here = f"area {name}"
        p.setBrush(Qt.BrushStyle.NoBrush)
        if not self._on(name):                          # its place is kept
            p.setBrush(QColor(246, 247, 242, 60))
            p.setPen(QPen(QColor(0, 0, 0, 90), 2.4))
            p.drawRect(b)
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.setPen(QPen(QColor(255, 255, 255, 235), 1.2, Qt.PenStyle.DashLine))
            p.drawRect(b)
        if self._keys and self._focus == here:
            ink.frame(p, b.adjusted(-2, -2, 2, 2).intersected(PIC.adjusted(2.5, 2.5, -2.5, -2.5)))
        elif name == self._dragged or self._over == here:
            for colour, thick in ((QColor(0, 0, 0, 150), 3.6), (WHITE, 1.6)):
                p.setPen(QPen(colour, thick, Qt.PenStyle.SolidLine, Qt.PenCapStyle.FlatCap, Qt.PenJoinStyle.MiterJoin))
                p.drawRect(b)
        elif self._on(name):
            corners = QPainterPath()
            for x, sx in ((b.left(), 7), (b.right(), -7)):
                for y, sy in ((b.top(), 7), (b.bottom(), -7)):
                    corners.moveTo(x + sx, y)
                    corners.lineTo(x, y)
                    corners.lineTo(x, y + sy)
            for colour, thick in ((QColor(0, 0, 0, 130), 2.6), (QColor(255, 255, 255, 235), 1.1)):
                p.strokePath(corners, QPen(colour, thick, Qt.PenStyle.SolidLine, Qt.PenCapStyle.FlatCap, Qt.PenJoinStyle.MiterJoin))

    def _paint_hidden(self, p: QPainter) -> None:
        """Nothing is drawn over the game now, so nothing is drawn here."""
        words, f = "悬浮窗现在关着，游戏里什么都不显示", font(13, MEDIUM)
        w = width(words, f) + 28
        taken = [*self.boxes.values(), *(b for b, _ in self.slips.values())]
        spots = [QRectF(PIC.center().x() - w / 2, float(y), w, 30) for y in np.arange(PIC.y() + 110, PIC.bottom() - 34, 8)]
        box = min(spots, key=lambda r: (sum(overlap(r, t) for t in taken), abs(r.center().y() - PIC.center().y())))
        self.craft.sheet(p, box, 48, SLIP, 1.4)
        say(p, box.center().x(), box.y() + 19.8, words, f, INK, "c")

    def _paint_guides(self, p: QPainter, name: str) -> None:
        """The usual place of an area on its way, and the lines it follows."""
        home = on_sheet(box_of(name, float(self.state["scale"]))).adjusted(-3, -3, 3, 3)
        p.setBrush(Qt.BrushStyle.NoBrush)
        for colour, thick, style in ((QColor(0, 0, 0, 120), 2.4, Qt.PenStyle.SolidLine), (WHITE, 1.1, Qt.PenStyle.DashLine)):
            p.setPen(QPen(colour, thick, style))
            if tuple(self.offsets[name]) != (0, 0):
                p.drawRect(home)
            for way, at in self._guides:
                if way == "x":
                    p.drawLine(QPointF(PIC.x() + at * UNIT, PIC.top()), QPointF(PIC.x() + at * UNIT, PIC.bottom()))
                else:
                    p.drawLine(QPointF(PIC.left(), PIC.y() + at * UNIT), QPointF(PIC.right(), PIC.y() + at * UNIT))
        taken = [*(b for b, _ in self.slips.values()), *self.boxes.values()]
        words = QRectF(home.center().x() - 20, home.center().y() - 12, 40, 24)
        if not any(b.intersects(words) for b in taken):
            self.craft.sheet(p, words, 47, SLIP, 1.4)
            say(p, words.center().x(), words.y() + 16.8, "原位", font(13, MEDIUM), INK, "c")

    # ---- the sheet that explains -----------------------------------------------------------------------

    def _retell(self, fade: bool = True) -> None:
        if fade and self.motion and self.isVisible() and self._note is not None:
            self._before = self._make(NOTE, self._paint_note, True)
            self._animate("note", FADE)
        self._live = None
        self._note = self._make(NOTE, self._draw_note, True)
        self._speak()
        self.update(self._real(NOTE))

    def _paint_note(self, p: QPainter) -> None:
        self.craft.put(p, self._note, NOTE.x(), NOTE.y())
        if self._live is not None:
            p.save()
            p.setClipRect(PLATE, Qt.ClipOperation.IntersectClip)
            self._live(p)
            p.restore()
            self._point(p)
        left = 1 - self._progress("note")
        if left > 0 and self._before is not None:
            p.save()
            p.setOpacity(left)
            self.craft.put(p, self._before, NOTE.x(), NOTE.y())
            p.restore()

    def _draw_note(self, p: QPainter) -> None:
        self.craft.put(p, self._base, 0, 0)             # the empty sheet
        item = self._item(self._told)
        head, state, on, text, hint = self._about(item)
        x, room, big, small = NOTE.x() + 18, NOTE.width() - 36, font(19, SERIF), font(13, MEDIUM)
        if item is None:
            say(p, x, NOTE.y() + 36, head, big)
            y = tell(p, x, NOTE.y() + 63, text, font(13.5), room, 21, INK) + 21
            for topic in ("strip", "alert", "health", "next"):
                line(p, FAINT, 0.8, (x, y), (x + room, y))
                say(p, x, y + 25, TELL[topic][0], font(14.5, SERIF))
                say(p, x, y + 45, SHORT[topic], font(13), SOFT)
                self._map(p, x + room - 36, y + 9, "party" if topic == "health" else topic)
                y += 61
            return
        self._picture(p, item)
        y = NOTE.y() + 222
        w = say(p, x, y, head, big)
        if state and w + width(state, small) + 10 > room:
            y += 23                                     # a long name: the state stands under it
            say(p, x, y, state, small, RED if on else SOFT)
            y += 26
        else:
            say(p, x + room, y, state, small, RED if on else SOFT, "r")
            y += 29
        f, more = font(14), len(ink.lines(text, font(14), room)) - 1
        y = tell(p, x, y, text, f, room, min(22, (NOTE.bottom() - 42 - y) / max(1, more)), INK)           # a longer text stands closer
        say(p, x, y + 28, hint, font(13), RED if self._sure and item.name == "quit" else SOFT)

    @staticmethod
    def _map(p: QPainter, x: float, y: float, area: str) -> None:
        """Here it is on the screen."""
        k, a = 36 / 3840, box_of(area, 1.0)
        p.setPen(QPen(SOFT, 0.9))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawRect(QRectF(x, y, 36, 20.25))
        p.fillRect(QRectF(x + a.x() * k, y + a.y() * k, a.width() * k, a.height() * k).adjusted(-0.4, -0.4, 0.4, 0.4), INK)

    def _point(self, p: QPainter) -> None:
        """Lines from two things in the picture to the words under it."""
        item = self._item(self._told)
        if item is None or not item.name.startswith("area"):
            return
        (cx, cy), zoom, marks = DETAIL[item.value]
        for _, way in marks:
            points = [(PLATE.center().x() + (x - cx) * zoom, PLATE.center().y() + (y - cy) * zoom) for x, y in way]
            points.append((points[-1][0], PLATE.bottom()))
            line(p, QColor(0, 0, 0, 120), 3, *points)
            line(p, WHITE, 1.4, *points)

    def _under_plate(self, p: QPainter, words: str, x: float) -> None:
        w = width(words, font(13, MEDIUM))
        say(p, min(max(x - w / 2, NOTE.x() + 9), NOTE.right() - 9 - w), PLATE.bottom() + 20.5, words, font(13, MEDIUM))

    def _picture(self, p: QPainter, item: Item) -> None:
        """The upper part of the explanation: a piece of the game with the real panels, or a drawing."""
        if item.name.startswith("area"):
            area = item.value
            (cx, cy), zoom, marks = DETAIL[area]
            (ax, ay, _, _), _ = AREAS[area]
            self._view(p, ax + cx, ay + cy, zoom, lambda q: self._draw_area(q, area, self._fight(area), 1.0))
            for words, way in marks:
                x = PLATE.center().x() + (way[-1][0] - cx) * zoom
                line(p, INK, 1.3, (x, PLATE.bottom()), (x, PLATE.bottom() + 7))
                self._under_plate(p, words, x)
        else:
            getattr(self, f"_picture_{item.topic}")(p, item)

    def _view(self, p: QPainter, x: float, y: float, zoom: float, live: Callable[[QPainter], None] | None = None) -> None:
        """A piece of the game on the plate, with this spot in its middle; `live` is drawn over it again and again."""
        left, top = x - PLATE.width() / 2 / zoom, y - PLATE.height() / 2 / zoom
        self.craft.put(p, self._cut(PLATE, left, top, zoom), PLATE.x(), PLATE.y())
        if live is None:
            return

        def draw(q: QPainter) -> None:
            q.translate(PLATE.x() - left * zoom, PLATE.y() - top * zoom)
            q.scale(zoom, zoom)
            live(q)
        self._live = draw

    def _picture_shown(self, p: QPainter, _item: Item) -> None:
        self._view(p, 1920, 1040, PLATE.width() / 2560, self._draw_areas)

    def _picture_scale(self, p: QPainter, item: Item) -> None:
        self._view(p, 1920, 1560, PLATE.width() / 1660, lambda q: self._draw_area(q, "strip", self._fight(), float(item.value)))
        self._under_plate(p, SIZES[float(item.value)], PLATE.center().x())

    def _picture_party(self, p: QPainter, item: Item) -> None:
        """The list as it will be. "auto" means one of two, so there are two."""
        zoom, (ax, ay, aw, ah), who = 0.36, paint.PARTY, item.value
        lists = [("治疗", "all", 0.27), ("其他职业", "me", 0.74)] if who == "auto" else [(WHOSE[who], who, 0.5)]

        def draw(q: QPainter) -> None:
            for _, rows, at in lists:
                scene = self._fight("party")
                scene.party = scene.rows(rows)
                q.save()
                q.translate(ax + (at - 0.5) * PLATE.width() / zoom, ay)
                paint.party(q, scene)
                q.restore()
        self._view(p, ax + aw / 2, ay + ah / 2, zoom, draw if who != "off" else None)
        if who == "off":
            box = QRectF(0, 0, aw * zoom, ah * zoom)
            box.moveCenter(PLATE.center())
            p.setBrush(QColor(246, 247, 242, 60))
            p.setPen(QPen(QColor(255, 255, 255, 235), 1.2, Qt.PenStyle.DashLine))
            p.drawRect(box)
        for words, _, at in lists:
            self._under_plate(p, words, PLATE.x() + PLATE.width() * at)

    def _picture_private(self, p: QPainter, _item: Item) -> None:
        self._split(p, PLATE)
        for i, words in enumerate(("你看到的", "录下来的")):
            self._under_plate(p, words, PLATE.x() + PLATE.width() * (0.25 + 0.5 * i))

    def _picture_film(self, p: QPainter, _item: Item) -> None:
        self._view(p, 1920, 900, PLATE.width() / 2000)
        x, y = PLATE.center().x(), PLATE.center().y()
        p.setPen(QPen(WHITE, 2))
        p.setBrush(QColor(0, 0, 0, 130))
        p.drawEllipse(PLATE.center(), 27, 27)
        shape(p, WHITE, (x - 8, y - 13), (x + 15, y), (x - 8, y + 13))

    # drawings in ink, for what cannot be seen in the game: on the upper part of the sheet, 250 x 180, counted from its corner

    def _ink(self, p: QPainter, key: str, draw: Callable[[QPainter], None], dry: float = 0.3) -> None:
        self.craft.paint(p, key, NOTE.x(), NOTE.y(), NOTE.width(), 180, draw, INK, dry, 7, 7)

    def _label(self, p: QPainter, x: float, y: float, words: str, align: str = "c") -> None:
        say(p, NOTE.x() + x, NOTE.y() + y, words, font(13), SOFT, align)

    def _picture_voice(self, p: QPainter, _item: Item) -> None:
        def draw(d: QPainter) -> None:
            for i, sign in enumerate("卸势"):
                glyph(d, sign, font(66, CARVED), 66 + i * 66, 96)
            for r, a in ((26, 255), (40, 190), (54, 120)):
                d.setPen(QPen(QColor(0, 0, 0, a), 3.2, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
                d.drawArc(QRectF(166 - r, 96 - r, 2 * r, 2 * r), -42 * 16, 84 * 16)
        self._ink(p, "voice", draw)

    _picture_speaker = _picture_voice

    def _picture_tones(self, p: QPainter, item: Item) -> None:
        """One of them large; for the switch itself the order: first the tone, then the words."""
        if tone := item.value:
            large = self._tone(tone, 300, 92, 58)
            large.translate(20, 0)
            self._ink(p, "large" + tone, lambda d: d.fillPath(large, BLACK), 0.45)
            say(p, NOTE.right() - 18, NOTE.y() + 36, TONES[tone], font(19, SERIF), INK, "r")

            def light(q: QPainter) -> None:
                if "tone " + tone in self._moves:
                    q.translate(NOTE.topLeft())
                    self._light(q, tone, large, 300)
            self._live = light
            return

        def draw(d: QPainter) -> None:
            first = self._tone("danger", 150, 88, 36)
            first.translate(22, 0)
            d.fillPath(first, BLACK)
            for i, sign in enumerate("卸势"):
                glyph(d, sign, font(48, CARVED), 145 + i * 50, 88)
            line(d, QColor(0, 0, 0, 150), 1.4, (24, 138), (222, 138))
            for x in (24, 120):
                d.fillRect(QRectF(x, 133, 1.4, 11), BLACK)
        self._ink(p, "order", draw, 0.35)
        self._label(p, 24, 161, "先响一声", "l")
        self._label(p, 120, 161, "再喊口令", "l")

    def _picture_countdown(self, p: QPainter, _item: Item) -> None:
        def draw(d: QPainter) -> None:
            for i, sign in enumerate("三二一"):
                glyph(d, sign, font(46, CARVED), 42 + i * 54, 82)
            for i in range(4):
                d.fillRect(QRectF(41.3 + i * 54, 127, 1.4, 11), BLACK)
            line(d, QColor(0, 0, 0, 150), 1.4, (24, 132.5), (226, 132.5))
        self._ink(p, "three", draw, 0.35)
        x, y = NOTE.x() + 204, NOTE.y() + 82
        rhombus(p, paint.DANGER, x, y, 22)
        say(p, x, y + 7.5, "卸", font(21, BOLD), WHITE, "c")
        for i, words in enumerate(("3 秒", "2 秒", "1 秒", "出手")):
            self._label(p, 42 + i * 54, 156, words)

    def _files(self, p: QPainter, names: tuple[str, ...]) -> None:
        """A folder, and what is in it."""
        def draw(d: QPainter) -> None:
            x, y, w, h = 46, 34, 158, 122
            path = QPainterPath()
            path.addPolygon(QPolygonF([QPointF(*q) for q in ((x, y), (x + w * 0.34, y), (x + w * 0.42, y + 15), (x + w, y + 15), (x + w, y + h), (x, y + h))]))
            path.closeSubpath()
            d.setPen(QPen(BLACK, 2.2))
            d.setBrush(QColor(0, 0, 0, 24))
            d.drawPath(path)
        self._ink(p, "folder", draw, 0.25)
        for i, words in enumerate(names):
            box = QRectF(NOTE.x() + 64, NOTE.y() + 61 + i * 29, 122, 23)
            self.craft.sheet(p, box, 70 + i, SLIP)
            say(p, box.x() + 10, box.y() + 16.2, words, font(13, MEDIUM))

    def _picture_sounds(self, p: QPainter, _item: Item) -> None:
        self._files(p, ("致命.wav", "三.mp3", "卸势.ogg"))

    def _picture_data(self, p: QPainter, _item: Item) -> None:
        self._files(p, ("日志", "设置", "保存的画面"))

    def _picture_server(self, p: QPainter, item: Item) -> None:
        self._prompt(p, QRectF(NOTE.x() + 14, NOTE.y() + 32, 222, 34), item.value == "global", 14)
        x, y = NOTE.x() + 125, NOTE.y()
        line(p, INK, 1.3, (x, y + 75), (x, y + 91))
        shape(p, INK, (x - 4.5, y + 90), (x + 4.5, y + 90), (x, y + 97))
        self._call(p, x, y + 136, 1.5)

    def _picture_rate(self, p: QPainter, item: Item) -> None:
        """One second, large; every look at the screen lights up when it is due."""
        n, x, y, long, high = int(item.value), 20.0, 104.0, 210.0, 46.0
        self._ink(p, f"second{n}", lambda d: self._second(d, n, x, y, long, high), 0.35)
        for at in (x, x + long):
            line(p, SOFT, 1.2, (NOTE.x() + at, NOTE.y() + y + 9), (NOTE.x() + at, NOTE.y() + y + 19))
        line(p, SOFT, 1.2, (NOTE.x() + x, NOTE.y() + y + 14), (NOTE.x() + x + long, NOTE.y() + y + 14))
        self._label(p, x + long / 2, y + 36, f"1 秒里看 {n} 次")
        if not self.motion:
            return
        began = time.monotonic()

        def light(q: QPainter) -> None:
            now = (time.monotonic() - began) % 1.0 * n
            for i in range(n):
                since = (now - i - 0.5) % n / n         # in seconds; the marks stand in the middle of their share
                if since < 0.22:
                    colour = QColor(RED)
                    colour.setAlphaF(1 - since / 0.22)
                    q.fillRect(self._mark(i, n, NOTE.x() + x, NOTE.y() + y, long, high), colour)
        self._live = light

    def _picture_screen(self, p: QPainter, _item: Item) -> None:
        self._ink_screen(p, NOTE.x() + 52, NOTE.y() + 42, 1.9)

    def _picture_updates(self, p: QPainter, _item: Item) -> None:
        self._ink_scrolls(p, NOTE.x() + 52, NOTE.y() + 42, 1.9)

    _picture_page = _picture_updates

    def _picture_reset(self, p: QPainter, _item: Item) -> None:
        """An area on its way, and the place it came from."""
        def draw(d: QPainter) -> None:
            d.setPen(QPen(BLACK, 2))
            d.drawRect(QRectF(25, 36, 200, 112.5))
            d.setPen(QPen(BLACK, 1.4, Qt.PenStyle.DashLine))
            d.drawRect(QRectF(97, 114, 56, 18))
            d.fillRect(QRectF(150, 62, 56, 18), BLACK)
            way = QPainterPath(QPointF(125, 109))
            way.quadTo(126, 80, 139, 73.5)
            d.setPen(QPen(BLACK, 1.6))
            d.drawPath(way)
            shape(d, BLACK, (146, 71), (137, 69.5), (140.5, 78))
        self._ink(p, "reset", draw, 0.25)

    def _picture_save(self, p: QPainter, _item: Item) -> None:
        """Half a minute of film."""
        for i in range(3):
            box = QRectF(NOTE.x() + 24 + i * 68, NOTE.y() + 62, 67, 50)
            self.craft.put(p, self._cut(box, 1250 + i * 60, 500 + i * 30, 67 / 1250), box.x(), box.y())

        def draw(d: QPainter) -> None:
            d.fillRect(QRectF(18, 46, 214, 82), BLACK)
            d.setCompositionMode(QPainter.CompositionMode.CompositionMode_Clear)
            for i in range(14):
                for y in (51, 117):
                    d.fillRect(QRectF(24 + i * 15, y, 7, 6), BLACK)
            for i in range(3):
                d.fillRect(QRectF(25 + i * 68, 63, 64, 48), BLACK)
        self._ink(p, "film", draw, 0.15)
        self._label(p, 232, 150, "最近 30 秒", "r")

    def _picture_quit(self, p: QPainter, _item: Item) -> None:
        def draw(d: QPainter) -> None:
            d.setPen(QPen(BLACK, 6.5, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
            d.drawArc(QRectF(87, 58, 76, 76), 125 * 16, 290 * 16)
            d.drawLine(QPointF(125, 44), QPointF(125, 88))
        self._ink(p, "quit", draw, 0.5)

    def _picture_close(self, p: QPainter, _item: Item) -> None:
        """The corner of the screen with the program's icon."""
        def draw(d: QPainter) -> None:
            line(d, BLACK, 2.2, (226, 34), (226, 146), (20, 146))
            line(d, BLACK, 1.4, (20, 112), (226, 112))
            d.setPen(QPen(BLACK, 1.4))
            for x in (98, 174, 198):
                d.drawRect(QRectF(x, 123, 12, 12))
            rhombus(d, BLACK, 142, 129, 12)
            line(d, BLACK, 1.5, (142, 82), (142, 97))
            shape(d, BLACK, (137, 96), (147, 96), (142, 104))
        self._ink(p, "tray", draw, 0.25)
        self._label(p, 142, 72, "点它，窗口就回来")
