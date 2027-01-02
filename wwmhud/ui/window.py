"""What the two looks of the settings window have in common: all that can be set and what there is to say about it, the program behind it
(only known as a Board), scaling, pointer, keyboard, time. battlefield.py and scroll.py say where everything stands and how it is drawn.
All measures are logical pixels; one painter scales them.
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

import numpy as np
from PySide6.QtCore import QEvent, QPointF, QRect, QRectF, QSize, Qt, QTimer
from PySide6.QtGui import QAccessible, QAccessibleEvent, QColor, QCursor, QGuiApplication, QIcon, QPainter, QPixmap, QRegion
from PySide6.QtWidgets import QWidget

from .. import __version__
from ..tracker import Scene
from ..voice import file_name
from . import ink, paint
from .demo import Demo
from .ink import diamond, whole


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

NAME = "燕云悬浮窗"
TITLE = f"{NAME} 设置"

# what it is called, and all there is to say about it
TELL = {
    "": ("指到哪里，这里就讲哪里", "中间就是打起来的样子。点一个区，关掉或打开它。\n按住一个区可以拖走，拖回原位附近会自动吸回去。"),
    "strip": ("技能区", "两把武器的 Q、E、奇术和 buff 都排在角色脚下，亮着就是能按，数字是还要几秒，不用再看右下角。关掉后这部分不再识别，省 CPU。"),
    "alert": ("Boss 提示区", "盖在游戏原来的提示上，用更短的话告诉你做什么、还剩几秒。红色菱形要马上反应，黄色圆形是要去做的事。几乎所有语音也靠它，关掉就基本没声音了。"),
    "health": ("小队血量", "谁血少、谁被点名、谁倒了，一眼看到。血少了变黄，快没了变红；被点名的整行加红框；没事的人变淡。"),
    "next": ("后续技能区", "认得 18 个首领的出招顺序，跟着这场的打法随时调整，提前告诉你接下来三招。绿色十字是全队会掉血，准备抬。没收录的首领不显示。"),
    "shown": ("显示悬浮窗", "总开关。关掉后画面上什么都不显示，识别和语音照常；再点一次就回来。重开程序时总是开着的。"),
    "scale": ("大小", "四个区一起放大或缩小，中间马上看到。游戏窗口多大都没关系，悬浮窗会跟着它走。"),
    "party": ("小队血量看谁", "自动：治疗看全队，其他职业只看自己。想一直看全队就选「全队」。选「不显示」和关掉小队血量是一回事。"),
    "private": ("录屏和截图时隐藏", "直播、录像和截图里看不到悬浮窗，你自己照常看得到。想把效果录给别人看，就关掉它。"),
    "voice": ("语音", "用中文喊口令，例如「卸势」「躲开」「抬血」。重要的会打断不重要的，晚了就不喊。游戏不在最前面时不出声。"),
    "speaker": ("音声", "谁来喊口令。标准是程序自带的声音，HOHO 是作者本人的声音。点一下就换，马上念一句给你听。你放进音效文件夹的，始终优先。"),
    "tones": ("口令前的警告音", "先响一声再喊，听声音就知道多严重。致命是躲不掉就团灭的，危险是要卸、要躲、要跳的，点名是点到你了，提示是其他要做的事。四个小图，点一下就能试听。"),
    "countdown": ("3、2、1 倒数", "已知招的最后三秒报数，跟着数就能卡准时间。关掉后，最后 1 秒还会嘀一声。"),
    "sounds": ("换成自己的音效", "打开音效文件夹，里面有说明。把音频放进去，文件名照说明写，重开程序生效。wav、mp3、ogg、m4a 都行。"),
    "server": ("服务器", "国际服的提示是英文，选了它程序就按英文来认，口令和语音还是中文。选错了会认不出首领的招，技能和血条不受影响。"),
    "rate": ("识别频率", "默认每秒 30 次，提示最快。电脑吃力就往下调：15 次和 10 次几乎感觉不到差别；5 次提示大约晚 0.2 秒；2 次最省，常常晚半秒，快招可能漏掉。倒计时的数字照样走得平滑。"),
    "screen": ("识别整个屏幕", "平时不用开。想放一段录像试效果，或者抓不到游戏窗口时再开；开着的时候别让其他窗口盖住游戏。"),
    "updates": ("启动时查新版", "启动后去 GitHub 看一眼有没有新版，有就提示，点一下打开下载页。只看版本号，不会自动下载。"),
    "reset": ("恢复默认位置", "四个区都回到原来的地方。想自己摆，就在中间按住一个区拖走，游戏里的位置跟着变；拖的时候能看到整个屏幕，好避开游戏自己的界面。"),
    "save": ("保存刚才的画面", "把最近半分钟的画面和识别结果存进数据文件夹，反馈问题时用得上。"),
    "data": ("打开数据文件夹", "日志、设置和保存的画面都在这里。"),
    "film": ("看介绍视频", "在浏览器里打开 B 站上的介绍视频。"),
    "look": ("深色和浅色", "同一套设置，两种样子：深色是战场，浅色是画卷。点一下当场换，下次打开还是你选的那种。"),
    "page": ("有新版", "点一下，在浏览器里打开下载页。程序不会自己下载，也不会自己换。"),
    "quit": ("退出程序", "悬浮窗和语音一起关掉。只想收起这个窗口，点右上角的叉就行。"),
    "close": ("收起这个窗口", "只关这个窗口，悬浮窗和语音照常。要再打开，点一下托盘里的菱形图标。"),
}
TOO_OLD = "这台 Windows 太旧，做不到，要 Windows 10 2004 以上。"
SIZES = {0.7: "70%", 0.85: "85%", 1.0: "100%", 1.25: "125%", 1.5: "150%"}
WHOSE = {"auto": "自动", "all": "全队", "me": "只看自己", "off": "不显示"}
SERVERS = {"cn": "国服", "global": "国际服"}
SPEAKERS = {"standard": "标准", "hoho": "HOHO"}
TONES = {"deadly": "致命", "danger": "危险", "mark": "点名", "notice": "提示"}
RATES = {n: f"每秒 {n} 次" for n in (30, 15, 10, 5, 2)}
LOOKS = {"dark": "深色", "light": "浅色"}
CHOICES = {"scale": SIZES, "party": WHOSE, "server": SERVERS, "speaker": SPEAKERS, "rate": RATES}
NUMBERS = {"scale": lambda v: f"{round(v * 100)}%", "rate": lambda v: f"每秒 {v:g} 次"}         # the settings file may hold another one
SWITCHES = ("shown", "private", "voice", "tones", "countdown", "screen", "updates")

AREAS = {"alert": (paint.ALERT, paint.alert), "party": (paint.PARTY, paint.party), "next": (paint.NEXT, paint.coming), "strip": (paint.STRIP, paint.strip)}
NEAR = 40                                               # dropped this close to its usual place, an area goes back there
ALIGN = 16                                              # and this close to a guide line it follows the line
STEP, LEAP = 40, 200                                    # one press of an arrow key, and with Shift

FADE = 0.14                                             # one explanation gives way to the next
AGAIN = 0.5                                             # the second half of a double click does not change the look back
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
    """What both looks of the settings window have in common."""

    WIDE, HIGH = 1240, 830
    SCREEN = QRectF(0, 0, 1240, 697.5)                  # where the picture of the game is
    LOOK = ""                                           # which one it is, a key of LOOKS
    DRESSES: dict[str, type[Window]] = {}               # the class of each look; settings.py knows them
    TELL = TELL
    OPENING: dict[str, tuple[float, float]] = {}        # what moves when it opens: when that begins and how long it takes
    PRESS, STROKE = 0.18, 0.18                          # a switch changes, another one of several is chosen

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
        self._hand = QPointF()                          # where the pointer was when a key was pressed
        self._told = ""                                 # what is being explained
        self._moves: dict[str, tuple[float, float]] = {}        # what is being animated: when it began, how long it takes
        self._old: dict[str, object] = {}               # what stood there before
        self._pointing = True                           # the pointer has been moved since
        self._held: Item | None = None                  # the button is down on it
        self._grab: QPointF | None = None               # the window is being moved, by this spot
        self._from = QPointF(), (0.0, 0.0)              # where the pointer and the area were when it was taken
        self._dragged: str | None = None
        self._guides: list[tuple[str, float]] = []      # lines the dragged area follows, on the 3840x2160 picture
        self._home = False                              # let go now, it goes back to its usual place
        self._unsaved: str | None = None                # an area is being moved with a key that is still down
        self._sure = 0.0                                # when "quit" was clicked for the first time
        self._began = 0.0
        self._dressed = 0.0                             # when the look was changed
        self._asked = 0.0
        self.timer = QTimer(self)
        self.timer.setTimerType(Qt.TimerType.PreciseTimer)
        self.timer.timeout.connect(self.tick)
        self.levels: dict[str, np.ndarray] = {}         # how loud the warning tones are, moment by moment
        self._own = {*vars(self), "_own"}               # all the rest belongs to the look
        self._dress()

    # ---- what a look has to bring ------------------------------------------------------------------

    def _dress(self) -> None:
        """Set all that only this look knows."""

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
        self._change(self._wanted())
        self.prepare(self.factor_for(screen.logicalDotsPerInch(), free.size()))
        self.move(free.x() + (free.width() - self.width()) // 2, free.y() + (free.height() - self.height()) // 2)
        self._moves = self._entrance()
        self.setWindowIcon(self.icon())
        self.show()
        self.raise_()
        self.activateWindow()

    def _entrance(self) -> dict[str, tuple[float, float]]:
        now = time.monotonic()
        return {what: (now + begins, long) for what, (begins, long) in self.OPENING.items()} if self.motion else {}

    def _wanted(self) -> str:
        """The look that is set; the one it has if the program knows of none."""
        look = self.board.get("look")
        return look if look in self.DRESSES else self.LOOK

    def _change(self, look: str) -> None:
        """The same window in another dress: what it knows, where it is and what is open stays. The looks override nothing of Qt."""
        if look == self.LOOK:
            return
        self._drop_pictures()
        self._moves.clear()
        self._old.clear()
        for name in vars(self).keys() - self._own:
            delattr(self, name)
        self.__class__ = self.DRESSES[look]
        self._dress()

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
        if self._wanted() != self.LOOK:
            self._change(self._wanted())
            self.prepare(self.k)
            self._dressed = time.monotonic()
            here = None if self._over is None else self._under(QPointF(self.mapFromGlobal(QCursor.pos())) / self.k)
            self._over = here.name if here else None    # something else may stand there now
            self.setCursor(Qt.CursorShape.PointingHandCursor if here else Qt.CursorShape.ArrowCursor)
            if self.isVisible():
                self._moves = self._entrance()
                self._pace()
            self.update()
            return
        old = self.state
        self._ask()
        for name, value in self.state.items():
            if old.get(name) != value:
                self._animate(name, self.STROKE if name in CHOICES else self.PRESS, old.get(name))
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
        if any([self._moves.pop(what, None) for what in self.OPENING]):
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
            dirty += self._where("quit")                 # the longer words that stood there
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
            return self.TELL[""][0], "", False, self.TELL[""][1], ""
        topic, state = item.topic, self.state
        head, text = self.TELL[topic]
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
        if topic == "look":
            other = next(words for look, words in LOOKS.items() if look != self.LOOK)
            return head, f"现在是{LOOKS[self.LOOK]}", True, text, f"点一下换成{other}"
        if topic == "reset":
            moved = sum(tuple(o) != (0, 0) for o in self.offsets.values())
            return head, f"挪动过 {moved} 个区" if moved else "都在原位", False, text, "点一下，全部回到原位" if moved else "现在不用恢复"
        if topic == "page":
            return head, self._words[1][1], False, text, f"现在用的是 {__version__}"
        hints = {"sounds": "点一下打开文件夹", "save": "点一下保存", "data": "点一下打开", "film": "点一下打开浏览器", "close": "点一下收起，按 Esc 也行"}
        return head, "", False, text, hints.get(topic) or ("再点一次就退出" if self._sure else "要点两下，免得点错")

    def _speak(self) -> None:
        """The same for somebody who has it read out."""
        item = self._item(self._told)
        head, state, _, text, hint = self._about(item)
        mine = next((words for v, words in {**CHOICES, "tone": TONES}.get(self._told.partition(" ")[0], {}).items() if str(v) == item.value), "") if item else ""
        name, more = "，".join(x for x in (head, mine, state) if x), text + hint
        if (name, more) != (self.accessibleName(), self.accessibleDescription()):
            self.setAccessibleName(name)
            self.setAccessibleDescription(more)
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
        self._pointing = self._pointing or (e.globalPosition() - self._hand).manhattanLength() > 3
        if self._held is None:
            self._hover(self._under(spot))
            return
        if not self._held.name.startswith("area"):
            return
        start, offset = self._from
        way = spot - start
        first = self._dragged is None
        if first:
            if math.hypot(way.x(), way.y()) < 4:
                return
            self._dragged = self._held.value
            self.setCursor(Qt.CursorShape.SizeAllCursor)
        unit = self.SCREEN.width() / 3840
        self._carry(self._dragged, offset[0] + way.x() / unit, offset[1] + way.y() / unit)
        if first:
            self._retell(False)                         # letting go does something else now than a click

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
        self._hover(item)                               # a finger does not hover first
        if item is None:
            self._grab = e.position()
            return
        self._focus, self._held = item.name, item
        self._touch(item.name)
        if item.name.startswith("area"):
            self._from = self._at(e), self.offsets[item.value]

    def mouseReleaseEvent(self, e) -> None:  # noqa: ANN001, N802
        if e.button() != Qt.MouseButton.LeftButton or self.k == 0:
            return
        held, dragged = self._held, self._dragged
        self._let_go()
        self._touch(held.name if held else None)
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
        self._hand, self._pointing = QPointF(QCursor.pos()), False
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
        elif first == "look":
            if time.monotonic() - self._dressed > AGAIN:
                self._set("look", next(look for look in LOOKS if look != self.LOOK))
        elif first == "close":
            self.close()
        else:
            self.board.do(first)
        if (first == "quit" or sure or first not in (*CHOICES, *SWITCHES, "area", "tone")) and self.k:
            self.refresh()

    # ---- another screen ----------------------------------------------------------------------------

    def _fit(self) -> bool:
        """The size belongs to the screen the window is on. True if it has changed."""
        screen = self._grab is not None and QGuiApplication.screenAt(QCursor.pos()) or self.screen()      # on its way to another one the pointer decides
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
