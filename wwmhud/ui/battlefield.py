"""The dark look of the settings window: the battlefield. It shows the whole screen of the game, and in it the real panels fight a made-up
boss; they are switched and dragged right there. Around it stand the settings, as tiles like the skills of the game. At the foot, one stroke
of a brush explains whatever the pointer or the keyboard is on.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass

import cv2
import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QPainter, QPen, QPixmap, QRegion

from .. import __author__, __version__
from ..tracker import Scene
from . import ink, paint
from .ink import BOLD, BRUSH, CREAM, DIM, GOLD, GREEN, INK, MEDIUM, NIGHT, PALE, RED, SANS, SERIF, WHITE, font, line, overlap, rhombus, say, shape, tell, whole, width
from .window import AREAS, CHOICES, FADE, FIRST, NAME, NEAR, RATES, SERVERS, SIZES, SPEAKERS, SWITCHES, TELL, TONES, WHOSE, Item, Window, box_of, ease

W, H, MIDDLE = Window.WIDE, Window.HIGH, Window.WIDE / 2
SCREEN = Window.SCREEN
UNDER = 0.2                                             # so much of an area lies under the settings, or of a setting over it: it is not to be seen there
LIFT = 0.18                                             # the settings step back, or return
UNIT = W / 3840                                         # from the 3840x2160 picture to the window
HEAD = QRectF(300, 0, 540, 97.5)                          # the name, the status, and news
NOTE = QRectF(308, 688, 632, 130)                       # the stroke on which everything is explained


@dataclass(frozen=True)
class Place:
    """A tile or a round button, and the words beside it: to its right if they stand at the left edge of the window, else to its left."""

    picture: str
    x: float
    y: float
    r: float
    lines: tuple[str, ...]
    words: float                                        # where they begin or end
    base: float                                         # the name stands so much above the middle


SWITCH = {
    "shown": Place("overlay", 78, 86, 46, ("总开关。关掉后画面上", "什么都不显示，语音照常。"), 140, 14),
    "voice": Place("call", 78, 212, 33, ("用中文喊口令，选谁来喊",), 126, 22),
    "tones": Place("bell", 78, 316, 33, ("先响再喊，点圆钮试听",), 126, 26),
    "countdown": Place("falling", 78, 418, 33, ("已知招的最后三秒报数",), 126, 4),
    "private": Place("veil", 1178, 580, 33, ("录像和直播里看不到，", "你自己照常看得到。"), 1130, 12),
    "screen": Place("screen", 1178, 668, 33, ("平时不用开，抓不到", "游戏窗口时再开。"), 1130, 12),
    "updates": Place("bird", 1178, 756, 33, ("有新版就提示，", "不会自动下载。"), 1130, 12),
}
ONCE = {"sounds": Place("note", 78, 502, 21, ("放进文件夹，重开生效",), 112, 4), "reset": Place("home", 1191, 378, 21, ("四个区都回原位",), 1158, 4)}
TOP = {"quit": ("door", 348, "退出程序"), "save": ("camera", 914, "保存画面"), "data": ("folder", 990, "数据文件夹"), "film": ("film", 1066, "介绍视频")}
TAIJI = 1142                                            # where the light look has it too: a second click there must not hit something else
WHO = {"standard": ("woman", 144), "hoho": ("man", 226)}
WHOSE_LOOK = {"auto": ("auto", 963), "all": ("everyone", 1036), "me": ("alone", 1109), "off": ("nobody", 1182)}
SIZE_X = (1002, 1041, 1085, 1134, 1189)
RATE_X = (1000, 1047.5, 1095, 1142.5, 1190)
BOTH = QRectF(126, 657, 168, 31)                        # either prompt makes the same call
SERVER_LOOK = {"cn": ("tower", 618, "注意卸势！", 16), "global": ("ship", 726, "Deflect to avoid the attack!", 13)}
TONE_LOOK = {"deadly": RED, "danger": RED, "mark": QColor("#f0e442"), "notice": CREAM}
HEADINGS = {"server": ("l", 32, 566, "选错了会认不出首领的招"), "scale": ("r", 1214, 114, "四个区一起放大或缩小"), "party": ("r", 1214, 234, "自动：治疗看全队，其他只看自己"),
            "rate": ("r", 1214, 446, "每秒看几次，越低越省电脑")}
# beside the name of an area
SHORT = {"strip": "脚下的技能、冷却和 buff", "alert": "该卸、该躲、该跳，写在首领头上", "health": "队友血条放到视线边上", "next": "首领下一招是什么、还有几秒"}
OTHER = "浅色"                                          # the button that changes the look says what it changes to
CHOOSE = 16.5                                           # size of the names
RUST, BROWN = QColor("#9c2c12"), QColor("#453c2b")      # on paper: what is on, and what a click does
# where the tag of an area stands if there is room, and where else it may
SPOTS = {"alert": (("below", "c"), ("above", "c")), "strip": (("below", "c"), ("above", "c")), "party": (("below", "l"), ("above", "l"), ("left", "t"), ("right", "t")),
         "next": (("below", "r"), ("above", "r"), ("right", "t"), ("left", "t"))}


def on_screen(b: QRectF) -> QRectF:
    """From the 3840x2160 picture to the window."""
    return QRectF(b.x() * UNIT, b.y() * UNIT, b.width() * UNIT, b.height() * UNIT)


def place_tags(boxes: dict[str, QRectF], sizes: dict[str, tuple[float, float]], walls: list[QRectF], before: dict[str, tuple] | None = None) -> dict[str, tuple[QRectF, tuple]]:
    """Every area has a tag with its name, close to it, but never over an area, another tag or a setting (`walls`), and never outside of
    the screen. `before`: the places until now, kept as long as they are free."""
    sheet, gap, out = SCREEN.adjusted(4, 4, -4, -4), 6, {}
    for name, b in boxes.items():
        w, h = sizes[name]
        across, along = {"t": b.top(), "b": b.bottom() - h}, {"l": b.left(), "c": b.center().x() - w / 2, "r": b.right() - w}
        spots = {("below", c): (x, b.bottom() + gap) for c, x in along.items()} | {("above", c): (x, b.top() - h - gap) for c, x in along.items()}
        spots |= {("left", r): (b.left() - w - gap, y) for r, y in across.items()} | {("right", r): (b.right() + gap, y) for r, y in across.items()}
        order = list(dict.fromkeys([*([before[name]] if before and before.get(name) in spots else []), *SPOTS[name], *spots]))
        taken = [*(x.adjusted(-3, -3, 3, 3) for x in boxes.values()), *(x.adjusted(-4, -4, 4, 4) for x, _ in out.values()), *walls]
        found = next(((box, spot) for spot in order if sheet.contains(box := QRectF(*spots[spot], w, h)) and not any(t.intersects(box) for t in taken)), None)
        if found is None:                               # crowded: the nearest free place, or else the one that hides least
            grid = [QRectF(x, y, w, h) for y in np.arange(sheet.top(), sheet.bottom() - h, 10) for x in np.arange(sheet.left(), sheet.right() - w, 14)]
            far = lambda r: math.hypot(r.center().x() - b.center().x(), r.center().y() - b.center().y())  # noqa: E731
            found = min(grid, key=lambda r: (sum(overlap(r, t) for t in taken), far(r))), ("free", "")
        out[name] = found
    return out


def plate(p: QPainter, box: QRectF, dark: int = 178) -> None:
    """The game writes the key under its skills on such a plate."""
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(QColor(8, 8, 8, dark))
    p.drawRoundedRect(box, 3, 3)


def corners(p: QPainter, b: QRectF, colour: QColor, thick: float, long: float) -> None:
    for x, sx in ((b.left(), long), (b.right(), -long)):
        for y, sy in ((b.top(), long), (b.bottom(), -long)):
            line(p, QColor(0, 0, 0, colour.alpha() // 2), thick + 1.4, (x + sx, y), (x, y), (x, y + sy))
            line(p, colour, thick, (x + sx, y), (x, y), (x, y + sy))


def hooks(p: QPainter, x: float, y: float, r: float) -> None:
    """Where the keyboard is: two golden hooks that hold a tile from both sides."""
    g = 0.52 * r
    for thick, colour in ((5.5, QColor(0, 0, 0, 190)), (2.8, GOLD)):
        for side in (-1, 1):
            line(p, colour, thick, (x + side * (r - g), y - g), (x + side * r, y), (x + side * (r - g), y + g))


class Battlefield(Window):
    LOOK = "dark"
    SCREEN = SCREEN
    OPENING = {"ink": (0.0, 0.55)}                      # the ink draws back from the battlefield

    def _dress(self) -> None:
        self.boxes: dict[str, QRectF] = {}              # the areas on the screen, and their tags
        self.tags: dict[str, tuple[QRectF, tuple]] = {}
        self.covered: set[str] = set()                  # areas that lie under the settings
        self._spots: dict[str, tuple[float, float, float]] = {}         # middle and size of every tile and button
        self._bare = False                              # the settings have stepped back
        self._calm = self._note = self._before = None
        self._stills: dict[tuple, QPixmap] = {}

    # ---- pictures that are kept --------------------------------------------------------------------

    def _make_pictures(self) -> None:
        folder = self.assets / "settings"
        self.tiles = ink.Tiles(folder, self.k)
        size = lambda a, w, h: cv2.resize(a, (w, h), interpolation=cv2.INTER_AREA if w < a.shape[1] else cv2.INTER_CUBIC)  # noqa: E731
        self._calm = ink.picture(size(ink.read(folder / "ground.jpg"), self.width(), self.height()))
        still, box = ink.read(folder / "still.jpg"), self._real(SCREEN)
        self._open = QPixmap(self._calm)                # the whole screen as the player has it, with the game's own signs
        p = QPainter(self._open)
        p.drawPixmap(0, 0, ink.picture(size(still, box.width(), box.height())))
        p.fillRect(0, box.height(), box.width(), max(1, whole(self.k)), QColor(246, 242, 230, 90))
        p.end()
        x, y, w, h = paint.ALERT                        # the colours behind a call, as the program has them in the game
        self._ground = cv2.resize(still[(y - 20) // 2 : (y + h) // 2, x // 2 : (x + w) // 2], (w // paint.CELL, (h + 20) // paint.CELL), interpolation=cv2.INTER_AREA)
        self._stills.clear()

    def _drop_pictures(self) -> None:
        self._calm = self._open = self._note = self._before = self.tiles = None
        self._stills.clear()

    # ---- places ------------------------------------------------------------------------------------

    @staticmethod
    def _beside(topic: str, place: Place) -> QRectF:
        """The words of a tile."""
        w = max(width(TELL[topic][0], font(CHOOSE, SERIF)), *(width(s, font(13)) for s in place.lines))
        return QRectF(place.words - (w if place.words > MIDDLE else 0), place.y - place.base - 15, w, 20 + 18 * len(place.lines))

    def _arrange(self) -> None:
        older, newer = self._words[1]
        self._spots, left, middle, right, walls = {}, [], [], [], [HEAD, NOTE]

        def tile(where: list[Item], name: str, x: float, y: float, r: float, *more: QRectF, foot: float = 12) -> None:
            self._spots[name] = x, y, r
            box = QRectF(x - r, y - r, 2 * r, 2 * r + foot)
            walls.extend([box, *more])
            for other in more:
                box = box.united(other)
            where.append(Item(name, box))

        # at the left: everything that is heard, and the server
        for topic in ("shown", "voice", "tones", "countdown"):
            place = SWITCH[topic]
            tile(left, topic, place.x, place.y, place.r, self._beside(topic, place))
            if topic == "voice":
                for v, (_, x) in WHO.items():
                    tile(left, f"speaker {v}", x, 238, 16, QRectF(x + 26, 228, width(SPEAKERS[v], font(13, BOLD)), 20), foot=0)
            elif topic == "tones":
                for i, v in enumerate(TONES):
                    tile(left, f"tone {v}", 140 + i * 38, 334, 14, foot=19)
        tile(left, "sounds", ONCE["sounds"].x, ONCE["sounds"].y, 21, self._beside("sounds", ONCE["sounds"]), foot=0)
        for v, (_, y, words, size) in SERVER_LOOK.items():
            tile(left, f"server {v}", 78, y, 33, QRectF(126, y - 12, width(words, font(size, SERIF)), 24))
        # at the right: what is done once, how it looks, and the rest
        self._top = {n: "再点一次就退出" if n == "quit" and self._sure else words for n, (_, _, words) in TOP.items()}
        for name, (_, x, _) in TOP.items():
            w = width(self._top[name], font(13))
            tile(left if name == "quit" else right, name, x, 34, 18, QRectF(x - w / 2, 58, w, 17), foot=0)
        tile(right, "look", TAIJI, 34, 18, QRectF(TAIJI - 31, 8, 62, 67), foot=0)
        tile(right, "close", 1205, 34, 15, foot=0)
        for v, x in zip(SIZES, SIZE_X):
            tile(right, f"scale {v}", x, 158, 16.5 * v, QRectF(x - 17, 190, 34, 16), foot=0)
        for v, (_, x) in WHOSE_LOOK.items():
            tile(right, f"party {v}", x, 274, 28)
        tile(right, "reset", ONCE["reset"].x, ONCE["reset"].y, 21, self._beside("reset", ONCE["reset"]), foot=0)
        for v, x in zip(RATES, RATE_X):
            tile(right, f"rate {v}", x, 488, 21, foot=0)
        for topic in ("private", "screen", "updates"):
            tile(right, topic, SWITCH[topic].x, SWITCH[topic].y, 33, self._beside(topic, SWITCH[topic]))
        for topic, (side, x, y, words) in HEADINGS.items():
            w = width(TELL[topic][0], font(CHOOSE, SERIF)) + 11 + width(words, font(13))
            walls.append(QRectF(x - (w if side == "r" else 0), y - 16, w, 21))
        walls.append(BOTH)
        # in the middle: news, and the areas on the screen
        self._news = f"有新版 {ink.shorten(newer, font(13, MEDIUM), 60)}，点这里下载" if newer else ""
        wide = width(self._news, font(13, MEDIUM)) + 24 if newer else 0
        self._older = ink.shorten(older, font(13), 500 - wide) if older else ""
        w = width(self._older, font(13))
        self._older_x = MIDDLE - (w + wide + (16 if w and wide else 0)) / 2
        if newer:
            middle.append(Item("page", QRectF(self._older_x + (w + 16 if w else 0), 77, wide, 20)))
        scale = float(self.state["scale"])
        self.boxes = {n: on_screen(box_of(n, scale, self.offsets[n])).adjusted(-3, -3, 3, 3) for n in AREAS}
        inside = {n: b.intersected(SCREEN) if b.intersects(SCREEN) else b for n, b in self.boxes.items()}
        size = lambda b: b.width() * b.height()  # noqa: E731
        self.covered = {n for n, b in inside.items() if sum(overlap(b, x) for x in walls) > UNDER * size(b) or any(overlap(b, x) > UNDER * size(x) for x in walls)}
        moving = self._dragged or self._unsaved
        self.tags = place_tags(inside, {n: self._tag_size(n) for n in AREAS}, walls, {n: s for n, (_, s) in self.tags.items()} if moving else None)
        middle += [Item(f"area {n}", b) for n, b in inside.items()]
        self.items = [*left, *middle, *right]
        self._step_back()

    def _tag_size(self, name: str) -> tuple[float, float]:
        topic = "health" if name == "party" else name
        head = 32 + width(TELL[topic][0], font(13, BOLD)) + (0 if self._on(name) else width("已关", font(13)) + 6)
        more = width(SHORT[topic], font(13))
        return (head + more + 8, 22) if name in ("alert", "strip") else (max(head, more + 14), 41)

    def _under(self, spot: QPointF) -> Item | None:
        """A tag lies on top of everything; an area under the settings, unless they have stepped back."""
        size = lambda b: b.width() * b.height()  # noqa: E731
        tag = next((n for n, (b, _) in self.tags.items() if b.contains(spot)), None)
        area = min((n for n, b in self.boxes.items() if b.contains(spot)), key=lambda n: size(self.boxes[n]), default=None)
        found = min((i for i in self.items if not i.name.startswith("area") and i.box.contains(spot)), key=lambda i: size(i.box), default=None)
        if tag or area and (found is None or self._bare):
            return self._item(f"area {tag or area}")
        return found

    def _step_back(self) -> None:
        """While an area is on its way the settings make room for the whole screen; and when somebody looks at one that lies under them."""
        here = (self._over if self._pointing or not self._keys else self._focus) or ""
        bare = bool(self._dragged or self._unsaved) or here.startswith("area") and here.partition(" ")[2] in self.covered
        if bare == self._bare:
            return
        share, self._bare = self._lift(), bare
        if self.motion and self.isVisible():
            self._moves["lift"] = time.monotonic() - LIFT * (1 - abs(bare - share)), LIFT
            self._pace()
        self.update()

    def _lift(self) -> float:
        """How far they have stepped back, 0 to 1."""
        share = self._progress("lift")
        return share if self._bare else 1 - share

    def _hover(self, item: Item | None) -> None:
        super()._hover(item)
        self._step_back()

    def _reach(self, name: str) -> QRectF:
        """All an area draws on: the glass behind a call hides the game's own words, so it can be larger than the call."""
        box = self.boxes[name].adjusted(-6, -6, 6, 6)
        if name != "alert" or max(map(abs, self.offsets[name])) >= NEAR:
            return box
        (x, y, w, _), scale = paint.ALERT, float(self.state["scale"])
        room = max(w, paint.CALL * scale + 160)
        return box.united(on_screen(QRectF(x + w / 2 - room / 2, y, room, 300 * max(1.0, scale))))

    def _stroke(self, name: str) -> QRectF:
        """Where the stroke through an area is that is off. It can be higher than a small one."""
        size, middle = min(self.boxes[name].width() * 1.25, 210.0), self.boxes[name].center()
        return QRectF(middle.x() - size / 2, middle.y() - size / 2, size, size)

    def _where(self, what: str) -> QRegion:
        area = what.partition(" ")[2] if what.startswith("area") else "party" if what == "health" else what
        if area in AREAS and not (self._dragged or self._unsaved):
            boxes = [self._reach(area), self._stroke(area), self.tags[area][0].adjusted(-6, -6, 6, 6)]
            if what == "party":                         # whose health it shows is a choice as well
                boxes += [i.box.adjusted(-14, -14, 14, 14) for i in self.items if i.stop == what]
        elif area in AREAS or what in ("ink", "lift", "shown", "scale"):
            return QRegion(self.rect())
        elif what in ("note", "status"):
            boxes = [NOTE if what == "note" else HEAD]
        else:                                           # the item itself, or all of one of several
            boxes = [i.box.adjusted(-14, -14, 14, 14) for i in self.items if i.name == what or what in CHOICES and i.stop == what]
        out = QRegion()
        for box in boxes:
            out += self._real(box)
        return out

    def _alive(self) -> QRegion:
        out = QRegion()
        if self.state["shown"]:
            for name in AREAS:
                if self._on(name) and (self._bare or name not in self.covered):
                    out += self._real(self._reach(name).intersected(SCREEN))
        return out

    # ---- drawing it all ------------------------------------------------------------------------------

    def _paint(self, p: QPainter, region: QRegion) -> None:
        def hit(box: QRectF) -> bool:
            return region.intersects(self._real(box))

        def ground(pixmap: QPixmap) -> None:
            p.save()
            p.resetTransform()
            for r in region:
                p.drawPixmap(r, pixmap, r)
            p.restore()

        lift = self._lift()
        ground(self._open if lift >= 1 else self._calm)
        if lift < 1:                                    # the areas lie under the settings, or else on top of the whole screen
            self._paint_areas(p, hit, 0.0)
            self._paint_settings(p, hit)
            if lift > 0:
                p.setOpacity(lift)
                ground(self._open)
                p.setOpacity(1.0)
        if lift > 0:
            self._paint_areas(p, hit, lift)
        self._paint_tags(p, hit)
        if hit(NOTE):
            self._paint_note(p)
        if "ink" in self._moves:
            self._paint_veil(p)

    def _paint_veil(self, p: QPainter) -> None:
        """The window opens: the ink draws back from the middle."""
        y, x = np.mgrid[0:83, 0:124].astype(np.float32)
        away = np.hypot((x - 62) / 62, (y - 38) / 42) / 1.45 + ink.noise(83, 124, 16, 21, 1.6) * 0.10 + ink.noise(83, 124, 5, 22, 2) * 0.04
        a = np.clip((away - ease(self._progress("ink")) * 1.35 + 0.22) / 0.22, 0, 1)
        p.drawPixmap(QRectF(0, 0, W, H), ink.picture(np.full((83, 124, 3), NIGHT, np.float32), a * 255), QRectF(0, 0, 124, 83))

    # ---- the settings --------------------------------------------------------------------------------

    def _share(self, name: str) -> float:
        """How much of a tile is lit: a switch that is on, the one of several that is chosen, or on the way there."""
        topic, _, value = name.partition(" ")
        drawn = ease(self._progress(topic))
        if topic in SWITCHES:
            return drawn if self.state[topic] else 1 - drawn
        mine = next(v for v in CHOICES[topic] if str(v) == value)
        if self.state[topic] == mine:
            return drawn
        return 1 - drawn if drawn < 1 and self._old.get(topic) == mine else 0.0

    def _tile(self, p: QPainter, name: str, picture: str, able: bool = True) -> float:
        """A tile of the game's skills: bright when it is on or chosen, struck out when it is off. Returns how bright."""
        (x, y, r), share, one = self._spots[name], self._share(name), " " in name
        k = 1.0 if able else 0.45
        p.save()
        if self._held is not None and self._held.name == name == self._over:            # it gives way under the finger
            p.translate(x, y)
            p.scale(0.93, 0.93)
            p.translate(-x, -y)
        p.setOpacity(k)
        rhombus(p, QColor(0, 0, 0, 120), x, y, r + 3.2)
        if share < 1:
            self.tiles.put(p, self.tiles.face(picture, r, False), x - r, y - r)
        if share > 0:
            p.setOpacity(k * share)
            self.tiles.put(p, self.tiles.face(picture, r, True), x - r, y - r)
        if not one and share < 1:                       # the stroke is drawn from the left to the right
            p.save()
            p.setOpacity(k)
            p.setClipRect(QRectF(x - r, y - r, 2 * r * (1 - share), 2 * r), Qt.ClipOperation.IntersectClip)
            self.tiles.put(p, self.tiles.sign("slash", 2 * r, QColor("#e2e2e2")), x - r, y - r)
            p.restore()
        p.setOpacity(k)
        if one or share < 1:
            rhombus(p, QColor(235, 230, 215, 75), x, y, r - 0.5, 1)
        if one and share > 0:
            p.setOpacity(share)
            rhombus(p, GOLD, x, y, r + 0.5, 2.4)
        elif self._over == name and able:
            rhombus(p, GOLD if not one else CREAM, x, y, r + (2.5 if not one else 0.5), 1.5)
        p.restore()
        return share

    def _foot(self, p: QPainter, name: str, words: str, lit: bool) -> None:
        """What a tile is set to, under it."""
        x, y, r = self._spots[name]
        f = font(13, BOLD if lit else SANS)
        w = width(words, f) + 11
        plate(p, QRectF(x - w / 2, y + r - 7.5, w, 19), 205)
        say(p, x, y + r + 6.8, words, f, CREAM if lit else DIM, "c")

    def _caption(self, p: QPainter, topic: str, place: Place, lit: bool = True) -> None:
        """Beside a tile: its name, and a line or two that are always there."""
        side, y = "r" if place.words > MIDDLE else "l", place.y - place.base
        say(p, place.words, y, TELL[topic][0], font(CHOOSE, SERIF), GOLD if self._over == topic else CREAM if lit else DIM, side, 3)
        for i, words in enumerate(place.lines):
            hang = width("，", font(13)) * 0.6 if side == "r" and words[-1] in "，。" else 0          # a comma hangs over the edge
            say(p, place.words + hang, y + 20 + i * 18, words, font(13), PALE if lit else DIM, side, 3)

    def _round(self, p: QPainter, name: str, picture: str, colour: QColor = CREAM, share: float = 1.3) -> None:
        """A round button does something once. Its ring is the hub of the game's own wheel of skills."""
        (x, y, r), hot = self._spots[name], self._over == name
        down = self._held is not None and self._held.name == name == self._over
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(60, 54, 40, 210) if down else QColor(12, 12, 12, 190))
        p.drawEllipse(QPointF(x, y), r, r)
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.setPen(QPen(GOLD if hot else QColor(240, 236, 224, 225), 1.8 if r > 17 else 1.4))
        box, gap = QRectF(x - r, y - r, 2 * r, 2 * r), 16
        for i in range(4):
            p.drawArc(box, int((45 + i * 90 + gap / 2) * 16), int((90 - gap) * 16))
        heard = self._progress(name)
        if heard < 1:                                   # a tone runs round its button while it is heard
            p.setPen(QPen(GOLD, 2.6))
            p.drawArc(box, 90 * 16, int(-360 * 16 * heard))
        size = r * share
        self.tiles.put(p, self.tiles.sign(picture, size, colour), x - size / 2, y - size / 2)

    def _paint_settings(self, p: QPainter, hit) -> None:  # noqa: ANN001
        if hit(HEAD):
            self._paint_head(p)
        thread = QColor(236, 230, 212, 80)              # what belongs together hangs on one thread
        for x, top, bottom in ((78, 212, 502), (78, 618, 726), (1178, 580, 756)):
            if hit(QRectF(x - 1, top, 2, bottom - top)):
                line(p, thread, 1, (x, top), (x, bottom))
        for y, xs in ((158, SIZE_X), (488, RATE_X)):
            if hit(QRectF(xs[0], y - 1, xs[-1] - xs[0], 2)):
                line(p, thread, 1, (xs[0], y), (xs[-1], y))
        for topic, (side, x, y, words) in HEADINGS.items():
            if hit(QRectF(880 if side == "r" else x, y - 18, 340, 26)):
                w = width(TELL[topic][0], font(CHOOSE, SERIF))
                say(p, x, y, TELL[topic][0], font(CHOOSE, SERIF), CREAM, side, 3)
                say(p, x + (w + 11) * (-1 if side == "r" else 1), y - 0.5, words, font(13), PALE, side, 3)
        for item in self.items:
            if not item.name.startswith("area") and hit(item.box.adjusted(-12, -12, 12, 12)):
                self._paint_item(p, item)
        if hit(BOTH):
            say(p, 126, 677, "两个服喊的都是", font(13), PALE, edge=3)
            rhombus(p, RED, 236, 672.5, 14)
            say(p, 236, 677.5, "卸", font(13.5, BOLD), WHITE, "c")
            say(p, 255, 679, "卸势", font(18, BOLD), WHITE, edge=3)

    def _paint_item(self, p: QPainter, item: Item) -> None:
        name, value, hot = item.name, item.value, self._over == item.name
        first = name.partition(" ")[0]
        x, y, r = self._spots.get(name, (0.0, 0.0, 0.0))
        if name in SWITCH:
            able = self.board.can(name)
            lit = self._tile(p, name, SWITCH[name].picture, able) > 0.5
            self._foot(p, name, "开" if lit else "关" if able else "用不了", lit)
            self._caption(p, name, SWITCH[name], lit)
        elif name in ONCE:
            self._round(p, name, ONCE[name].picture)
            self._caption(p, name, ONCE[name])
        elif name in TOP:
            self._round(p, name, TOP[name][0], RED if name == "quit" and self._sure else CREAM)
            say(p, x, 71, self._top[name], font(13), RED if name == "quit" and self._sure else GOLD if hot else PALE, "c", 3)
        elif name == "look":
            self._round(p, name, "taiji", share=1.75)
            say(p, x, 71, OTHER, font(13), GOLD if hot else PALE, "c", 3)
        elif name == "close":
            self.tiles.put(p, self.tiles.sign("cross", 34, GOLD if hot else CREAM), x - 17, y - 17)
        elif name == "page":
            plate(p, item.box, 215)
            p.setPen(QPen(GOLD, 1.1))
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawRoundedRect(item.box.adjusted(0.5, 0.5, -0.5, -0.5), 3, 3)
            say(p, item.box.center().x(), item.box.y() + 14.8, self._news, font(13, MEDIUM), WHITE if hot else GOLD, "c")
        elif first == "tone":
            self._round(p, name, value, TONE_LOOK[value], 1.5)
            say(p, x, y + r + 15, TONES[value], font(13), GOLD if hot else PALE, "c", 3)
        elif first == "speaker":
            lit = self._tile(p, name, WHO[value][0]) > 0.5
            say(p, x + 26, y + 4.8, SPEAKERS[value], font(13, BOLD if lit else SANS), CREAM if lit or hot else DIM, edge=3)
        elif first == "party":
            self._foot(p, name, WHOSE[value], self._tile(p, name, WHOSE_LOOK[value][0]) > 0.5)
        elif first == "server":
            picture, _, words, size = SERVER_LOOK[value]
            lit = self._tile(p, name, picture) > 0.5
            self._foot(p, name, SERVERS[value], lit)
            say(p, 126, y + 5, words, font(size, SERIF), CREAM if lit or hot else DIM, edge=3)
        elif first == "rate":
            lit = self._tile(p, name, "") > 0.5
            say(p, x, y + 5.6, value, font(15.5, BOLD), INK if lit else CREAM if hot else PALE, "c")
        elif first == "scale":                          # a skill of the overlay at just that size
            lit = self._share(name)
            rhombus(p, QColor(14, 14, 14, 225), x, y, r + 3)
            for share, bright in ((1.0, False), (lit, True)):
                if share > 0:
                    p.setOpacity(share)
                    p.drawImage(QRectF(x - r, y - r, 2 * r, 2 * r), paint.skill_image(self.demo.skills["hand0", "E"], False, bright))
            p.setOpacity(1.0)
            rhombus(p, GOLD if lit > 0.5 else CREAM if hot else QColor(235, 230, 215, 85), x, y, r + 0.5, 2.4 if lit > 0.5 else 1.5 if hot else 1)
            say(p, x, 203, SIZES[float(value)], font(13, BOLD if lit > 0.5 else SANS), CREAM if lit > 0.5 or hot else PALE, "c", 3)
        if self._keys and self._focus == name:
            if r:
                hooks(p, x, y, r + (8 if r > 20 else 4))
            else:
                corners(p, item.box.adjusted(-4, -4, 4, 4), GOLD, 2.6, 9)

    def _paint_head(self, p: QPainter) -> None:
        """The name over a line like the boss's bar; the stone in it shows whether the game is being read."""
        (words, kind), f = self._words[0], font(32, BRUSH)
        say(p, MIDDLE, 38, NAME, f, CREAM, "c", 4)
        say(p, MIDDLE + width(NAME, f) / 2 + 9, 37, __version__, font(15, MEDIUM), PALE, edge=3)
        y = 51
        shape(p, QColor(0, 0, 0, 150), (396, y), (412, y - 3.5), (828, y - 3.5), (844, y), (828, y + 3.5), (412, y + 3.5))
        shape(p, CREAM, (406, y), (414, y - 1.5), (826, y - 1.5), (834, y), (826, y + 1.5), (414, y + 1.5))
        light = GREEN if kind == "on" else paint.DANGER if kind == "off" else GOLD
        rhombus(p, INK, MIDDLE, y, 8)
        rhombus(p, CREAM, MIDDLE, y, 8, 1.5)
        rhombus(p, light, MIDDLE, y, 4)
        say(p, MIDDLE - 20, 71, f"个人自用   作者 {__author__}", font(13), PALE, "r", 3)
        say(p, MIDDLE + 20, 71, ink.shorten(words, font(13), 200), font(13), light, edge=3)
        if self._older:
            say(p, self._older_x, 91.8, self._older, font(13), PALE, edge=3)

    # ---- the areas -----------------------------------------------------------------------------------

    def _fight(self, area: str = "") -> Scene:
        scene = self._scene(area)
        scene.ground = self._ground
        if not area:
            scene.party = scene.rows(str(self.state["party"]))
        return scene

    def _paint_still(self, p: QPainter, name: str, share: float) -> None:
        """An area without life and hardly visible: it is off, or it lies under the settings."""
        scale, box = float(self.state["scale"]), self.boxes[name]
        key = name, scale, tuple(self.offsets[name])

        def draw(q: QPainter) -> None:
            scene = self.demo.example(name, FIRST)
            scene.ground = self._ground
            q.setClipRect(box.adjusted(2, 2, -2, -2))
            q.scale(UNIT, UNIT)
            self._draw_area(q, name, scene, scale, self.offsets[name])

        if key not in self._stills:
            self._stills = {n: v for n, v in self._stills.items() if n[0] != name} | {key: self._make(box, draw)}
        p.setOpacity(share)
        self.tiles.put(p, self._stills[key], box.x(), box.y())
        p.setOpacity(1.0)

    def _paint_areas(self, p: QPainter, hit, lift: float) -> None:  # noqa: ANN001
        p.save()
        p.setClipRect(SCREEN, Qt.ClipOperation.IntersectClip)
        scene = None
        for name, box in self.boxes.items():
            topic = "health" if name == "party" else name
            on, free = self._on(name), 1.0 if name not in self.covered else lift
            if free == 0 and hit(box):                  # only its corners show that something is there
                corners(p, box, QColor(255, 255, 255, 70), 1.2, 9)
            if free > 0 and (hit(self._reach(name)) or hit(self._stroke(name))):
                if on and self.state["shown"]:
                    if free < 1:
                        self._paint_still(p, name, free)
                    else:
                        scene = scene or self._fight()
                        p.save()
                        p.scale(UNIT, UNIT)
                        self._draw_area(p, name, scene, float(self.state["scale"]), self.offsets[name])
                        p.restore()
                struck = self._progress(topic) if not on else 1 - self._progress(topic)
                if not on or struck > 0:
                    self._paint_off(p, name, box, free, on, ease(struck))
                self._paint_frame(p, name, box, free)
        p.restore()

    def _paint_tags(self, p: QPainter, hit) -> None:  # noqa: ANN001
        """On top of everything."""
        if self._dragged or self._unsaved:
            self._paint_guides(p, self._dragged or self._unsaved)
        for name, (box, _) in self.tags.items():
            if hit(box.adjusted(-6, -6, 6, 6)):
                self._paint_tag(p, name, box)
        if not self.state["shown"]:
            self._paint_hidden(p)

    def _paint_off(self, p: QPainter, name: str, box: QRectF, free: float, on: bool, struck: float) -> None:
        """Its place is kept, with a stroke through it."""
        if not on and self.state["shown"]:
            p.fillRect(box, QColor(12, 12, 12, round(130 * free)))
            self._paint_still(p, name, (1 - 0.72 * struck) * free)
        x, y, size, _ = self._stroke(name).getRect()
        p.save()
        p.setOpacity(free)
        p.setClipRect(QRectF(x, y, size * struck, size), Qt.ClipOperation.IntersectClip)
        self.tiles.put(p, self.tiles.sign("slash", size, QColor("#e2e2e2")), x, y)
        p.restore()

    def _paint_frame(self, p: QPainter, name: str, b: QRectF, free: float) -> None:
        here = f"area {name}"
        p.setOpacity(free)
        if self._keys and self._focus == here:
            corners(p, b.adjusted(-2, -2, 2, 2).intersected(SCREEN.adjusted(2, 2, -2, -2)), GOLD, 3.2, 20)
        elif name == self._dragged or self._over == here:
            corners(p, b, GOLD, 2.4, 14)
        else:
            corners(p, b, QColor(255, 255, 255, 150 if self._on(name) else 95), 1.2, 9)
        p.setOpacity(1.0)

    def _paint_tag(self, p: QPainter, name: str, box: QRectF) -> None:
        topic, on, f = "health" if name == "party" else name, self._on(name), font(13, BOLD)
        hot = f"area {name}" in (self._over, self._focus if self._keys else None)
        plate(p, box)
        x, y = box.x() + 7, box.y() + 15.6
        rhombus(p, GOLD if hot else CREAM if on else DIM, x + 6, y - 4.6, 5.4, 0 if on else 1.2)
        w = say(p, x + 18, y, TELL[topic][0], f, GOLD if hot else CREAM if on else DIM)
        if not on:
            w += 6 + say(p, x + 24 + w, y, "已关", font(13), DIM)
        two = box.height() > 30
        say(p, x if two else x + 26 + w, y + 19 if two else y, SHORT[topic], font(13), PALE if on else DIM)

    def _paint_hidden(self, p: QPainter) -> None:
        """Nothing is drawn over the game now, so nothing is drawn here."""
        words, f = "悬浮窗现在关着，游戏里什么都不显示", font(14, MEDIUM)
        w = width(words, f) + 28
        taken = [*self.boxes.values(), *(b for b, _ in self.tags.values())]
        spots = [QRectF(MIDDLE - w / 2, float(y), w, 30) for y in np.arange(240, 640, 8)]
        box = min(spots, key=lambda r: (sum(overlap(r, t) for t in taken), abs(r.center().y() - 350)))
        plate(p, box, 215)
        say(p, box.center().x(), box.y() + 20, words, f, GOLD, "c")

    def _paint_guides(self, p: QPainter, name: str) -> None:
        """The usual place of an area on its way, and the lines it follows."""
        home = on_screen(box_of(name, float(self.state["scale"]))).adjusted(-3, -3, 3, 3)
        p.setBrush(Qt.BrushStyle.NoBrush)
        for colour, thick, style in ((QColor(0, 0, 0, 140), 2.6, Qt.PenStyle.SolidLine), (GOLD, 1.2, Qt.PenStyle.DashLine)):
            p.setPen(QPen(colour, thick, style))
            if tuple(self.offsets[name]) != (0, 0):
                p.drawRect(home)
            for way, at in self._guides:
                if way == "x":
                    p.drawLine(QPointF(at * UNIT, 0), QPointF(at * UNIT, SCREEN.bottom()))
                else:
                    p.drawLine(QPointF(0, at * UNIT), QPointF(W, at * UNIT))
        words = QRectF(home.center().x() - 20, home.center().y() - 11, 40, 22)
        if not any(b.intersects(words) for b in (*(b for b, _ in self.tags.values()), *self.boxes.values())):
            plate(p, words, 205)
            say(p, words.center().x(), words.y() + 15.8, "原位", font(13, MEDIUM), GOLD, "c")

    # ---- the stroke that explains ----------------------------------------------------------------------

    def _retell(self, fade: bool = True) -> None:
        if fade and self.motion and self.isVisible() and self._note is not None:
            self._before = self._note
            self._animate("note", FADE)
        self._note = self._make(NOTE, self._draw_note)
        self._speak()
        self._step_back()
        self.update(self._real(NOTE))

    def _paint_note(self, p: QPainter) -> None:
        left = 1 - self._progress("note") if self._before is not None else 0.0
        self.tiles.put(p, self._note, NOTE.x(), NOTE.y())
        if left > 0:
            p.setOpacity(left)
            self.tiles.put(p, self._before, NOTE.x(), NOTE.y())
            p.setOpacity(1.0)

    def _draw_note(self, p: QPainter) -> None:
        item = self._item(self._told)
        head, state, on, text, hint = self._about(item)
        x, y, room, f = NOTE.x() + 28, NOTE.y() + 37, NOTE.width() - 104, font(26, BRUSH)
        self.tiles.put(p, self.tiles.stroke(NOTE.width(), NOTE.height(), item is not None), NOTE.x(), NOTE.y())
        w = say(p, x, y, head, f, CREAM if item is None else INK)
        if item is None:
            for i, words in enumerate(text.split("\n")):
                say(p, x, y + 30 + i * 22, words, font(14), PALE)
            return
        sure = self._sure and item.name == "quit"
        for words, family, colour in ((state, BOLD, RUST if on else BROWN), (hint, MEDIUM, RUST if sure else BROWN)):
            if words:
                w += 14 + say(p, x + w + 14, y - 2, words, font(13, family), colour)
        tell(p, x, y + 27, text, font(14), room, 20.5, INK)
