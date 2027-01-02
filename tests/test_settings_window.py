import os
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("QT_ENABLE_HIGHDPI_SCALING", "0")

ROOT = Path(__file__).resolve().parent.parent
ASSETS = ROOT / "assets"


class FakeBoard:
    about = "燕云悬浮窗 0.5.0 · 作者 HOHO``"

    def __init__(self, able: bool = True, note: tuple[str, str] = ("", ""), offsets: dict | None = None, **values):
        self.values = {"shown": True, "strip": True, "alert": True, "next": True, "voice": True, "tones": True, "countdown": True, "private": True, "screen": False, "updates": True, "party": "auto", "scale": 1.0, "rate": 30, "server": "cn", "speaker": "standard", "look": "dark", **values}
        self.places = {"strip": (0.0, 0.0), "alert": (0.0, 0.0), "party": (0.0, 0.0), "next": (0.0, 0.0), **(offsets or {})}
        self.able, self.note, self.line = able, note, ("识别中：每秒 30 次，每次 12 毫秒", "on")
        self.calls: list[tuple] = []

    def get(self, name):
        return self.values[name]

    def set(self, name, value):
        self.values[name] = value
        self.calls.append(("set", name, value))

    def can(self, name):
        return self.able or name != "private"

    def do(self, name):
        self.calls.append(("do", name))
        if name == "reset":
            self.places = dict.fromkeys(self.places, (0.0, 0.0))

    def offset(self, area):
        return self.places[area]

    def move(self, area, x, y, done):
        self.places[area] = (x, y)
        self.calls.append(("move", area, x, y, done))

    def status(self):
        return self.line

    def notes(self):
        return self.note


import json  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402
import pytest  # noqa: E402
from PySide6.QtCore import QPoint, QPointF, QRect, QRectF, Qt  # noqa: E402
from PySide6.QtGui import QRawFont, QRegion  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from wwmhud.ui import battlefield, ink, scroll, window  # noqa: E402
from wwmhud.ui.settings import SettingsWindow  # noqa: E402
from wwmhud.ui.window import AREAS, CHOICES, LOOKS, SWITCHES, TELL, TONES, Window, box_of  # noqa: E402

Key, Shift = Qt.Key, Qt.KeyboardModifier.ShiftModifier


@pytest.fixture(scope="module")
def qt():
    return QApplication.instance() or QApplication([])


@pytest.fixture(params=["dark", "light"])
def look(request):
    """Both looks have to pass whatever does not say otherwise."""
    return request.param


@pytest.fixture()
def make(qt, monkeypatch, look):
    """A window without a place on the screen: shown only where that is not seen, so the events are real but nobody is disturbed."""
    made = []

    def build(k: float = 1.0, motion: bool = False, show: bool = True, **given) -> Window:
        monkeypatch.setattr(window, "animated", lambda: motion)
        monkeypatch.setattr(Window, "factor_for", classmethod(lambda cls, dpi, free: k))
        w = SettingsWindow(FakeBoard(**{"look": look, **given}), ASSETS)
        made.append(w)
        if show and qt.platformName() == "offscreen":
            w.open()
        else:
            w.motion = motion
            w.prepare(k)
        return w

    yield build
    for w in made:
        w.close()
        w.deleteLater()


only = lambda look: pytest.mark.parametrize("look", [look], indirect=True)  # noqa: E731


def middle(w: Window, name: str) -> QPointF:
    """A tile, and not the middle between it and its words."""
    item = w._item(name)
    if name.startswith("area"):
        return w.tags[item.value][0].center()
    x, y, r = getattr(w, "_spots", {}).get(name, (0, 0, 0))
    return QPointF(x, y) if r else item.box.center()


def spot(w: Window, name: str) -> QPoint:
    return (middle(w, name) * w.k).toPoint()


def click(w: Window, name: str) -> list[tuple]:
    """What the program was told because of it."""
    w.board.calls.clear()
    QTest.mouseMove(w, spot(w, name))
    QTest.mouseClick(w, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, spot(w, name))
    return list(w.board.calls)


def drag(w: Window, area: str, x: float, y: float, drop: bool = True) -> None:
    """Moves it by so much of the 3840x2160 picture, in a few steps."""
    start, unit = QPointF(w.tags[area][0].center() * w.k), w.SCREEN.width() / 3840 * w.k
    QTest.mousePress(w, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, start.toPoint())
    for share in (0.3, 0.7, 1.0):
        QTest.mouseMove(w, (start + QPointF(x, y) * share * unit).toPoint())
    if drop:
        QTest.mouseRelease(w, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, (start + QPointF(x, y) * unit).toPoint())


def press(w: Window, *keys, how=Qt.KeyboardModifier.NoModifier) -> None:
    for key in keys:
        QTest.keyClick(w, key, how)


# ---- what every control does -------------------------------------------------------------------------


def test_switches(make):
    w = make()
    for name in SWITCHES:
        before = w.board.get(name)
        assert click(w, name) == [("set", name, not before)]
        assert w.state[name] is (not before)
        assert click(w, name) == [("set", name, before)]


def test_one_of_several(make):
    w = make()
    for topic, values in CHOICES.items():
        for value in [*list(values)[1:], list(values)[0]]:
            now = w.board.get(topic)
            assert click(w, f"{topic} {value}") == ([("set", topic, value)] if value != now else [])
        assert click(w, f"{topic} {list(values)[0]}") == []            # it is chosen already


def test_a_size_that_is_not_in_the_list(make):
    w = make(scale=0.9)
    press(w, *[Key.Key_Tab] * 20)
    w._go(w._item("scale 0.85"))
    assert "90%" in w._about(w._item("scale 0.85"))[1]
    assert click(w, "scale 1.0") == [("set", "scale", 1.0)]
    w = make(rate=20)
    assert w._about(w._item("rate 30"))[1] == "现在选的是每秒 20 次"
    go(w, "rate 15")                                    # the nearest one
    press(w, Key.Key_Right)
    assert w.board.calls == [("set", "rate", 10)]


def test_actions(make):
    w = make(note=("兼容方式：Windows 10", "0.4.2"))
    for name in ("save", "data", "film", "sounds", "reset", "page", *(f"tone {t}" for t in TONES)):
        assert click(w, name) == [("do", name)]


def test_quit_needs_two_clicks_and_forgets(make, monkeypatch):
    w = make()
    assert click(w, "quit") == []
    assert click(w, "voice") == [("set", "voice", False)]
    assert click(w, "quit") == []                       # something else came between
    assert click(w, "quit") == [("do", "quit")]
    click(w, "quit")
    later = time.monotonic() + 10
    monkeypatch.setattr(window.time, "monotonic", lambda: later)
    w.tick()
    assert click(w, "quit") == []                       # too late
    far = w._item("quit").box.center() - w._item("close").box.center()
    assert abs(far.x()) > 300


def test_areas(make):
    w = make()
    for name in ("strip", "alert", "next"):
        assert click(w, f"area {name}") == [("set", name, False)]
        assert click(w, f"area {name}") == [("set", name, True)]
    # a click on the area itself does the same as one on its tag
    w.board.calls.clear()
    QTest.mouseClick(w, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, w.boxes["next"].center().toPoint())
    assert w.board.calls == [("set", "next", False)]


def test_the_health_of_the_party_is_one_state(make):
    w = make(party="me")
    assert click(w, "area party") == [("set", "party", "off")]
    assert w.state["party"] == "off" and not w._on("party")
    assert click(w, "area party") == [("set", "party", "me")]           # what was chosen before
    click(w, "party off")
    assert not w._on("party")
    assert click(w, "area party") == [("set", "party", "me")]
    w.board.values["party"] = "all"                     # changed in the tray menu
    w.refresh()
    click(w, "area party")
    assert click(w, "area party") == [("set", "party", "all")]
    assert click(make(party="off"), "area party") == [("set", "party", "auto")]


def test_an_old_windows(make):
    w = make(able=False)
    assert click(w, "private") == []
    head, state, _, text, hint = w._about(w._item("private"))
    assert state == "用不了" and text == window.TOO_OLD and not hint


def test_let_go_elsewhere_does_nothing(make):
    w = make()
    QTest.mousePress(w, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, spot(w, "voice"))
    QTest.mouseRelease(w, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, spot(w, "screen"))
    assert w.board.calls == []


# ---- dragging ----------------------------------------------------------------------------------------


def test_dragging(make):
    for k in (1.0, 2.0):
        w = make(k)
        drag(w, "next", -400, 300)
        moves = [c for c in w.board.calls if c[0] == "move"]
        assert len(moves) >= 3 and [c[4] for c in moves] == [False] * (len(moves) - 1) + [True]
        x, y = w.board.places["next"]
        assert abs(x + 400) < 8 and abs(y - 300) < 8    # one pixel is 3 to 5 of the large picture
        assert not any(c[0] == "set" for c in w.board.calls)            # it was no click
        assert w._dragged is None


def test_what_letting_go_does_is_said_at_once(make):
    w = make()
    start, far = spot(w, "area next"), QPoint(-60, 120)
    QTest.mousePress(w, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, start)
    QTest.mouseMove(w, start + far)                     # one quick move, past everything on the way
    assert w._dragged == "next" and "松手就放在这里" in w.accessibleDescription()
    QTest.mouseRelease(w, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, start + far)
    assert "松手" not in w.accessibleDescription()


def test_snapping_back(make):
    w = make(offsets={"strip": (300.0, 100.0), "party": (200.0, 0.0)})
    drag(w, "strip", -275, -120, drop=False)            # to (25, -20)
    assert w._home and w.offsets["strip"] == (0, 0)     # shown while the button is still down
    assert w._about(w._item("area strip"))[4] == "松手就回到原位"
    QTest.mouseRelease(w, Qt.MouseButton.LeftButton)
    assert w.board.places["strip"] == (0, 0)
    drag(w, "party", -150, 0)
    assert w.board.places["party"][0] == pytest.approx(50, abs=8)       # not near enough


def test_guide_lines(make):
    w = make()
    drag(w, "party", 300, 8, drop=False)
    assert w.offsets["party"][1] == 0 and [g[0] for g in w._guides] == ["y"]
    QTest.mouseRelease(w, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, QPoint(600, 300))
    w.offsets["party"] = (0.0, 0.0)
    drag(w, "party", 832, 300, drop=False)              # the middle of the screen is 825 away
    assert w._guides == [("x", 1920)]
    QTest.mouseRelease(w, Qt.MouseButton.LeftButton)
    assert w._guides == []


def test_an_area_stays_on_the_screen(make):
    w = make(scale=1.5)
    for name in AREAS:
        drag(w, name, -9000, 9000)
        b = box_of(name, 1.5, w.board.places[name])
        assert b.left() >= -1 and b.bottom() <= 2161 and b.right() <= 3841 and b.top() >= -1


def scattered(i: int, r) -> tuple[float, dict[str, tuple[float, float]]]:
    """All four areas somewhere on the screen."""
    scale, places = (0.7, 1.0, 1.25, 1.5)[i % 4], {}
    for name in AREAS:
        b = box_of(name, scale)
        places[name] = float(r.uniform(-b.left(), 3840 - b.right())), float(r.uniform(-b.top(), 2160 - b.bottom()))
    return scale, places


def test_slips_follow_a_rule():
    r, sizes = np.random.default_rng(1), {"alert": (116.0, 28.0), "party": (94.0, 28.0), "next": (107.0, 28.0), "strip": (81.0, 28.0)}
    usual = scroll.place_slips({n: scroll.on_sheet(box_of(n, 1.0)) for n in AREAS}, sizes)
    assert {n: s[0] for n, (_, s) in usual.items()} == scroll.SIDES
    for i in range(300):
        scale, places = scattered(i, r)
        boxes = {n: scroll.on_sheet(box_of(n, scale, places[n])) for n in AREAS}
        slips = {n: b for n, (b, _) in scroll.place_slips(boxes, sizes).items()}
        for name, slip in slips.items():
            assert scroll.PIC.contains(slip)
            assert not any(slip.intersects(b) for b in [*boxes.values(), *(b for n, b in slips.items() if n != name)])


@only("dark")
def test_tags_are_free_wherever_the_areas_are(make):
    w, r = make(), np.random.default_rng(2)
    for scale in window.SIZES:                          # at their usual places nothing stands in the way, whatever their size
        w.board.values["scale"] = scale
        w.refresh()
        assert not w.covered, scale
        assert w.tags["alert"][1] == w.tags["strip"][1] == ("below", "c")
    for i in range(60):
        w.board.values["scale"], w.board.places = scattered(i, r)
        w.refresh()
        settings = [battlefield.BOTH, *(QRectF(x - z, y - z, 2 * z, 2 * z) for x, y, z in w._spots.values())]
        for name, (tag, _) in w.tags.items():
            assert battlefield.SCREEN.contains(tag)
            assert not any(tag.intersects(b) for b in [*settings, *(b for n, (b, _) in w.tags.items() if n != name)]), (i, name)
            assert w._under(tag.center()).name == f"area {name}"


@only("dark")
def test_the_settings_step_back(make):
    w = make(offsets={"next": (700.0, -600.0)})         # it lies under the sizes
    assert w.covered == {"next"} and not w._bare
    assert w._under(middle(w, "scale 1.0")).name == "scale 1.0"         # what stands above it still works
    assert click(w, "scale 1.25") == [("set", "scale", 1.25)]
    QTest.mouseMove(w, spot(w, "area next"))
    assert w._bare and w._under(w.boxes["next"].center()).name == "area next"
    QTest.mouseMove(w, spot(w, "voice"))
    assert not w._bare
    drag(w, "party", 300, -200, drop=False)             # while something is moved the whole screen is free
    assert w._bare
    QTest.mouseRelease(w, Qt.MouseButton.LeftButton)
    assert not w._bare
    go(w, "area strip")
    assert not w._bare                                  # it is in nobody's way
    press(w, Key.Key_Left)
    assert not w._bare and w.board.places["strip"] == (-40, 0)


@only("dark")
def test_an_area_that_only_touches_a_setting_stays_visible(make):
    w = make(offsets={"strip": (0.0, 396.0), "party": (-60.0, 0.0)}, scale=1.25)        # down to the stroke that explains, and a little to the left
    assert not w.covered
    w.board.places["party"] = (-700.0, 0.0)
    w.refresh()
    assert w.covered == {"party"}
    w.board.values["scale"], w.board.places = 1.5, {"strip": (0.0, 0.0), "alert": (-900.0, 1300.0), "party": (0.0, 0.0), "next": (0.0, 0.0)}
    w.refresh()
    assert w.covered == {"alert"}                       # a small part of it, but it would lie across the words about the server


@only("dark")
def test_the_last_one_used_decides_pointer_or_keyboard(make):
    w = make(offsets={"next": (700.0, -600.0)})
    go(w, "area next")
    assert w._bare                                      # the keyboard is on it
    w._hand -= QPointF(50, 50)                          # the pointer comes from somewhere else
    QTest.mouseMove(w, spot(w, "save"))
    assert w._over == "save" and not w._bare and w._keys                    # what the pointer is on has to be seen
    QTest.mouseMove(w, spot(w, "area next"))
    assert w._bare
    press(w, Key.Key_Backtab, how=Shift)
    assert not w._bare                                  # and now the keyboard has gone on
    go(w, "area next")
    QTest.mouseClick(w, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, QPoint(620, 640))
    assert not w._bare and not w._keys                  # a click on an empty spot


@only("dark")
def test_every_tile_has_its_own_place(make):
    """No tile, button or line of words over another."""
    w = make(k=1.0, note=("这台 Windows 太旧，截不到画面", "10.14.12"))
    w._sure = 1.0                                       # "once more to quit" is the longest label
    w._arrange()
    spots = {n: QRectF(x - r, y - r, 2 * r, 2 * r) for n, (x, y, r) in w._spots.items()}
    for a, one in spots.items():
        for b, two in spots.items():
            if a < b and one.intersects(two):           # two diamonds may share a corner of their squares
                (x, y, r), (u, v, q) = w._spots[a], w._spots[b]
                assert abs(x - u) + abs(y - v) > r + q, (a, b)
    for item in w.items:
        if not item.name.startswith("area"):
            assert w._under(middle(w, item.name)).name == item.name
            assert QRectF(0, 0, 1240, 830).contains(item.box)


# ---- two looks -----------------------------------------------------------------------------------------


def test_it_changes_its_look_where_it_stands(make, look):
    other = next(n for n in LOOKS if n != look)
    w = make(scale=1.25, offsets={"next": (-300.0, 200.0)})
    at, size = w.pos(), w.size()
    drag(w, "party", 200, 100)
    place = w.board.places["party"]
    assert click(w, "look") == [("set", "look", other)]
    assert w.LOOK == other and type(w) is Window.DRESSES[other] and (w.pos(), w.size(), w.k) == (at, size, 1.0)
    assert w._told == "look" and w.offsets["next"] == (-300, 200) and w.offsets["party"] == place and w.state["scale"] == 1.25
    assert w._about(w._item("look"))[1] == f"现在是{LOOKS[other]}"
    w.grab()
    assert click(w, "look") == []                       # the second half of a double click
    w._dressed = 0.0
    assert click(w, "voice") == [("set", "voice", False)]               # all of it works as before
    drag(w, "party", 100, 0)
    assert w.board.places["party"][0] > place[0] + 50
    assert click(w, "look") == [("set", "look", look)] and w.LOOK == look
    w.grab()


def test_the_button_that_changes_the_look_is_at_one_place(make, look):
    w = make()
    here = w._item("look").box
    w.board.values["look"] = next(n for n in LOOKS if n != look)
    w.refresh()
    there = w._item("look").box
    assert here.contains(there.center()) or there.contains(here.center())
    both = here.intersected(there)
    assert both.width() > 30 and both.height() > 15 and w._under(both.center()).name == "look"


def test_the_look_is_kept_and_a_strange_one_is_no_harm(make, look):
    w = make()
    other = next(n for n in LOOKS if n != look)
    w.close()
    w.board.values["look"] = other                      # changed while nobody saw it
    w.refresh()
    w.open()
    assert w.LOOK == other
    w.board.values["look"] = "green"
    w.refresh()
    assert w.LOOK == other
    assert SettingsWindow(FakeBoard(look="green"), ASSETS).LOOK == "dark"


def test_changing_the_look_moves_as_opening_does(make, qt, look):
    w = make(motion=True)
    if not w.isVisible():
        pytest.skip("needs the platform without a screen")
    w._skip()
    click(w, "look")
    assert w.LOOK != look and set(w._moves) == set(w.OPENING)
    for _ in range(3):
        w.tick()
        w.grab()


# ---- keyboard ----------------------------------------------------------------------------------------


ORDER = {
    "light": ["quit", "page", "save", "data", "film", "look", "close", "area alert", "area party", "area next", "area strip", "reset", "updates", "shown", "scale 1.0", "party auto", "private",
              "voice", "speaker standard", "sounds", "tones", "tone deadly", "countdown", "server cn", "rate 30", "screen"],
    "dark": ["shown", "voice", "speaker standard", "tones", "tone deadly", "countdown", "sounds", "server cn", "quit", "page", "area alert", "area party", "area next", "area strip",
             "save", "data", "film", "look", "close", "scale 1.0", "party auto", "reset", "rate 30", "private", "screen", "updates"],
}


def test_tab_goes_in_reading_order(make):
    w = make(note=("", "0.4.2"))
    order = ORDER[w.LOOK]
    seen = []
    for _ in range(len(order) + 2):
        press(w, Key.Key_Tab)
        seen.append(w._focus)
        assert w._told == w._focus                      # focus explains as the pointer does
    assert seen == [*order, *order[:2]]
    press(w, Key.Key_Backtab, how=Shift)
    assert w._focus == order[0]
    assert not w.board.calls
    w._go(w._item("quit"))
    assert w.accessibleName().startswith("退出程序") and TELL["quit"][1] in w.accessibleDescription()


def go(w: Window, name: str) -> None:
    for _ in range(30):
        press(w, Key.Key_Tab)
        if w._focus == name:
            return
    raise AssertionError(name)


def test_keys_do_what_clicks_do(make):
    w = make()
    go(w, "voice")
    press(w, Key.Key_Space)
    press(w, Key.Key_Return)
    assert w.board.calls == [("set", "voice", False), ("set", "voice", True)]
    w.board.calls.clear()
    go(w, "scale 1.0")
    press(w, Key.Key_Right, Key.Key_Right, Key.Key_Right, Key.Key_Left)         # it ends at the last one
    assert w.board.calls == [("set", "scale", 1.25), ("set", "scale", 1.5), ("set", "scale", 1.25)]
    w.board.calls.clear()
    go(w, "tone deadly")
    press(w, Key.Key_Right, Key.Key_Space)
    assert w.board.calls == [("do", "tone danger")]


def test_arrows_move_an_area(make):
    w = make()
    go(w, "area next")
    press(w, Key.Key_Left)
    assert w.board.calls == [("move", "next", -40, 0, False), ("move", "next", -40, 0, True)]
    press(w, Key.Key_Down, how=Shift)
    assert w.board.places["next"] == (-40, 200)
    press(w, Key.Key_Up, how=Shift)
    press(w, Key.Key_Right)
    assert w.board.places["next"] == (0, 0)
    press(w, Key.Key_Space)
    assert w.board.values["next"] is False


def test_hover_explains_and_the_last_one_stays(make):
    w = make()
    assert w._told == "" and w._about(None)[0] == w.TELL[""][0]
    QTest.mouseMove(w, spot(w, "voice"))
    QTest.mouseMove(w, spot(w, "screen"))
    assert w._told == "screen"
    QTest.mouseMove(w, QPoint(600, 820))
    assert w._over is None and w._told == "screen"


# ---- time --------------------------------------------------------------------------------------------


def test_nothing_runs_while_it_is_closed(make, qt):
    w = make(motion=True)
    if not w.isVisible():
        pytest.skip("needs the platform without a screen")
    assert w.timer.isActive()
    w.showMinimized()
    qt.processEvents()
    assert not w.timer.isActive()
    w.open()
    qt.processEvents()
    assert w.timer.isActive()
    press(w, Key.Key_Escape)
    assert not w.isVisible() and not w.timer.isActive() and w.k == 0 and w.tiles is None
    w.refresh()                                         # the tray menu may still tell it something
    w.open()
    assert w.isVisible() and w._told == ""
    QTest.mouseClick(w, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, spot(w, "close"))
    assert not w.isVisible() and not w.timer.isActive()


def test_on_the_way_to_another_screen_the_size_changes_once(make, monkeypatch):
    w = make()
    if not w.isVisible():
        pytest.skip("needs the platform without a screen")
    there = type("Screen", (), {"logicalDotsPerInch": lambda self: 144.0, "availableGeometry": lambda self: QRect(0, 0, 3840, 2100)})()
    monkeypatch.setattr(Window, "factor_for", classmethod(lambda cls, dpi, free: dpi / 96))
    monkeypatch.setattr(window, "QGuiApplication", type("App", (), {"screenAt": staticmethod(lambda spot: there), "primaryScreen": staticmethod(lambda: there)}))
    w._grab = QPointF(1200, 800)                        # held at its right end: its middle is still on the first screen
    assert [w._fit() for _ in range(4)] == [True, False, False, False] and w.k == 1.5
    w._grab = None


def test_opening_ends_by_itself_and_can_be_skipped(make, qt):
    w = make(motion=True)
    if not w.isVisible():
        pytest.skip("needs the platform without a screen")
    assert max(begins + long for begins, long in w.OPENING.values()) <= 0.9
    assert w._moves and set(w._moves) == set(w.OPENING)
    for _ in range(3):
        qt.processEvents()
        time.sleep(0.02)
    QTest.mousePress(w, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, QPoint(620, 822))
    QTest.mouseRelease(w, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, QPoint(620, 822))
    assert not w._moves
    click(w, "voice")
    assert "voice" in w._moves
    time.sleep(0.25)
    w.tick()
    assert "voice" not in w._moves and w.timer.interval() == 33


def test_only_what_changes_is_drawn_again(make):
    """The picture after many small repaints has to be the same as one drawn at once."""
    w = make(motion=True)
    w._skip()
    w._moves.clear()
    now = [time.monotonic()]
    w._scene = lambda area="": w.demo.example(area, now[0] - w._began) if area else w.demo.scene(now[0] - w._began)
    for scale in (0.7, 1.5):
        w.board.values["scale"] = scale
        w.refresh()
        w._moves.clear()
        kept = w.grab()
        for _ in range(12):
            now[0] += 0.6
            p = w._painter(kept)
            region, scaled = QRegion(w._alive()), p.worldTransform()
            p.resetTransform()
            p.setClipRegion(region)
            p.setWorldTransform(scaled)
            w._paint(p, region)
            p.end()
        a, b = (q.toImage().convertToFormat(q.toImage().Format.Format_RGB32) for q in (kept, w.grab()))
        a, b = (np.frombuffer(q.constBits(), np.uint8).reshape(q.height(), q.width(), 4)[..., :3].astype(int) for q in (a, b))
        assert np.abs(a - b).max() <= 3


@pytest.mark.parametrize("scale", [0.7, 1.25])
def test_nothing_old_stays_on_the_window(make, monkeypatch, scale):
    """Every control is pointed at and pressed: what is drawn again after that has to be enough, also when the movements have ended."""
    w, now, dirty = make(motion=True, scale=scale, note=("", "0.5.9")), [time.monotonic() + 50], [QRegion()]
    w._skip()
    w._moves.clear()
    monkeypatch.setattr(window.time, "monotonic", lambda: now[0])
    w._scene = lambda area="": w.demo.example(area, window.FIRST) if area else w.demo.scene(window.FIRST)          # the fight stands still,
    if w.LOOK == "dark":                                # and hides nothing by being drawn all the time; the sheet of the light look has lights that run
        monkeypatch.setattr(w, "_alive", QRegion)
    monkeypatch.setattr(w, "update", lambda *what: dirty.append(QRegion(what[0]) if what else QRegion(w.rect())))
    w.refresh()
    kept = w.grab()

    def settle(what: str) -> None:
        for _ in range(14):
            now[0] += 0.1 if "tone" in what else 0.04
            w.tick()
        region = QRegion()
        for one in dirty:
            region += one
        dirty.clear()
        p = w._painter(kept)
        turned = p.worldTransform()
        p.resetTransform()
        p.setClipRegion(region)
        p.setWorldTransform(turned)
        w._paint(p, region)
        p.end()
        a, b = (np.frombuffer(q.constBits(), np.uint8).reshape(q.height(), q.width(), 4)[..., :3].astype(int) for q in (x.toImage().convertToFormat(x.toImage().Format.Format_RGB32) for x in (kept, w.grab())))
        gone = np.argwhere(np.abs(a - b).max(axis=2) > 3)
        assert len(gone) == 0, (what, len(gone), gone.min(axis=0)[::-1], gone.max(axis=0)[::-1])

    settle("before")
    names = [i.name for i in w.items if i.name not in ("close", "look", "quit")]
    for name in names:
        w._hover(w._item(name))
        settle(f"over {name}")
        w.update = lambda *what: dirty.append(QRegion(what[0]) if what else QRegion()) if what else None                # not the whole window after each press: only what moves
        w.press(name)
        w.update = lambda *what: dirty.append(QRegion(what[0]) if what else QRegion(w.rect()))
        dirty.append(QRegion(w.rect()))
        for _ in range(2):
            now[0] += 0.03
            w.tick()
        kept = w.grab()                                 # in the middle of its movement; from here on only what moves is drawn again
        dirty.clear()
        settle(f"pressed {name}")
    w.press("quit")
    kept = w.grab()
    dirty.clear()
    now[0] += window.SURE + 0.1
    settle("quit forgets")


# ---- words -------------------------------------------------------------------------------------------


def texts_of(w: Window, page: bool = True) -> list[tuple[str, str, QRectF]]:
    """All words on the window at once, and where they are, in logical pixels. Without `page` only those that change."""
    light = w.LOOK == "light"
    w.grab()                                            # now the slips are drawn and kept, and only put in their places
    found, ink.said = [(TELL["health" if n == "party" else n][0], ink.SERIF, b.adjusted(8, 2, -8, -2)) for n, (b, _) in w.tags.items()] if light else [], []

    def take(corner: QPointF = QPointF(0, 0)) -> None:
        found.extend((s, f, QRectF(r.x() / w.k + corner.x(), r.y() / w.k + corner.y(), r.width() / w.k, r.height() / w.k)) for s, f, r in ink.said)
        ink.said.clear()
    try:
        if page and light:
            w._make(QRectF(0, 0, 1240, 830), w._draw_page)
            take()
            w._make(scroll.BAND, w._draw_scroll)
            take(scroll.BAND.topLeft())
        note = scroll.NOTE if light else battlefield.NOTE
        w._make(note, w._draw_note)
        take(note.topLeft())
        w.grab()
        take()
        return found
    finally:
        ink.said = None


def check(found: list[tuple[str, str, QRectF]], look: str) -> set[tuple[str, str]]:
    sheets = [scroll.NOTE.adjusted(8, 8, -8, -8), scroll.NAME.adjusted(8, 8, -8, -8), scroll.PIC] if look == "light" else [battlefield.NOTE.adjusted(20, 6, -70, -6)]
    for s, _, r in found:
        home = next((b for b in sheets if b.contains(r.center())), QRectF(8, 2, 1224, 820))
        assert home.contains(r.adjusted(0.3, 0.3, -0.3, -0.3)), (s, r, home)
    for i, (s, _, r) in enumerate(found):
        for t, _, q in found[i + 1 :]:
            c = r.adjusted(1, 2, -1, -2).intersected(q.adjusted(1, 2, -1, -2))
            assert c.isEmpty() or s == t, (s, t, r, q)
    return {(f, s) for s, f, _ in found}


def missing(family: str, signs: str) -> str:
    raw = QRawFont.fromFont(ink.font(13, family))
    assert raw.familyName() == family
    return "".join(c for c in sorted(set(signs)) if not raw.supportsCharacter(ord(c)))


@pytest.mark.parametrize("k", [0.877, 1.0, 1.25, 2.0])
def test_all_words_fit_and_no_sign_is_missing(make, k):
    w = make(k, show=False, note=("这台 Windows 太旧，截不到画面", "10.14.12"))
    used = check(texts_of(w), w.LOOK)
    changing = {s for s, _, _ in texts_of(w, False)}
    still = [t for t in texts_of(w) if t[0] not in changing]                    # in the dark look all words are drawn every time
    for name in [i.name for i in w.items] if k in (1.0, 2.0) else ["area strip", "tones", "page"]:
        w._told = w._over = w._focus = name
        w._keys = name.startswith("area")
        w._retell(False)
        used |= check(still + texts_of(w, False), w.LOOK)
    w.board.values.update(shown=False, party="off", strip=False, alert=False, next=False, scale=1.5, server="global")
    w.board.line = ("找到游戏，但没有画面", "off")
    for able in (True, False):
        w.board.able, w._told, w._over, w._sure = able, "private", None, 1.0
        w.refresh()
        used |= check(still + texts_of(w, False), w.LOOK)
    for family in {f for f, _ in used}:
        assert family in ink.FONTS and not missing(family, "".join(s for f, s in used if f == family)), "run tools/make_settings_art.py fonts"


def test_fonts_hold_every_text_of_the_program(make):
    """Also those that are not on the window in the other tests, and the status line, which app.py writes."""
    import sys

    sys.path.insert(0, str(ROOT / "tools"))
    import make_settings_art as art

    make(show=False)
    family = {file: name for name, file in ink.FONTS.items()}
    for file, signs in art.needed().items():
        gone = [c for c in missing(family[file], signs) if c not in art.ALWAYS]
        assert not gone, (file, "".join(gone), "run tools/make_settings_art.py fonts")
    assert not missing(ink.WRITTEN, scroll.BRUSHED)
    assert not missing(ink.SANS, "0123456789.ABCXYZabcxyz，。：「」…%") and not missing(ink.MEDIUM, "0123456789.，。：…")
    assert sum(f.stat().st_size for f in (ASSETS / "settings").rglob("*.*")) < 2_200_000


def test_what_is_read_out_says_which_one(make):
    w = make()
    heard = []
    for name in ("tone danger", "tone mark", "scale 0.7", "scale 1.25", "quit"):
        w._go(w._item(name))
        heard.append((w.accessibleName(), w.accessibleDescription()))
    w.press("quit")
    heard.append((w.accessibleName(), w.accessibleDescription()))
    assert len(set(heard)) == 6
    assert "危险" in heard[0][0] and "点名" in heard[1][1] and "70%" in heard[2][0] and "再点一次就退出" in heard[5][1]


def test_every_option_is_explained(make):
    w = make(note=("", "0.4.2"))
    assert {i.topic for i in w.items} == set(TELL) - {""}
    for item in w.items:
        head, state, _, text, hint = w._about(item)
        assert head and text and hint
    banned = ("测试版", "商业", "封号", "外挂")
    assert not any(word in json.dumps([TELL, scroll.TELL, scroll.SHORT, battlefield.SHORT, [p.lines for p in battlefield.SWITCH.values()]], ensure_ascii=False) for word in banned)


def test_it_fits_on_every_screen():
    from PySide6.QtCore import QSize

    for dpi, size, expected in ((96, (1366, 728), 728 / 830), (192, (5120, 2112), 2.0), (120, (1920, 1032), 1.2434), (96, (2560, 1400), 1.0), (240, (3840, 2100), 2.5)):
        k = Window.factor_for(dpi, QSize(*size))
        assert k == pytest.approx(expected, abs=0.01) and 1240 * k <= size[0] and 830 * k <= size[1] + 1e-6
