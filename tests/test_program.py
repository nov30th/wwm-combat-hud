"""The whole program without a game: starts, takes every menu action, draws, and closes."""

import argparse
import json
import os
import time
from pathlib import Path

os.environ["QT_QPA_PLATFORM"] = "offscreen"

import cv2
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
FIXTURES = ROOT / "tests" / "fixtures"


@pytest.fixture()
def program(tmp_path, monkeypatch):
    from PySide6.QtWidgets import QApplication

    from wwmhud import app as module

    monkeypatch.setattr(module, "DATA", tmp_path)
    monkeypatch.setattr(module.Capture, "start", lambda self: None)
    qt = QApplication.instance() or QApplication([])
    p = module.Program(qt, argparse.Namespace(screen=False, mute=True, always=True, seconds=0))
    yield p
    p.close()


def shots():
    """One second of a fight: fan in hand, a red prompt, a marked team-mate."""
    f = lambda n: cv2.imread(str(FIXTURES / f"{n}.png"))  # noqa: E731
    regions = {"skills": f("skills_fan_q7_flute24"), "buffs": f("buffs_eight"), "prompt": f("prompt_red"), "boss": f("boss_full"), "party": f("party_marked5")}
    return regions


def test_the_call_panel_never_covers_the_games_own_words(program):
    from wwmhud.tracker import Scene

    panel, places = program.panels["alert"], []
    for low in (False, True):
        panel.show_scene(Scene(0.0, low=low))
        panel.place((0, 0, 3840, 2160), 1.0)
        places.append(panel.y())
    assert places[0] > 575 and places[1] > 775      # where the instruction ends, at either height


def test_a_second_of_fight_end_to_end(program, tmp_path):
    from wwmhud.capture import Shot

    for _ in range(400):                             # on a busy machine the text recognition takes seconds to load
        if any("text recognition ready" in f.read_text(encoding="utf-8") for f in (tmp_path / "logs").glob("*.log")):
            break
        time.sleep(0.05)
    regions = shots()
    program.capture.area, program.capture.mode = (0, 0, 3840, 2160), "window"
    for _ in range(30):
        program.engine.submit(Shot(time.monotonic(), dict(regions)))
        time.sleep(0.05)
        program.tick()
    scene, _ = program.engine.scene(time.monotonic())
    assert scene.visible
    q = next(c for c in scene.cells if (c.group, c.key) == ("hand0", "Q"))
    assert q.state == "cooldown" and 5.5 < q.left < 8
    assert scene.alert is not None and scene.alert.call == "去首领点数的地 卸"
    assert [r.number for r in scene.party if r.marked_for is not None] == [5]
    assert "点名：5号" in scene.side
    assert all(p.isVisible() for p in program.panels.values())
    picture = program.panels["strip"].grab().toImage()
    assert picture.width() > 900


def test_the_overlay_shows_the_players_own_keys(program):
    from wwmhud.capture import Shot

    program.capture.area, program.capture.mode = (0, 0, 3840, 2160), "window"
    for _ in range(10):                              # a loading screen says nothing about the keys
        program.engine.submit(Shot(time.monotonic(), {"skills": cv2.imread(str(FIXTURES / "skills_loading_screen.png"))}))
        time.sleep(0.05)
    assert not program.engine._plates and not program.engine._plates_at
    skills = cv2.imread(str(FIXTURES / "skills_sword_again.png"))
    wanted = {"1", "2", "3", "4", "5", "R", "F1", "F2", "F3", "F4"}
    for _ in range(300):                             # a few seconds; longer only on a busy machine
        program.engine.submit(Shot(time.monotonic(), {"skills": skills}))
        time.sleep(0.05)
        program.tick()
        cells = program.engine.scene(time.monotonic())[0].cells
        if {c.label for c in cells} == wanted:
            break
    assert {c.label for c in cells} == wanted
    assert next(c for c in cells if (c.group, c.key) == ("mystic<", "4")).state == "cooldown"
    assert program.panels["strip"].grab().toImage().width() > 900


def test_both_wheels_are_drawn_with_their_keys_and_inside_the_panel(program):
    from PySide6.QtGui import QImage, QPainter

    from wwmhud.tracker import Cell, Scene
    from wwmhud.ui import paint

    white = np.full((120, 120, 3), 250, np.uint8)

    def drawn(cells):
        image = QImage(paint.STRIP[2], paint.STRIP[3], QImage.Format.Format_ARGB32)
        image.fill(0)
        p = QPainter(image)
        paint.strip(p, Scene(100.0, True, cells))
        p.end()
        return np.frombuffer(image.constBits(), np.uint8).reshape(image.height(), image.width(), 4)[..., 3].copy()

    def cells(label, groups=("mystic<", "mystic")):  # all of them have just become ready, when they are drawn largest
        return [Cell(key, group, "ready", picture=white, popped_at=100.0, label=label) for group in groups for key in "1234"]

    both = drawn(cells("F4"))
    left, right = both[:, : both.shape[1] // 2], both[:, both.shape[1] // 2 :]
    assert (left > 200).any() and (right > 200).any()
    assert max(both[0].max(), both[-1].max(), both[:, 0].max(), both[:, -1].max()) < 60       # nothing is cut off
    named, bare = (drawn([Cell("1", "mystic<", "cooldown", 5.0, label=label)]) for label in ("R", ""))
    assert (named != bare).sum() > 100
    assert not (drawn(cells("", ("mystic",))) == drawn(cells("", ("mystic<", "mystic")))).all()


def test_menu_actions(program, tmp_path):
    program.capture.area = (100, 50, 2560, 1440)
    program._set_scale(1.25)
    program.tick()
    strip = program.panels["strip"]
    assert strip.width() == pytest.approx(1060 * 1440 / 2160 * 1.25, abs=2)
    middle = strip.x() + strip.width() / 2
    assert middle == pytest.approx(100 + 1280, abs=3)                # stays centred on the game, not on the screen
    program._set_moving(True)
    assert strip.isVisible()
    strip.offset = (40, -25)
    program._set_moving(False)
    program.tick()
    assert (tmp_path / "settings.json").exists()
    assert program.settings.values["offsets"]["strip"] == [40, -25]
    program._set_panel("alert", False)
    program._set_voice(False)


def test_whose_health_is_shown_is_chosen_in_the_menu(program, tmp_path):
    from wwmhud.capture import Shot
    from wwmhud.layout import PARTY_ROW_Y

    menu = next(a.menu() for a in program.menu.actions() if a.text() == "小队血量条")
    choices = {a.text().split("：")[0]: a for a in menu.actions()}
    assert list(choices) == ["自动", "全队", "只显示自己", "不显示"]
    assert [name for name, a in choices.items() if a.isChecked()] == ["自动"]
    program.capture.area, program.capture.mode = (0, 0, 3840, 2160), "window"
    panel, seen = program.panels["party"], {}
    regions = shots()
    for x in range(180, 400, 12):                    # the names are blacked out in the picture; the player's own is orange
        regions["party"][PARTY_ROW_Y[0] - 64 : PARTY_ROW_Y[0] - 34, x : x + 6] = (60, 150, 235)
    for name in ("自动", "全队", "只显示自己", "不显示"):
        choices[name].trigger()
        for _ in range(12):                          # a healer in a party of five
            program.engine.submit(Shot(time.monotonic(), dict(regions)))
            time.sleep(0.05)
            program.tick()
        seen[name] = len(panel.scene.party) if panel.isVisible() else None
        assert [n for n, a in choices.items() if a.isChecked()] == [name]
    assert seen == {"自动": 5, "全队": 5, "只显示自己": 1, "不显示": None}
    assert json.loads((tmp_path / "settings.json").read_text(encoding="utf-8"))["party"] == "off"


def test_a_party_list_switched_off_in_an_older_version_stays_off(tmp_path):
    from wwmhud.app import Settings

    (tmp_path / "settings.json").write_text(json.dumps({"hidden": ["alert", "party"], "scale": 1.25}), encoding="utf-8")
    values = Settings(tmp_path / "settings.json").values
    assert (values["party"], values["hidden"], values["scale"]) == ("off", ["alert"], 1.25)
    assert Settings(tmp_path / "none.json").values["party"] == "auto"


def test_a_saved_moment_reaches_back_before_the_click(program, tmp_path):
    from wwmhud.capture import Shot

    program.capture.area, program.capture.mode = (0, 0, 3840, 2160), "window"
    for _ in range(26):
        program.engine.submit(Shot(time.monotonic(), dict(shots())))
        time.sleep(0.05)
    target = program.engine.save_moment(tmp_path / "captures")
    for _ in range(60):
        if (target / "understood.txt").exists():
            break
        time.sleep(0.05)
    assert "party 5" in (target / "understood.txt").read_text(encoding="utf-8")
    assert len(list(target.glob("*_ago_party.jpg"))) >= 2 and (target / "now_skills.png").exists()


def test_a_moved_panel_stays_where_it_is_dropped(program):
    from PySide6.QtCore import QPoint, QPointF

    class Mouse:
        def __init__(self, x):
            self.x = x

        def globalPosition(self):  # noqa: N802 - Qt name
            return QPointF(QPoint(self.x, 700))

    for size, scale in (((0, 0, 3840, 2160), 1.25), ((0, 0, 2560, 1440), 1.0), ((0, 0, 1920, 1080), 0.7)):
        program.capture.area = size
        program._set_scale(scale)
        strip = program.panels["strip"]
        strip.offset = (0, 0)
        program.tick()
        program._set_moving(True)
        before = strip.x()
        strip.mousePressEvent(Mouse(500))
        for x in range(500, 801, 7):
            strip.mouseMoveEvent(Mouse(x))
        dropped = strip.x()
        program._set_moving(False)
        program.tick()
        assert dropped - before == pytest.approx(300, abs=8) and strip.x() == pytest.approx(dropped, abs=2)


def test_scaled_picture_reads_the_same():
    from wwmhud.capture import cut_regions
    from wwmhud.layout import SKILLS
    from wwmhud.reader import HudReader

    screen = np.zeros((2160, 3840, 3), np.uint8)
    screen[SKILLS.y : SKILLS.y + SKILLS.h, SKILLS.x : SKILLS.x + SKILLS.w] = cv2.imread(str(FIXTURES / "skills_fan_q7_flute24.png"))
    reader = HudReader(ROOT / "assets")
    for size in ((2560, 1440), (3200, 1800)):
        small = cv2.resize(screen, size, interpolation=cv2.INTER_AREA)
        s = reader.slots.read(cut_regions(small, (0, 0, *size), {"skills"})["skills"])
        assert s.slots["Q"].number.value == 7 and s.slots["4"].number.value == 24, size


def test_recordings_show_the_overlay_unless_asked_otherwise(program):
    assert program.settings.values["hide_in_recordings"] is False
    assert not any(p.private for p in program.panels.values())
    program._set_private(True)
    program._set_moving(True)                        # rebuilds the windows; the choice must survive
    program._set_moving(False)
    assert all(p.private for p in program.panels.values())
    program._set_private(False)
    assert not any(p.private for p in program.panels.values())
