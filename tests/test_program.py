"""The whole program without a game: starts, takes every menu action, draws, and closes."""

import argparse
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


def test_a_second_of_fight_end_to_end(program):
    from wwmhud.capture import Shot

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
    assert scene.alert is not None and scene.alert.kind == "parry"
    assert [r.number for r in scene.party if r.marked_for is not None] == [5]
    assert "点名：5号" in scene.side
    assert all(p.isVisible() for p in program.panels.values())
    picture = program.panels["strip"].grab().toImage()
    assert picture.width() > 900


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
    program._set_panel("party", False)
    program._set_voice(False)
    program._save_moment()
    assert list((tmp_path / "captures").glob("*/understood.txt"))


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
