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

from wwmhud import __version__

ROOT = Path(__file__).resolve().parent.parent
FIXTURES = ROOT / "tests" / "fixtures"


@pytest.fixture()
def program(tmp_path, monkeypatch):
    from PySide6.QtWidgets import QApplication

    from wwmhud import app as module

    monkeypatch.setattr(module, "DATA", tmp_path)
    monkeypatch.setattr(module.Capture, "start", lambda self: None)
    monkeypatch.setattr(module, "newest", lambda: None)                  # no test ever asks the network
    qt = QApplication.instance() or QApplication([])
    p = module.Program(qt, argparse.Namespace(screen=False, mute=True, always=True, seconds=0))
    yield p
    p.close()


def shots():
    """One second of a fight: fan in hand, a red prompt, a marked team-mate."""
    f = lambda n: cv2.imread(str(FIXTURES / f"{n}.png"))  # noqa: E731
    regions = {"skills": f("skills_fan_q7_flute24"), "buffs": f("buffs_eight"), "prompt": f("prompt_red"), "boss": f("boss_full"), "party": f("party_marked5")}
    return regions


def over_the_words(program, size, scale=1.0, low=False, letters=15, **scene):
    """How dense the overlay is (0 to 255) where the game writes its prompt, and right above and below that."""
    from PySide6.QtGui import QImage

    from wwmhud.layout import LINE_CX, LINE_Y, PROMPT
    from wwmhud.tracker import Scene

    screen = np.zeros((size[1], size[0]), np.uint8)
    panel = program.panels["alert"]
    program.capture.area = (0, 0, *size)
    program._set_scale(scale)
    panel.show_scene(Scene(100.0, True, low=low, **scene))
    panel.place(program.capture.area, scale, program.capture.mode != "monitor" or panel.unseen)
    image = panel.grab().toImage().convertToFormat(QImage.Format.Format_ARGB32)
    drawn = np.frombuffer(image.constBits(), np.uint8).reshape(image.height(), image.width(), 4)[..., 3]
    x, y = max(0, panel.x()), panel.y()
    part = drawn[: size[1] - y, x - panel.x() :][:, : size[0] - x]
    screen[y : y + part.shape[0], x : x + part.shape[1]] = part
    left, top, width, _ = PROMPT.on(*size)
    unit, line = width / PROMPT.w, LINE_Y[low]

    def box(x0, x1, y0, y1):
        return screen[round(top + (line + y0) * unit) : round(top + (line + y1) * unit), round(left + (LINE_CX + x0) * unit) : round(left + (LINE_CX + x1) * unit)]

    words = [box(-384, 384, -102, -24), box(-432, 432, -8, 8), box(-24 * letters, 24 * letters, 80, 138)]      # nine letters, the line, the instruction
    return words, box(-700, 700, -200, -122), box(-700, 700, 178, 430)


SIZES = [(3840, 2160), (2560, 1440), (1920, 1080), (2560, 1600), (3440, 1440)]


def known(letters=15, **more):
    from wwmhud.tracker import Alert, Words

    return {"alert": Alert("去首领点数的地 卸", "首领头顶几点去几号地", "parry", "windup", 3.2, 5.0, 90.0), "words": Words(True, line=letters), **more}


@pytest.mark.parametrize("size", SIZES)
def test_a_known_prompt_is_hidden_and_the_view_below_stays_free(program, size):
    for low in (False, True):
        for letters in (6, 15, 20):
            words, above, below = over_the_words(program, size, low=low, letters=letters, **known(letters), side=["点名：3号"])
            assert min(w.min() for w in words) >= 250, (low, letters)
            assert above.max() == 0 and below.max() == 0


def test_the_size_chosen_in_the_menu_changes_the_call_but_not_what_it_hides(program):
    for scale in (0.7, 0.85, 1.25, 1.5):
        words, above, below = over_the_words(program, (3840, 2160), scale, **known())
        assert min(w.min() for w in words) >= 250 and above.max() == 0
        assert (below.max() > 0) == (scale > 1.1)


@pytest.mark.parametrize("size", SIZES)
def test_words_nobody_knows_stay_readable(program, size):
    from wwmhud.tracker import Alert, Words

    strange = Alert("躲开", "小心首领横扫，注意躲避！", "dodge", "windup", 3.2, 5.0, 90.0)
    for scale in (0.7, 1.0, 1.5):
        for scene in ({"alert": strange}, {"alert": strange, "side": ["点名：3号"]}, {"side": ["点名：3号"]}):
            words, above, below = over_the_words(program, size, scale, words=Words(False), **scene)
            assert max(w.max() for w in words) == 0 and above.max() == 0
            assert below.max() > 150                 # the call stands right under them
    words, _, below = over_the_words(program, size, words=Words(True, line=15), side=["点名：3号"])
    assert max(w.max() for w in words) == 0 and below.max() > 150       # the hit is over: nothing left to say instead


def test_nothing_stands_over_the_bosss_head_when_the_prompt_asks_for_his_dice(program):
    from wwmhud.tracker import Alert, Words

    first = Alert("连卸三次", "首领头顶三个点数从左到右，几点去几号地", "parry", "windup", 3.2, 9.3, 90.0, look=True)
    later = Alert("看下一个点数 再卸", "", "parry", "windup", 2.0, 2.5, 99.0, look=True)
    other = Alert("砸下来瞬间卸", "条满后约一秒才砸到，别卸早了", "parry", "windup", 0.8, 1.1, 99.0)
    words = Words(False, line=13)
    for scene in ({"alert": first, "words": words}, {"alert": other, "words": words}, {"alert": later}):       # the dice outlast the words
        words, above, below = over_the_words(program, (3840, 2160), **scene)
        assert max(w.max() for w in words) == 0 and above.max() == 0 and below.max() > 150


def test_nothing_is_left_behind_when_a_call_goes(program):
    """Errors while drawing are only printed by Qt, and pictures then pile up on each other."""
    from PySide6.QtGui import QImage, QPainter

    from wwmhud.tracker import Scene, Words
    from wwmhud.ui import paint

    for scene in (Scene(100.0, True), Scene(100.0, True, words=Words(True, line=15)), Scene(100.0, True, words=Words(False))):
        for over in (True, False):
            image = QImage(1400, 470, QImage.Format.Format_ARGB32)
            image.fill(0)
            p = QPainter(image)
            paint.alert(p, scene, over=over)
            p.end()
            assert not np.frombuffer(image.constBits(), np.uint8).any()
    words, above, below = over_the_words(program, (3840, 2160), words=Words(True, line=15))
    assert max(part.max() for part in (*words, above, below)) == 0


def test_a_very_long_title_is_hidden_as_well(program):
    from wwmhud.prompts import PromptBook
    from wwmhud.tracker import Alert, Words

    meaning = PromptBook(ROOT / "assets" / "prompts.json").explain("", "本体虚影，各送一货！", 1.0)
    alert = Alert(meaning.call, meaning.tip, meaning.kind, "windup", 60.0, 81.0, 90.0)
    over_the_words(program, (3840, 2160), alert=alert, words=Words(True, meaning.wide, 10))
    panel = program.panels["alert"]
    picture = panel.grab().toImage()
    ends = [picture.pixelColor(1919 + side * 600 - panel.x(), y - panel.y()).alpha() for side in (-1, 1) for y in (330, 355, 390)]
    assert min(ends) >= 250                          # 立契通货·铃铛香炉与金丝绣球 reaches 604 pixels to both sides


def test_the_overlay_does_not_hide_from_itself_what_it_reads(program):
    """A picture of the whole screen shows the overlay too, unless Windows leaves it out of all pictures."""
    program.capture.mode, panel = "monitor", program.panels["alert"]
    for scene in (known(), {"alert": known()["alert"]}):
        words, above, below = over_the_words(program, (3840, 2160), **scene)
        assert max(w.max() for w in words) == 0 and above.max() == 0 and below.max() > 150
    panel.unseen = True
    assert min(w.min() for w in over_the_words(program, (3840, 2160), **known())[0]) >= 250
    panel.unseen, program.capture.mode = False, "window"
    assert min(w.min() for w in over_the_words(program, (3840, 2160), **known())[0]) >= 250


def test_the_games_letters_do_not_show_through_the_glass(program):
    from PySide6.QtGui import QImage, QPainter

    from wwmhud.ui import paint

    prompt = cv2.imread(str(FIXTURES / "prompt_red.png"))
    glass = paint._glass(paint.ground_of(prompt), 0, 1400, 440, 270)
    screen = np.full((500, 1400, 4), 255, np.uint8)
    screen[: prompt.shape[0] - 20, 180:1220, :3] = prompt[20:, :][:500]
    before = screen[..., :3].astype(int).copy()
    image = QImage(screen.data, 1400, 500, 5600, QImage.Format.Format_RGB32)
    p = QPainter(image)
    p.drawImage(0, 0, glass.scaled(glass.width() * 4, glass.height() * 4))
    p.end()
    after = screen[..., :3].astype(int)
    detail = lambda f: float(np.abs(np.diff(f[14:266, 262:1138], axis=1)).max(axis=2).max())  # noqa: E731
    assert detail(before) > 120 and detail(after) < 12
    assert after[14:266, 262:1138].max() < 100       # dark enough for white letters


def test_a_call_that_was_moved_by_hand_stays_there_and_hides_nothing(program, tmp_path):
    from wwmhud.app import Settings

    path = tmp_path / "settings.json"
    path.write_text(json.dumps({"offsets": {"alert": [300, 120], "strip": [5, 6]}}), encoding="utf-8")      # up to 0.3.5
    old = Settings(path)
    assert old.values["offsets"] == {"alert": [300, 120 + 284], "strip": [5, 6]}
    old.save()
    assert Settings(path).values["offsets"]["alert"] == [300, 404]      # only once
    path.write_text(json.dumps({"offsets": {"alert": [0, 0]}}), encoding="utf-8")
    assert Settings(path).values["offsets"]["alert"] == [0, 0]          # never moved: the new place
    panel = program.panels["alert"]
    panel.offset = (300, 404)
    words, _, _ = over_the_words(program, (3840, 2160), **known())
    assert not panel.over and max(w.max() for w in words) == 0
    panel.offset = (0, 0)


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


def test_the_program_says_who_made_it_and_which_version_it_is(program):
    from wwmhud import __author__, __version__

    assert __author__ == "HOHO``"
    program.tick()
    for text in (program.menu.actions()[0].text(), program.tray.toolTip(), (ROOT / "README.md").read_text(encoding="utf-8")[:80]):
        assert __author__ in text and __version__ in text, text


@pytest.mark.parametrize("found,told", [("99.0.0", True), (__version__, False), ("0.0.9", False), (None, False)])
def test_a_newer_version_is_told_once_and_a_click_opens_the_page(program, monkeypatch, found, told):
    from wwmhud import app as module, update

    messages, opened = [], []
    monkeypatch.setattr(module, "newest", lambda: found)
    monkeypatch.setattr(module.os, "startfile", opened.append)
    monkeypatch.setattr(program.tray, "showMessage", lambda title, text, icon, ms: messages.append(title))
    program._look_for_newer(waits=(0,))
    for _ in range(3):
        program._checked = 0.0                       # two seconds have gone by
        program.tick()
    assert messages == ([f"有新版 {found}"] if told else [])
    assert program.newer_item.isVisible() == told and opened == []       # nothing opens by itself
    program.tray.messageClicked.emit()
    assert opened == ([update.PAGE] if told else [])
    if told:
        assert found in program.newer_item.text()
        program.newer_item.trigger()
        assert opened == [update.PAGE] * 2
        program._save_moment()
        program.tray.messageClicked.emit()           # a click on another message has nothing to do with it
        assert opened == [update.PAGE] * 2


def test_without_a_network_it_asks_again_later_and_bothers_nobody(program, monkeypatch):
    from wwmhud import app as module

    answers = [OSError("no network"), OSError("no network"), "99.0.0", "never asked for"]

    def ask():
        answer = answers.pop(0)
        if isinstance(answer, OSError):
            raise answer
        return answer

    monkeypatch.setattr(module, "newest", ask)
    program._look_for_newer(waits=(0, 0, 0, 0))
    assert program.newer == "99.0.0" and answers == ["never asked for"]


def test_looking_for_a_newer_version_can_be_switched_off(program, tmp_path, monkeypatch):
    from wwmhud import app as module

    asked = []
    monkeypatch.setattr(module, "newest", lambda: asked.append(1))
    item = next(a for a in program.menu.actions() if a.text() == "启动时查有没有新版")
    assert item.isChecked()
    item.trigger()
    program._look_for_newer(waits=(0, 0))
    item.trigger()
    program._closing.set()                           # nor is anything asked once the program is closed
    program._look_for_newer(waits=(0, 0))
    item.trigger()
    assert asked == [] and json.loads((tmp_path / "settings.json").read_text(encoding="utf-8"))["updates"] is False


def test_the_countdown_can_be_switched_off(program):
    said = []
    program.voice.say, program._in_view = said.append, True
    for on, expected in ((True, ["三", "二", "一", "#tick", "#beep"]), (False, ["#beep", "#beep"])):
        said.clear()
        program._set_countdown(on)
        program._speak(["三", "二", "一", "#tick", "#beep"])
        assert said == expected


def test_what_is_closed_is_neither_shown_nor_read_nor_heard(program, tmp_path):
    from wwmhud.capture import Shot

    menu = {a.text().split("（")[0]: a for a in program.menu.actions()}
    areas = {"strip": menu["技能区"], "alert": menu["Boss 提示区"], "next": menu["后续技能区"]}
    assert all(a.isChecked() for a in areas.values())
    program.capture.area, program.capture.mode = (0, 0, 3840, 2160), "window"
    regions, said, count = shots(), [], [0]
    program.voice.say, program._in_view = said.append, True

    def play(pictures=24):
        """As the capture does it: only what is wanted is cut out."""
        said.clear()
        read = set()
        for _ in range(pictures):
            count[0] += 1
            cut = {n: regions[n] for n, every in program.capture.paces().items() if every and n in regions and count[0] % every == 0}
            read |= set(cut)
            if cut:
                program.engine.submit(Shot(time.monotonic(), cut))
            time.sleep(0.04)
            program.tick()
        return read, {n for n, p in program.panels.items() if p.isVisible()}

    play(20)
    read, seen = play()
    assert read == set(regions) and {"strip", "alert"} <= seen
    areas["alert"].trigger()
    read, seen = play()
    assert "alert" not in seen and "strip" in seen and not said and "prompt" in read               # the next attack is still wanted
    areas["next"].trigger()
    read, seen = play()
    assert "prompt" not in read and "skills" in read and "strip" in seen and not said
    assert program.engine.tracker.banners.current is None and not {"prompt", "field"} & set(program.engine.newest)
    areas["strip"].trigger()
    program._set_party("off")
    assert not any(program.engine.paces.values()) and play() == (set(), set())
    assert program.engine.tracker.members == []
    assert json.loads((tmp_path / "settings.json").read_text(encoding="utf-8"))["hidden"] == ["alert", "next", "strip"]
    target = program.engine.save_moment(tmp_path / "captures")        # an old picture would only mislead
    for _ in range(60):
        if (target / "understood.txt").exists():
            break
        time.sleep(0.05)
    assert not list(target.glob("now_*.png"))
    areas["alert"].trigger()
    play(8)
    read, seen = play()
    assert {"prompt", "boss", "party", "skills"} <= read and seen == {"alert"} and program.panels["alert"].scene.alert is not None


def test_what_was_closed_the_last_time_is_not_read_from_the_start(tmp_path, monkeypatch, program):
    from wwmhud import app as module

    monkeypatch.setattr(module, "DATA", tmp_path / "again")
    (tmp_path / "again").mkdir()
    (tmp_path / "again" / "settings.json").write_text(json.dumps({"hidden": ["alert", "next"], "party": "off"}), encoding="utf-8")
    again = module.Program(program.app, argparse.Namespace(screen=False, mute=True, always=True, seconds=0))
    paces = again.capture.paces()
    again.close()
    assert again.engine.tracker.open == {"strip"} and paces["skills"] == 1 and not any(paces[n] for n in ("prompt", "meter", "field"))


def test_the_scene_itself_is_read_when_something_has_to_be_found_there(program, monkeypatch):
    from wwmhud.capture import Shot

    assert program.capture.paces()["field"] == 0
    monkeypatch.setattr(program.engine.tracker, "looking", lambda t: "dice")
    program.engine.submit(Shot(time.monotonic(), {"skills": shots()["skills"]}))
    for _ in range(100):
        if program.engine.look:
            break
        time.sleep(0.02)
    time.sleep(0.05)
    assert program.engine.look == "dice" and program.capture.paces()["field"] == 2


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


def test_the_next_attacks_have_a_panel_of_their_own(program):
    from PySide6.QtGui import QImage

    from wwmhud.course import Coming
    from wwmhud.tracker import Scene

    program.capture.area, program.capture.mode = (0, 0, 3840, 2160), "window"
    panel = program.panels["next"]

    def drawn(*attacks):
        panel.place(program.capture.area, 1.0)
        panel.show_scene(Scene(100.0, True, coming=[Coming(*a) for a in attacks]))
        image = panel.grab().toImage().convertToFormat(QImage.Format.Format_ARGB32)
        return np.frombuffer(image.constBits(), np.uint8).reshape(image.height(), image.width(), 4)[..., 3].copy()

    bars = drawn(("躲扇形", "dodge", 12.4, 22, True), ("送货 搬炸弹", "interact", 37, 24, True), ("名字特别特别特别长的机制", "move", 0, 50, True), ("第四招", "move", 60, 20, False))
    assert [bool(bars[y, 60:300].min() > 80) for y in (38, 77, 104, 134, 160)] == [True, False, True, False, True]      # three bars with gaps between them
    assert not bars[:, :3].any() and not bars[:, -3:].any() and not bars[-10:].any()                                   # nothing is cut off
    assert not drawn().any()
    program._set_panel("next", False)
    program.tick()
    assert not panel.isVisible()


def test_the_log_looks_at_the_order_of_attacks_only_while_nobody_moves_it():
    """The words are read on another thread, and they say where the fight is."""
    from threading import Lock
    from types import SimpleNamespace

    from wwmhud.app import Engine

    engine, locked = Engine.__new__(Engine), []
    engine.lock, engine._told, engine.log = Lock(), {}, lambda line: None
    course = SimpleNamespace(since=1.0, coming=lambda t, count=3: locked.append(engine.lock.locked()) or [])
    engine.tracker = SimpleNamespace(course=course, dice=None, bombs_clock=None, bombs=SimpleNamespace(end=None))
    engine._log_scene(5.0)
    assert locked == [True]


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
