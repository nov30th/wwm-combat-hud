"""What the prompts mean, for known and unknown bosses."""

from pathlib import Path

import numpy as np
import pytest

from wwmhud.prompts import PromptBook

BOOK = PromptBook(Path(__file__).resolve().parent.parent / "assets" / "prompts.json")


@pytest.mark.parametrize(
    "text,kind",
    [
        ("小心首领横扫，及时卸势！", "parry"),
        ("快速远离首领！", "move"),
        ("躲避地面火焰！", "dodge"),
        ("击破石像，打断首领！", "attack"),
        ("Deflect the incoming attack!", "parry"),
        ("Stay away from the boss!", "move"),
        ("Dodge the falling rocks!", "dodge"),
        ("第二阶段即将开始", "info"),
    ],
)
def test_a_boss_never_seen_before(text, kind):
    assert BOOK.explain("某招", text, 1.0).kind == kind


def test_known_line_with_a_misread_letter():
    m = BOOK.explain("千手一易", "用散盅盖住骰子，防止被修改！", 0.8)
    assert m.call == "盖骰子" and m.text == "用骰盅盖住骰子，防止被修改！"


def test_lines_that_differ_by_one_word_are_not_mixed_up():
    assert BOOK.explain("", "去首领点数对应区域卸势首领攻击", 1).call != BOOK.explain("", "去头顶点数对应区域卸势首领攻击", 1).call
    # smeared where the two differ: say what is certain, not a guess
    assert BOOK.explain("", "去点点数对应区域卸势首领攻击", 0.8).call in ("卸势", "连卸三次")


def test_unsure_text_stays_silent():
    assert BOOK.explain("某招", "躲避地面火焰！", 0.6).say == ""


def test_words_that_were_covered_at_first_are_still_spoken_in_time():
    from wwmhud.timers import Banner
    from wwmhud.tracker import Tracker

    root = Path(__file__).resolve().parent.parent
    line = "去点数对应区域卸势首领攻击"

    def spoken(read_after: float) -> list[str]:
        t = Tracker(root / "assets")
        b = Banner(1, "red", 100.0, None, None, None, points=[(100.0, 0.0)])
        t.banners.current = b
        t.set_text(b, "三军落帅", line, 1.0, 100.0 + read_after)
        return [s for _, s in t.take_sounds()]

    assert spoken(0.1) == ["连卸三次"]
    assert spoken(4.0) == ["连卸三次"]          # 9.3 s wind-up: five seconds left, still worth saying
    assert spoken(8.9) == []                    # too late to help


def test_one_line_under_two_titles_means_two_things():
    first, second = BOOK.explain("天罗", "注意躲避！", 1), BOOK.explain("意行颠倒", "注意躲避！", 1)
    assert first.call != second.call and first.key != second.key
    assert first.then is not None and "进圈" in first.then.call
    assert BOOK.explain("", "注意躲避！", 1).call == "躲开"        # title unreadable: only what is certain
    assert BOOK.needs_title("注意躲避！", 1) and not BOOK.needs_title("注意卸势！", 1)


def play(tracker, title, text, wind_up, burn, start=100.0, until=20.0, step=1 / 15):
    """One boss prompt as the readers would report it: the line grows, burns back, and the banner goes."""
    from wwmhud.reader import HudReading
    from wwmhud.vision.boss import BossReading
    from wwmhud.vision.prompt import PromptReading

    letters = np.zeros((70, 940, 3), np.uint8)
    letters[20:50, 200:700:7] = 255
    shown, said = [], []
    for i in range(int(until / step)):
        t = start + i * step
        age = t - start
        banner = None
        if age < wind_up + burn:
            reach = age / wind_up if age < wind_up else 1 - (age - wind_up) / 7
            banner = PromptReading("gold", min(1.0, reach), age >= wind_up, letters, letters)
        r = HudReading(t, prompt=banner, prompt_read=True, boss=BossReading(0.9, 0.9, False), boss_read=True)
        fresh = tracker.update(r)
        if fresh is not None:
            tracker.set_text(fresh, title, text, 1.0, t)
        said += [(round(at - start, 1), what) for at, what in tracker.take_sounds()]
        alert = tracker.scene(t).alert
        shown.append((age, alert.call if alert else None, alert.left if alert else None))
    return shown, said


@pytest.fixture()
def tracker():
    from wwmhud.tracker import Tracker

    return Tracker(Path(__file__).resolve().parent.parent / "assets")


def test_the_second_hit_is_counted_down_after_the_banner_is_gone(tracker):
    shown, said = play(tracker, "算无遗策", "跳过扩散环，留意铜镜！", 4.0, 1.5)
    late = [(age, left) for age, call, left in shown if call == "第二波 慢点跳"]
    assert late[0][0] == pytest.approx(4.0, abs=0.2) and late[-1][0] == pytest.approx(9.7, abs=0.2)
    assert all(left == pytest.approx(9.4 - age, abs=0.2) for age, left in late if age < 9.3)
    assert ("#beep" in [w for at, w in said if 8.2 < at < 8.7]) and ("还有第二波" in [w for at, w in said if 3.8 < at < 4.3])


def test_out_first_then_in(tracker):
    shown, said = play(tracker, "天罗", "注意躲避！", 6.8, 1.5)
    calls = {call for age, call, _ in shown if 0.5 < age < 6.5}
    assert calls == {"先出圈"}
    assert {call for age, call, _ in shown if 7.0 < age < 8.0} == {"马上进圈"}
    assert [w for at, w in said if 6.6 < at < 7.1] == ["进圈"]


def test_a_prompt_broken_off_has_no_second_stage(tracker):
    from wwmhud.reader import HudReading
    from wwmhud.vision.boss import BossReading

    play(tracker, "天罗", "注意躲避！", 6.8, 0.0, until=3.0)
    for i in range(120):
        t = 103.0 + i / 15
        tracker.update(HudReading(t, prompt=None, prompt_read=True, boss=BossReading(0.9, 0.9, False), boss_read=True))
        assert tracker.scene(t).alert is None or t < 103.6
    assert "进圈" not in [w for _, w in tracker.take_sounds()]


def test_a_clear_title_saves_half_covered_words():
    assert BOOK.explain("地网", "注意跳跌骡避！", 0.7).text == "注意跳跃躲避！"
    assert BOOK.explain("算无遗策", "跳过扩散xx留意xx", 0.7).text == "跳过扩散环，留意铜镜！"
    assert BOOK.explain("算无遗策", "一二三四五六七", 0.7).text == "一二三四五六七"     # nothing in common: no guess


def test_a_flash_at_the_full_line_does_not_start_the_prompt_over(tracker):
    from wwmhud.reader import HudReading
    from wwmhud.vision.boss import BossReading
    from wwmhud.vision.prompt import PromptReading

    letters = np.zeros((70, 940, 3), np.uint8)
    letters[20:50, 200:700:7] = 255
    said = []
    for i in range(int(12 * 15)):
        t, age = 100 + i / 15, i / 15
        banner = None
        if age < 6.8 or 7.6 < age < 8.6:                                 # gone for 0.8 s, back while it burns down
            banner = PromptReading("gold", age / 6.8 if age < 6.8 else 0.8 - (age - 7.6) * 0.6, age > 6.8, letters, letters)
        fresh = tracker.update(HudReading(t, prompt=banner, prompt_read=True, boss=BossReading(0.9, 0.9, False), boss_read=True))
        if fresh is not None:
            tracker.set_text(fresh, "天罗", "注意躲避！", 1.0, t)
        said += [w for _, w in tracker.take_sounds()]
        if 7.7 < age < 8.5:
            assert tracker.scene(t).alert.call == "马上进圈"
    assert said.count("出圈") == 1 and said.count("进圈") == 1


def test_what_everybody_must_dodge_stays_on_top(tracker):
    from wwmhud.reader import HudReading
    from wwmhud.vision.boss import BossReading
    from wwmhud.vision.prompt import PromptReading

    def letters(step):
        out = np.zeros((70, 940, 3), np.uint8)
        out[20:50, 200:700:step] = 255
        return out

    for i in range(int(11 * 15)):
        t, age = 100 + i / 15, i / 15
        banner = None
        if age < 5.0:
            banner = PromptReading("gold", min(1.0, age / 4), age > 4, letters(7), letters(7))
        elif 6 < age < 9.9:
            banner = PromptReading("gold", (age - 6) / 20, False, letters(11), letters(11))
        fresh = tracker.update(HudReading(t, prompt=banner, prompt_read=True, boss=BossReading(0.9, 0.9, False), boss_read=True))
        if fresh is not None:
            tracker.set_text(fresh, *(("算无遗策", "跳过扩散环，留意铜镜！") if age < 5 else ("奇鼠清账", "穿飞天镜甩开奇鼠！")), 1.0, t)
        scene = tracker.scene(t)
        if 6.15 < age < 6.35:
            assert scene.alert.call == "点名 躲老鼠" and any("第二波" in s for s in scene.side)
        if 6.7 < age < 9.3:
            assert scene.alert.call == "第二波 慢点跳" and any("躲老鼠" in s for s in scene.side)


def test_a_title_that_is_still_fading_in_is_waited_for(tracker):
    from wwmhud.reader import HudReading
    from wwmhud.vision.boss import BossReading
    from wwmhud.vision.prompt import PromptReading

    letters = np.zeros((70, 940, 3), np.uint8)
    letters[20:50, 200:700:7] = 255
    said, banner = [], None
    titles = {0.10: "", 0.17: "大岁", 0.24: "天罗"}
    for i in range(15):
        age = i * 0.0333
        fresh = tracker.update(HudReading(100 + age, prompt=PromptReading("gold", age / 6.8, False, letters, letters), prompt_read=True, boss=BossReading(0.9, 0.9, False), boss_read=True))
        banner = fresh or banner
        for at in [a for a in titles if a <= age]:
            tracker.set_text(banner, titles.pop(at), "注意躲避！", 1.0, 100 + age, final=False)
        said += [w for _, w in tracker.take_sounds()]
    assert said == ["出圈"] and tracker.scene(100.5).alert.call == "先出圈"


def test_a_title_that_never_shows_still_gets_a_warning_and_a_late_one_corrects_it(tracker):
    from wwmhud.reader import HudReading
    from wwmhud.vision.boss import BossReading
    from wwmhud.vision.prompt import PromptReading

    letters = np.zeros((70, 940, 3), np.uint8)
    letters[20:50, 200:700:7] = 255
    look = lambda age: HudReading(100 + age, prompt=PromptReading("gold", age / 6.8, False, letters, letters), prompt_read=True, boss=BossReading(0.9, 0.9, False), boss_read=True)
    banner = tracker.update(look(0.0))
    tracker.update(look(0.1))
    assert tracker.set_text(banner, "618077", "注意躲避！", 1.0, 100.1, final=False) is False
    assert tracker.take_sounds() == []
    tracker.update(look(0.5))
    tracker.set_text(banner, "618077", "注意躲避！", 1.0, 100.5, final=True)
    assert [w for _, w in tracker.take_sounds()] == ["躲开"]
    tracker.update(look(0.9))
    assert tracker.set_text(banner, "天罗", "注意躲避！", 1.0, 100.9, final=True) is True
    assert [w for _, w in tracker.take_sounds()] == ["出圈"]


def test_partly_covered_words_and_title_settle_it_together():
    assert BOOK.explain("形相", "某某某注意转", 0.97).text == "注意转火！"
    assert BOOK.explain("意行颠倒", "", 0.0).text == "注意躲避！" and BOOK.explain("意行颠倒", "", 0.0).sure
    assert not BOOK.explain("算无遗策", "", 0.0).sure                        # two prompts share this title
    assert BOOK.explain("某招", "小心首领横扫，及时卸势！", 0.98).doubt is False   # an unknown boss is called at once


def test_sparks_over_the_stamina_bar_are_not_a_break(tracker):
    from wwmhud.reader import HudReading
    from wwmhud.vision.boss import BossReading

    def run(start, seconds, stamina, exhausted):
        for i in range(int(seconds * 15)):
            tracker.update(HudReading(start + i / 15, boss=BossReading(0.5, stamina, exhausted), boss_read=True))

    run(100, 2, 0.5, False)
    run(102, 0.45, 0.0, True)                       # a shield bursts in front of the bar
    assert tracker.stamina == pytest.approx(0.5, abs=0.01)
    assert tracker.exhausted_since is None
    run(102.45, 2, 0.07, False)
    run(104.45, 0.14, 0.0, True)                    # two frames of glitter
    run(104.6, 1, 0.07, False)
    assert tracker.exhausted_since is None
    run(105.6, 1, 0.0, True)                        # the real thing
    assert tracker.exhausted_since == pytest.approx(105.6, abs=0.05)


def reading(t, **parts):
    from wwmhud.reader import HudReading

    return HudReading(t, **parts)


def raid(health=1.0, marked=(), me_role="healer"):
    from wwmhud.vision.party import MemberReading

    name = np.zeros((51, 228, 3), np.uint8)
    return [MemberReading(health, i in marked, False, name, True, me_role if i == 0 else "damage", i == 0) for i in range(10)]


def test_the_overlay_stays_while_the_player_swings_on_a_thread(tracker):
    from wwmhud.vision.boss import BossReading

    tracker.hud_seen = 100.0
    for i in range(25 * 15):                                             # the game shows no skills for 25 s
        t = 100 + i / 15
        tracker.update(reading(t, boss=BossReading(0.5, 0.5, False), boss_read=True, party=raid(0.2)))
        assert tracker.scene(t).visible
    assert all(r.health == 0.2 for r in tracker.scene(t).party)
    assert not tracker.scene(t + 9).visible                              # and goes when the fight is over


def test_a_few_percent_left_is_close_to_a_break_but_not_a_break(tracker, monkeypatch):
    from wwmhud.tracker import Tracker
    from wwmhud.vision.boss import BossReading

    monkeypatch.setattr(Tracker, "_healer", property(lambda self: True))
    said = []
    for i in range(30 * 15):
        t = 100 + i / 15
        left = max(0.0, 0.12 - i / 15 * 0.006)                           # empty after 20 s
        tracker.hud_seen = tracker.buffs_seen_at = t
        tracker.update(reading(t, boss=BossReading(0.5, left, left == 0), boss_read=True))
        said += [(round(at - 100, 1), w) for at, w in tracker.take_sounds()]
    near = [at for at, w in said if w == "快气竭了"]
    assert near == [pytest.approx(11.9, abs=0.4)]                         # about 8 s ahead, not half a minute
    assert [w for at, w in said if near[0] < at < 20] == []              # no 补伞 in between
    assert [w for at, w in said if 20 <= at < 27] == ["丢伞"]


def test_marks_in_a_raid_are_shown_by_name(tracker):
    for i in range(10):
        tracker.update(reading(100 + i / 15, party=raid(marked=(3, 6))))
    scene = tracker.scene(100.6)
    assert scene.side[0] == "点名：" and len(scene.names) == 2
    for i in range(10):
        tracker.update(reading(102 + i / 15, party=raid(marked=(1, 3, 6, 8))))
    assert tracker.scene(102.6).side[0] == "点名：4人" and tracker.scene(102.6).names == []


def test_a_delivery_shows_how_long_is_left(tracker):
    shown, _ = play(tracker, "通货·金丝绣球", "投币备货，转镜送货！", 65.0, 0.0, until=40.0)
    for at in (2, 10, 30):
        left = next(left for age, _, left in shown if age >= at)
        assert left == pytest.approx(65 - at, abs=2)


def test_the_shipped_times_win_over_remembered_ones(tmp_path):
    import json

    from wwmhud.tracker import Tracker

    (tmp_path / "learned.json").write_text(json.dumps({"windups": {"天罗|注意躲避！": 24.0, "某招|没录过的提示": 7.5}, "icons": {}}, ensure_ascii=False), encoding="utf-8")
    t = Tracker(Path(__file__).resolve().parent.parent / "assets", tmp_path)
    assert t.banners.memory["天罗|注意躲避！"] == 6.7 and t.banners.memory["某招|没录过的提示"] == 7.5
