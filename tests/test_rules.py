"""What the prompts mean, for known and unknown bosses."""

from pathlib import Path

import numpy as np
import pytest

from wwmhud.prompts import PromptBook
from wwmhud.vision.boss import BossReading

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
    assert BOOK.needs_title("注意躲避！", 1) and not BOOK.needs_title("用骰盅盖住骰子，防止被修改！", 1)


def test_general_words_carry_the_advice_of_their_own_boss_only():
    known, elsewhere = BOOK.explain("蛊毒播散", "注意分散！", 1), BOOK.explain("某招", "注意分散！", 1)
    assert known.tip and known.sure
    assert elsewhere.call == "分散" and not elsewhere.tip
    assert BOOK.explain("破军", "注意卸势！", 1).tip == ""       # one letter of two in common with 破浪


def test_a_line_that_scrolls_or_is_missing_is_known_by_its_title():
    assert BOOK.explain("连续蝘蜓火", "域开他蝘蜓火！", 0.96).call == "同一面墙 等炸弹"
    assert BOOK.explain("崩形", "我即是江湖", 0.94).call == "全力输出"      # it has no words of its own
    assert not BOOK.explain("连续蝘蜓火", "全体集合到场地中央分摊伤害！", 1).sure      # other words under a known title


def line_of(age, whole):
    """What is read of a prompt's line. One of a minute or more shows nothing during its first seconds, then grows in steps."""
    return age / whole if whole < 40 else round(100 * min(1.0, max(0.0, (age / whole - 0.034) / 0.95))) / 100


def play(tracker, title, text, wind_up, burn, start=100.0, until=20.0, step=1 / 15, runs=7.0, seen=lambda age: True):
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
        if age < wind_up + burn and seen(age):
            reach = line_of(age, wind_up) if age < wind_up else 1 - (age - wind_up) / runs
            banner = PromptReading("gold", min(1.0, max(0.0, reach)), age >= wind_up, letters, letters)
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
    assert ("一" in [w for at, w in said if 8.2 < at < 8.7]) and ("还有第二波" in [w for at, w in said if 3.8 < at < 4.3])


def test_out_first_then_in(tracker):
    shown, said = play(tracker, "天罗", "注意躲避！", 6.8, 1.5)
    calls = {call for age, call, _ in shown if 0.5 < age < 6.5}
    assert calls == {"先出圈"}
    assert [w for at, w in said if 6.6 < at < 7.1] == ["进圈"]
    # the outer ring bursts 1.8 to 2.1 s after the inner one, when the game's own line has long run out:
    # whoever walks out at zero must not be hit
    inside = [(age, left) for age, call, left in shown if call == "马上进圈"]
    assert inside[0][0] == pytest.approx(6.8, abs=0.1) and inside[-1][0] == pytest.approx(8.9, abs=0.15)
    assert all(left == pytest.approx(max(0.0, 8.6 - age), abs=0.1) for age, left in inside)


def test_the_third_wave_is_still_announced(tracker):
    """The banner leaves 2.9 s after the full line, the last wave passes up to 4.6 s after it."""
    shown, _ = play(tracker, "地网", "注意跳跃躲避！", 4.8, 2.9, runs=2.45)
    jump = [(age, left) for age, call, left in shown if call == "跳 连续三波"]
    assert jump[-1][0] == pytest.approx(9.8, abs=0.15)
    assert all(left == pytest.approx(max(0.0, 9.5 - age), abs=0.1) for age, left in jump)


def test_the_sea_of_fire_has_two_steps(tracker):
    """No silk before the green circle closes; and the fire outlives the prompt."""
    shown, said = play(tracker, "逆风执炬", "注意转火！借助缠丝荡过火海！", 8.7, 39.5, until=56.0, runs=39.0)
    steps = {call: [age for age, c, _ in shown if c == call] for call in ("绿圈合拢就卸", "抬头荡丝 躲火")}
    assert steps["绿圈合拢就卸"][0] == pytest.approx(8.7, abs=0.1) and steps["绿圈合拢就卸"][-1] == pytest.approx(23.6, abs=0.1)
    assert steps["抬头荡丝 躲火"][0] == pytest.approx(23.6, abs=0.1) and steps["抬头荡丝 躲火"][-1] == pytest.approx(51.4, abs=0.15)
    assert [at for at, w in said if w == "抬头荡丝"] == [pytest.approx(23.6, abs=0.1)]
    assert [(at, w) for at, w in said if at > 20 and w in "三二一"] == [(pytest.approx(23.6 - n, abs=0.1), w) for n, w in ((3, "三"), (2, "二"), (1, "一"))]


def test_the_count_ends_at_the_hit_not_at_the_full_line(tracker):
    # the worm lands with 8.7 s left on the line
    shown, said = play(tracker, "蛊虫破体", "卸势接住飞往地面的毒虫！", wind_up=20.0, burn=0.0, until=13.0)
    left = {round(age, 1): (call, n) for age, call, n in shown}
    assert left[5.0][1] == pytest.approx(6.3, abs=0.2) and left[11.0][1] == pytest.approx(0.3, abs=0.2)
    assert [(round(at), what) for at, what in said if what in "三二一"] == [(8, "三"), (9, "二"), (10, "一")]
    assert left[12.6][0] is None                 # over, although the line goes on


def test_three_sweeps_are_counted_one_by_one(tracker):
    shown, said = play(tracker, "怒流横扫", "该技能不可卸势，可以闪避和跳跃应对！", wind_up=4.8, burn=12.0, runs=11.0, until=18.0)
    calls = list(dict.fromkeys(call for _, call, _ in shown if call))
    assert calls[-3:] == ["跳水柱 共三次", "跳第二次", "跳第三次"]
    assert [round(at - 4.8, 1) for at, what in said if what == "一" and at > 5] == pytest.approx([2.8, 5.8, 9.4], abs=0.2)
    assert {call for age, call, _ in shown if 15.8 < age < 16.6} <= {"跳第三次", None}      # not back to the first


def test_a_long_attack_that_is_broken_off_is_not_counted_on(tracker):
    shown, _ = play(tracker, "逆风执炬", "注意转火！借助缠丝荡过火海！", 8.7, 20.0, until=56.0, runs=39.0)
    assert max(age for age, call, _ in shown if call) < 8.7 + 20 + 4


def test_a_prompt_lost_for_a_moment_keeps_its_second_stage(tracker):
    """In one guide video a flash right after the start cost the whole second stage."""
    shown, said = play(tracker, "如入欲网", "借助缠丝荡向空中躲避地面伤害！", 13.0, 9.8, until=30.0, runs=9.4, seen=lambda age: not 0.3 < age < 0.85)
    stay = [age for age, call, _ in shown if call == "留在空中"]
    assert stay and stay[0] == pytest.approx(13.0, abs=0.1) and stay[-1] == pytest.approx(23.9, abs=0.15)
    assert "别下来" in [w for _, w in said]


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


FULL = BossReading(0.9, 0.9, False)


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
    monkeypatch.setattr(Tracker, "_throws", property(lambda self: True))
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


def bars(tracker, start, seconds, full=False, **bar):
    """Some seconds of a boss bar, read fifteen times a second; returns the calls on the screen and what was said."""
    from wwmhud.vision.boss import BossReading

    shown, said = [], []
    for i in range(int(seconds * 15)):
        t = start + i / 15
        b = BossReading(**{"health": 0.5, "exhausted": False, **bar}) if bar else None
        tracker.hud_seen = t                         # the skills are on the screen
        tracker.update(reading(t, boss=b, boss_read=True))
        said += [w for _, w in tracker.take_sounds()]
        alert = tracker.scene(t).alert
        shown.append((alert.call, alert.text, alert.left) if full and alert else alert.call if alert else None)
    return shown, said


def test_a_single_wrong_picture_is_no_warning(tracker, monkeypatch):
    monkeypatch.setattr(type(tracker), "_healer", property(lambda self: True))
    bars(tracker, 100, 1, stamina=0.5)
    assert bars(tracker, 101, 0.1, stamina=0.0) == ([None], [])
    shown, said = bars(tracker, 101.1, 3, stamina=0.5)
    assert set(shown) == {None} and said == []


def test_ropes_and_a_vanished_bar_take_the_warning_back(tracker, monkeypatch):
    monkeypatch.setattr(type(tracker), "_healer", property(lambda self: True))
    assert bars(tracker, 100, 2, stamina=0.03)[0][-1] == "快气竭"
    assert set(bars(tracker, 102, 3, stamina=None, health=None, locked=True)[0]) == {None}
    assert bars(tracker, 105, 2, stamina=0.03)[0][-1] == "快气竭"
    assert bars(tracker, 107, 3)[0][-1] is None      # the boss is gone


def test_the_umbrella_is_counted_through_the_whole_break(tracker, monkeypatch):
    """Twelve seconds with a full throw; put it up again when the tenth hit has landed, not in the middle."""
    monkeypatch.setattr(type(tracker), "_healer", property(lambda self: True))
    monkeypatch.setattr(type(tracker), "_throws", property(lambda self: True))
    bars(tracker, 100, 1, stamina=0.1)
    empty = {"stamina": 0.0, "exhausted": True}
    shown, said = bars(tracker, 101, 2, full=True, **empty)
    assert shown[-1][0] == "丢伞" and shown[-1][2] == pytest.approx(10.0, abs=0.2) and "丢伞" in said
    for hits in range(1, 10):
        shown, said = bars(tracker, 103 + (hits - 1) * 0.6, 0.6, full=True, hits=hits, **empty)
        assert shown[-1][0] == "丢伞" and f"{hits}/10" in shown[-1][1] and said == []
    shown, said = bars(tracker, 108.4, 1, full=True, hits=10, **empty)
    assert shown[-1][0] == "补伞" and said == ["补伞"] and shown[-1][2] == pytest.approx(3.6, abs=0.2)
    assert bars(tracker, 109.4, 4, **empty)[0][-1] is None


def test_the_low_sound_is_only_late_never_lost(tracker):
    def hurt(start, seconds, health):
        said = []
        for i in range(int(seconds * 15)):
            t = start + i / 15
            tracker.update(reading(t, boss=BossReading(0.5, 0.5, False), boss_read=True, party=raid(health)))
            said += [(round(t - start), w) for _, w in tracker.take_sounds() if w == "#low"]
        return said

    from wwmhud.vision.boss import BossReading

    hurt(100, 1, 1.0)
    assert hurt(101, 3, 0.1) == [(1, "#low")] and hurt(104, 4, 1.0) == []
    assert hurt(108, 8, 0.1) == [(6, "#low")]        # held back by the gap at first, but they are still nearly dead


@pytest.mark.parametrize("me,what", [(False, "队友点名"), (True, "全体点名")])
def test_everybody_means_me_too(tracker, me, what):
    from wwmhud.vision.boss import BossReading
    from wwmhud.vision.party import MemberReading

    name, said = np.zeros((40, 200, 3), np.uint8), []
    for i in range(20):
        party = [MemberReading(name=name, health=1.0, down=False, marked=k > 0 or me, me=k == 0, role="healer") for k in range(5)]
        tracker.update(reading(100 + i / 15, boss=BossReading(0.5, 0.5, False), boss_read=True, party=party))
        said += [w for _, w in tracker.take_sounds()]
    assert said == [what]


def test_a_mark_on_somebody_else_waits_for_the_end_of_a_reaction(tracker):
    from wwmhud.reader import HudReading
    from wwmhud.vision.boss import BossReading
    from wwmhud.vision.party import MemberReading
    from wwmhud.vision.prompt import PromptReading

    letters, name, said = np.zeros((70, 940, 3), np.uint8), np.zeros((40, 200, 3), np.uint8), []
    letters[20:50, 200:700:7] = 255
    for i in range(6 * 15):
        t, age = 100 + i / 15, i / 15
        party = [MemberReading(name=name, health=1.0, down=False, marked=k == 1 and age > 0.5, me=k == 0) for k in range(5)]
        prompt = PromptReading("gold", min(1.0, age / 2.95), False, letters, letters) if age < 3.2 else None
        fresh = tracker.update(HudReading(t, prompt=prompt, prompt_read=True, party=party, boss=BossReading(0.5, 0.5, False), boss_read=True))
        if fresh is not None:
            tracker.set_text(fresh, "童儿追", "躲避布娃娃！还童曲可吸引布娃娃！", 1.0, t)
        said += [(round(age, 1), w) for _, w in tracker.take_sounds()]
    assert [w for _, w in said] == ["躲娃娃", "一", "2号点名"] and said[-1][0] > 2.9


def test_a_healer_gets_his_own_part_of_a_task():
    line = ("母子连心", "治疗布娃娃！还童曲可吸引布娃娃！", 1.0)
    assert "按G" in BOOK.explain(*line, healer=True).say and "别按G" in BOOK.explain(*line).say
    line = ("鼓儿响", "奏响还童曲，变身孩童敲击大鼓！", 1.0)
    assert BOOK.explain(*line).say == "敲鼓" and BOOK.explain(*line, healer=True).say == "让队友敲鼓"
    assert BOOK.explain(*line, healer=True).key == BOOK.explain(*line).key
    assert {"让队友敲鼓", "去场边，按G引娃娃"} <= set(BOOK.phrases())


def test_good_to_know_does_not_push_aside_what_has_to_be_done(tracker, monkeypatch):
    """The drum is no work for the healer, and it appears while he still has four seconds to save the doll."""
    from wwmhud.reader import HudReading
    from wwmhud.vision.boss import BossReading
    from wwmhud.vision.prompt import PromptReading

    monkeypatch.setattr(type(tracker), "_healer", property(lambda self: True))
    doll, drum = np.zeros((70, 940, 3), np.uint8), np.zeros((70, 940, 3), np.uint8)
    doll[20:50, 200:700:7], drum[20:50, 100:400:11] = 255, 255
    seen = {}
    for i in range(int(20 * 15)):
        age = i / 15
        first = age < 16.5
        reach = min(1.0, age / 9.95) if first else (age - 16.5) / 9.7
        fresh = tracker.update(HudReading(100 + age, prompt=PromptReading("gold", reach, first and age > 9.95, doll if first else drum, doll if first else drum), prompt_read=True, boss=BossReading(0.5, 0.5, False), boss_read=True))
        if fresh is not None:
            words = ("母子连心", "治疗布娃娃！还童曲可吸引布娃娃！") if first else ("鼓儿响", "奏响还童曲，变身孩童敲击大鼓！")
            tracker.set_text(fresh, *words, 1.0, 100 + age)
        s = tracker.scene(100 + age)
        seen[round(age, 1)] = (s.alert.call if s.alert else None, s.side)
    assert seen[5.0][0] == "去场边 按G引娃娃" and seen[15.0][0] == "娃娃加满血"
    assert {seen[a][0] for a in seen if 16.4 < a < 20} == {"娃娃加满血"}          # not even while the new words are read
    assert "让队友敲鼓" in seen[18.0][1]          # without a number: its line says nothing about what to do


def test_a_prompt_shown_for_a_moment_announces_what_comes_later(tracker):
    shown, said = play(tracker, "盅里乾坤", "击倒骰盅解救队友！", wind_up=20.0, burn=0.0, until=12.0, seen=lambda age: age < 0.8)
    assert [w for _, w in said] == ["骰盅要落下", "打骰盅"] and said[1][0] == pytest.approx(6.0, abs=0.1)
    calls = {round(age): (call, left) for age, call, left in shown}
    assert calls[3][1] == pytest.approx(3.0, abs=0.6) and calls[8][0] == "打骰盅" and calls[12][0] is None


def test_a_prompt_first_seen_halfway_is_not_counted_from_the_start(tracker):
    """After a revival the line of 连卸四下 stood at 83 % already."""
    def tail(tracker, first, start):
        from wwmhud.reader import HudReading
        from wwmhud.vision.boss import BossReading
        from wwmhud.vision.prompt import PromptReading

        letters, out, said = np.zeros((70, 940, 3), np.uint8), [], []
        letters[20:50, 200:700:7] = 255
        for i in range(12):
            t, reach = start + i / 30, first + i / 30 / 2.95
            tracker.update(HudReading(t, prompt=PromptReading("gold", min(1.0, reach), reach >= 1, letters, letters), prompt_read=True, boss=BossReading(0.9, 0.9, False), boss_read=True))
            if i == 2:                                   # the words take a moment
                tracker.set_text(tracker.banners.current, "音断肠", "当心巨斧连续攻击，及时卸去首领攻势！", 1.0, t)
            said += [w for _, w in tracker.take_sounds()]
            alert = tracker.scene(t).alert
            out.append((reach, alert.left if alert else None))
        return out, said

    out, _ = tail(tracker, 0.60, 100.0)
    assert out[4][1] == pytest.approx((1 - out[4][0]) * 2.95 - 0.4, abs=0.15)
    _, said = tail(tracker, 0.92, 200.0)
    assert "连卸四下" not in said                        # it is over before anybody has understood the words


def test_a_call_leaves_with_the_hit(tracker):
    shown, _ = play(tracker, "声泣血", "当心巨斧砸地攻击，及时卸去首领攻势！", wind_up=2.55, burn=0.0, until=6.0, seen=lambda age: True)
    from_hit = [age - 2.55 for age, call, _ in shown if call]
    assert 0.3 < max(from_hit) < 0.7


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


# ---- is this a fight at all? ---------------------------------------------------------------------

def see(tracker, seconds, start, skills=True, boss=0.9, party=(), banner=None, sure=True, look=0, step=0.05):
    """The same picture for a while; returns the last scene and everything said."""
    from wwmhud.reader import HudReading
    from wwmhud.vision.boss import BossReading
    from wwmhud.vision.party import MemberReading
    from wwmhud.vision.prompt import PromptReading
    from wwmhud.vision.slots import SkillsReading

    letters = np.zeros((70, 940, 3), np.uint8)
    letters[20:50, 200:700:7] = 255
    name, said, t = np.zeros((40, 200, 3), np.uint8), [], start
    for i in range(int(seconds / step)):
        t = start + i * step
        members = [MemberReading(name=name, health=h, sure=True, down=False, marked=False, me=k == 0, role="healer" if k == 0 else "damage") for k, h in enumerate(party)]
        prompt = PromptReading("gold", min(1.0, 0.02 + i * step / 5), False, letters, letters) if banner else None
        r = HudReading(t, skills=SkillsReading(skills, np.eye(400)[look] if skills else None, sure=sure), prompt=prompt, prompt_read=True,
                       boss=BossReading(boss, 0.9, False) if boss is not None else None, boss_read=True, party=members or None)
        fresh = tracker.update(r)
        if fresh is not None and banner:
            tracker.set_text(fresh, *banner, 1.0, t)
        said += [w for _, w in tracker.take_sounds()]
    return tracker.scene(t), said


def test_a_light_page_is_no_skill_bar(tracker):
    scene, _ = see(tracker, 3, 100, boss=None, sure=False)
    assert not scene.visible and not tracker.hands
    assert see(tracker, 1, 103, boss=None)[0].visible                     # the real one
    assert see(tracker, 1, 104, boss=None, sure=False)[0].visible         # the same weapon in front of snow


def test_everything_goes_when_the_fight_is_left(tracker):
    party = [1.0] * 10
    assert see(tracker, 3, 100, party=party)[0].party
    assert see(tracker, 3, 103, skills=False, party=party)[0].visible     # swinging on a thread: the boss is still there
    assert see(tracker, 3, 106, boss=None, party=party)[0].party          # its bar has turned gold: the list is still there
    assert not see(tracker, 1, 109, skills=False, boss=None)[0].visible   # loading screen


def test_only_skills_without_a_boss(tracker):
    scene, _ = see(tracker, 3, 100, boss=None, party=[1.0] * 5)
    assert scene.visible and not scene.party
    assert see(tracker, 2, 103, boss=None, party=[1.0, 0.6, 1.0, 1.0, 1.0])[0].party       # somebody needs a heal
    assert not see(tracker, 6, 105, boss=None, party=[1.0] * 5)[0].party


def test_a_dead_boss_ends_the_fight(tracker):
    party = [1.0] * 10
    see(tracker, 3, 100, boss=0.01, party=party)
    scene, _ = see(tracker, 8, 103, skills=False, boss=None, party=party)
    assert not scene.visible


def test_words_nobody_knows_need_a_boss_or_a_group(tracker):
    line = ("某处", "躲避地面火焰！")
    scene, said = see(tracker, 2, 100, boss=None, banner=line)
    assert scene.alert is None and said == []
    see(tracker, 1, 105, boss=None)
    scene, said = see(tracker, 2, 110, boss=None, party=[1.0] * 5, banner=line)
    assert scene.alert is not None and said
    see(tracker, 1, 115, boss=None)
    scene, said = see(tracker, 2, 120, boss=None, banner=("地网", "注意跳跃躲避！"))
    assert scene.alert.call == "准备三段跳" and "准备跳" in said


def test_the_games_own_words_are_left_alone_until_something_better_is_known(tracker):
    def look(age, colour="red"):
        from wwmhud.vision.prompt import PromptReading

        letters = np.zeros((70, 940, 3), np.uint8)
        letters[20:50, 200:700:7] = 255
        t = 100 + age
        banner = tracker.update(reading(t, prompt=PromptReading(colour, min(1, age / 5), False, letters, letters), prompt_read=True, boss=FULL, boss_read=True))
        return banner, tracker.scene(t)

    banner, scene = look(0.0)
    for age in (0.1, 0.2, 0.3):
        _, scene = look(age)
        assert scene.alert is None and scene.words is not None      # not read yet: the game's words say more than 卸势 would
    tracker.set_text(banner, "", "去头顶点数对应区域卸势首领攻击", 1.0, 100.3)
    _, scene = look(0.4)
    assert scene.alert.call == "去头顶点数的地 卸" and scene.words.spare and scene.words.line == 15


def test_the_dice_over_the_bosss_head_stay_in_sight_to_the_last_of_three_hits(tracker):
    from wwmhud.vision.prompt import PromptReading

    letters = np.zeros((70, 940, 3), np.uint8)
    letters[20:50, 200:700:7] = 255
    flags = {}
    for i in range(150):
        age = i / 10
        prompt = PromptReading("red", min(1.0, age / 9.3), age >= 9.3, letters, letters) if age < 9.6 else None
        banner = tracker.update(reading(100 + age, prompt=prompt, prompt_read=True, boss=FULL, boss_read=True))
        if banner is not None:
            tracker.set_text(banner, "三军落帅", "去点数对应区域卸势首领攻击", 1.0, 100 + age)
        alert = tracker.scene(100 + age).alert
        if alert is not None:
            flags.setdefault(alert.call, set()).add(alert.look)
            words = tracker.scene(100 + age).words
            assert words is None or not words.spare  # whatever else is called out meanwhile
    assert flags == {"连卸三次": {True}, "看下一个点数 再卸": {True}, "最后一下 看点数卸": {True}}
    assert BOOK.explain("一骰定音", "去首领点数对应区域卸势首领攻击", 1.0).look
    assert not BOOK.explain("财运亨通", "去头顶点数对应区域卸势首领攻击", 1.0).look      # over the player's own head


def test_a_prompt_of_an_unknown_boss_is_not_covered(tracker):
    from wwmhud.vision.prompt import PromptReading

    letters = np.zeros((70, 940, 3), np.uint8)
    letters[20:50, 200:700:7] = 255
    seen = {}
    for i in range(20):
        t = 100 + i / 10
        banner = tracker.update(reading(t, prompt=PromptReading("gold", i / 50, False, letters, letters), prompt_read=True, boss=FULL, boss_read=True))
        if banner is not None:
            first = banner
        if i == 1:
            tracker.set_text(first, "某招", "小心首领横扫，及时卸势！", 0.98, t)
        scene = tracker.scene(t)
        seen[i] = scene.alert.call if scene.alert else None, scene.words.spare
    assert seen[2] == ("卸势", False) == seen[19]     # at once, because no better reading can make it a known one


def test_words_that_cannot_be_read_get_a_hint_beside_them(tracker):
    from wwmhud.vision.prompt import PromptReading

    letters = np.zeros((70, 940, 3), np.uint8)
    letters[20:50, 200:700:7] = 255
    calls = []
    for i in range(12):
        t = 100 + i / 10
        tracker.update(reading(t, prompt=PromptReading("red", i / 40, False, letters, letters), prompt_read=True, boss=FULL, boss_read=True))
        scene = tracker.scene(t)
        calls.append((scene.alert.call if scene.alert else None, scene.words.spare))
    assert calls[3][0] is None and calls[8] == ("卸势", False)


def test_a_running_call_does_not_step_aside_while_the_next_words_are_read(tracker):
    from wwmhud.timers import Banner

    play(tracker, "天罗", "注意躲避！", 6.7, 0.5, until=7.6)           # out first; the second ring follows
    t = 107.6
    assert tracker.follow is not None and tracker.scene(t).words is None
    blank = np.zeros((18, 235), np.float32)
    tracker.banners.current = Banner(99, "gold", t, blank, blank, blank, last_seen=t + 0.2)
    assert tracker.scene(t + 0.2).alert.call == tracker.follow.stage.call and tracker.scene(t + 0.2).words.spare
    assert not tracker.scene(t + 0.7).words.spare     # still nothing: the player has to read them himself


def test_a_known_prompt_alone_is_a_fight(tracker):
    """Climbing a wall with a bomb in hand the game hides the skills, the party and the red of the boss bar."""
    see(tracker, 3, 100, party=[1.0] * 5)
    scene, _ = see(tracker, 8, 103, skills=False, boss=None)
    assert not scene.visible
    scene, said = see(tracker, 4.4, 111, skills=False, boss=None, banner=("缘壁牵钩", "进圈卸势，持续拉扯舌头使其坠落！"))
    assert scene.visible and scene.alert.call.startswith("两人卸势") and said == ["卸红圈，扔炸弹", "三", "二", "一"]


# ---- other weapons than fan and umbrella ---------------------------------------------------------

def hold(tracker, picture, seconds, start, role="damage", **slots):
    """A weapon in hand, as on a real picture, in a party of five or alone (role None); `slots` puts something else on its
    tiles."""
    import cv2

    from wwmhud.reader import HudReader
    from wwmhud.vision.party import MemberReading

    root = Path(__file__).resolve().parent.parent
    skills = HudReader(root / "assets").slots.read(cv2.imread(str(root / "tests" / "fixtures" / f"{picture}.png")))
    skills.slots.update(slots)
    name = np.zeros((51, 228, 3), np.uint8)
    party = [MemberReading(1.0, False, False, name, True, role if i == 0 else "damage", i == 0) for i in range(5)] if role is not None else None
    for i in range(int(seconds / 0.05)):
        t = start + i * 0.05
        tracker.update(reading(t, skills=skills, party=party))
    return tracker.scene(t)


@pytest.mark.parametrize("picture,role,healer", [
    ("skills_fan_ready", "healer", True), ("skills_umbrella_q28", "", True), ("skills_fan_ready", "damage", False),
    ("skills_sword_again", "damage", False), ("skills_sword_again", "", False), ("skills_spear", "", False),
])
def test_only_a_healer_is_told_about_the_umbrella(tracker, picture, role, healer):
    scene = hold(tracker, picture, 1, 100, role)
    assert tracker._healer is healer
    assert (scene.dew is not None) == picture.startswith(("skills_fan", "skills_umbrella"))


def test_a_break_is_for_hitting_when_the_player_is_no_healer(tracker):
    hold(tracker, "skills_sword_again", 1, 100)
    from wwmhud.vision.boss import BossReading
    from wwmhud.vision.prompt import PromptReading

    shown, said = bars(tracker, 99, 2, stamina=0.03, full=True)
    assert shown[-1][:2] == ("快气竭", "留好爆发") and said == ["快气竭了"]
    shown, said = bars(tracker, 101, 9.5, stamina=0.0, exhausted=True)
    assert shown[-1] == "气竭" and said == ["气竭"]                       # as long as it lasts, which is ten seconds
    assert bars(tracker, 110.6, 0.5, stamina=0.0, exhausted=True)[0][-1] is None
    tracker.exhausted_since = 103.0
    letters = np.zeros((70, 940, 3), np.uint8)
    letters[20:50, 200:700:7] = 255
    for i in range(20):                              # under a prompt it is a small line, and says it once
        t = 104 + i / 15
        prompt = PromptReading("gold", 0.02 + i / 200, False, letters, letters)
        fresh = tracker.update(reading(t, prompt=prompt, prompt_read=True, boss=BossReading(0.5, 0.0, True), boss_read=True))
        if fresh is not None:
            tracker.set_text(fresh, "千手一易", "用骰盅盖住骰子，防止被修改！", 1.0, t)
    scene = tracker.scene(t)
    assert scene.alert.call == "盖骰子" and scene.side == ["首领气竭"]


def test_sword_and_spear_keep_their_own_cooldowns(tracker):
    """They were taken for one weapon: back at the sword, its first skill showed the cooldown of the spear's."""
    from wwmhud.vision.digits import Number
    from wwmhud.vision.slots import SlotReading

    ready = SlotReading("ready", None, np.eye(400)[0], np.zeros((120, 120, 3), np.uint8))
    hold(tracker, "skills_sword_again", 1, 100, Q=ready)
    hold(tracker, "skills_spear", 1, 101, Q=SlotReading("cooldown", Number(11, False)))
    scene = hold(tracker, "skills_sword_again", 1, 102, Q=ready)
    first = {c.held: c for c in scene.cells if c.key == "Q"}
    assert first[True].state == "ready"
    assert first[False].state == "cooldown" and first[False].left == pytest.approx(10.0, abs=0.6)
    assert len({c.group for c in scene.cells if c.key == "Q"}) == 2      # and each is drawn in its own place


def test_the_two_wheels_are_not_mixed_up(tracker):
    """In the first moments only one wheel is certain, and the right one was taken for the first page."""
    import cv2

    from wwmhud.reader import HudReader

    root = Path(__file__).resolve().parent.parent
    slots, picture = HudReader(root / "assets").slots, cv2.imread(str(root / "tests" / "fixtures" / "skills_sword_again.png"))
    for i in range(40):
        tracker.update(reading(100 + i * 0.05, skills=slots.read(picture)))
    cells = {(c.group, c.key): c for c in tracker.scene(101.95).cells}
    assert cells["mystic<", "4"].state == "cooldown" and cells["mystic<", "4"].picture is None      # not that of the other wheel
    assert cells["mystic", "4"].state == "ready" and cells["mystic", "4"].picture is not None
    assert not cells["mystic", "2"].picture[84:].any()                   # the key the game writes there is not part of it


def test_red_light_on_the_badge_does_not_make_a_healer_a_tank(tracker):
    hold(tracker, "skills_fan_ready", 1, 100, "healer")
    for i, other in enumerate(("tank", "", "damage", "tank", "healer", "tank")):         # none of them for three seconds
        hold(tracker, "skills_fan_ready", 2.5, 101 + 2.5 * i, other)
        assert tracker._healer
    hold(tracker, "skills_fan_ready", 4, 116, "damage")                  # somebody else after all
    assert not tracker._healer


@pytest.mark.parametrize("picture,role,auto", [
    ("skills_fan_ready", "healer", 5), ("skills_fan_ready", "", 5), ("skills_fan_ready", "damage", 1),
    ("skills_sword_again", "damage", 1), ("skills_sword_again", "tank", 1), ("skills_sword_again", "", 1), ("skills_sword_again", "healer", 5),
])
def test_healers_see_the_whole_party_and_others_only_themselves(tracker, picture, role, auto):
    bars(tracker, 99, 1, stamina=0.5)
    scene = hold(tracker, picture, 1, 100, role)
    assert [len(scene.rows(whose)) for whose in ("auto", "?", "all", "me", "off")] == [auto, auto, 5, 1, 0]
    assert scene.rows("me")[0].me


def test_outside_a_fight_the_own_bar_shows_only_own_wounds(tracker):
    from wwmhud.vision.party import MemberReading

    name = np.zeros((51, 228, 3), np.uint8)

    def after(health, t):                            # one second with this health of me and of the others
        for i in range(20):
            party = [MemberReading(h, False, False, name, True, "damage", n == 0) for n, h in enumerate(health)]
            tracker.update(reading(t + i / 20, party=party))
        scene = tracker.scene(t + 0.95)
        return len(scene.rows("all")), len(scene.rows("me"))

    assert after((1.0, 1.0, 1.0), 100) == (0, 0)
    assert after((1.0, 0.5, 1.0), 101) == (3, 0)     # somebody else is hurt
    assert after((0.6, 1.0, 1.0), 110) == (3, 1)


def test_the_role_from_an_old_list_is_not_kept_for_another_character(tracker):
    """A dungeon with the sword, then the healer alone against a boss: the list that said "damage" is long gone."""
    hold(tracker, "skills_sword_again", 1, 100, "damage")
    hold(tracker, "skills_spear", 1, 101, "damage")
    assert not tracker._healer
    hold(tracker, "skills_fan_ready", 1, 400, None)
    assert tracker._healer
    hold(tracker, "skills_umbrella_q28", 1, 401, None)
    assert tracker._healer


def test_the_weapon_put_away_does_not_ask_to_be_pressed_again(tracker):
    """The last pictures of a swap already show the new weapon's tiles under the old one's name."""
    from wwmhud.vision.digits import Number
    from wwmhud.vision.slots import SlotReading

    look = [SlotReading("ready", None, np.eye(400)[i], np.zeros((120, 120, 3), np.uint8)) for i in (0, 1)]
    hold(tracker, "skills_sword_again", 1, 100, Q=look[0])
    hold(tracker, "skills_spear", 1, 101, Q=look[1])
    hold(tracker, "skills_spear", 1, 102, Q=SlotReading("cooldown", Number(11, False)))
    hold(tracker, "skills_spear", 0.1, 103, Q=look[0])
    states = {c.held: c.state for c in hold(tracker, "skills_sword_again", 0.1, 103.1, Q=look[0]).cells if c.key == "Q"}
    assert states == {True: "ready", False: "cooldown"}


def test_a_thin_icon_is_kept_while_it_darkens(tracker):
    from wwmhud.vision.buffs import BuffReading

    icon = tracker.icon_shapes[tracker.icon_ids.index("qiyong")]
    away = np.random.default_rng(1).normal(size=len(icon)).astype(np.float32)
    away -= (away @ icon) * icon
    away /= np.linalg.norm(away)

    def show(alike, start):
        shape = alike * icon + np.sqrt(1 - alike**2) * away
        for i in range(5):
            t = start + i / 10
            tracker.update(reading(t, buffs=[BuffReading(shape, 0.9 - (t - 100) / 5, 0.0, None, "blue", 480, np.zeros((74, 50, 3), np.uint8))]))
        return [c.key for c in tracker.scene(t).chips]

    assert show(0.80, 99.5) == []                    # not enough to begin with
    assert show(0.90, 100) == ["qiyong"] and show(0.80, 100.5) == ["qiyong"] and show(0.79, 101) == ["qiyong"]
    assert show(0.70, 101.5) == []


def test_lengths_that_depend_on_the_equipment_are_measured(tracker):
    from wwmhud.vision.buffs import BuffReading

    for i in range(60):                              # a shield that lasts nine seconds instead of the usual six
        t = 100 + i / 10
        tracker.update(reading(t, buffs=[BuffReading(tracker.icon_shapes[tracker.icon_ids.index("hudun")], 1 - (i / 10) / 9, 0.0, None, "blue", 480, np.zeros((74, 50, 3), np.uint8))]))
    assert tracker.scene(t).chips[0].left == pytest.approx(9 - 5.9, abs=0.4)


def places(scene) -> dict[str, bool]:
    return {c.group: c.held for c in scene.cells if c.key == "Q"}


def test_another_character_brings_his_own_weapons(tracker):
    """The healer leaves, and a minute later the sword comes on the screen: no fan, no umbrella, no healer any more."""
    hold(tracker, "skills_fan_ready", 1, 100, "")
    assert places(hold(tracker, "skills_umbrella_q28", 1, 101, "")) == {"hand0": False, "hand1": True}
    assert tracker._healer
    assert places(hold(tracker, "skills_sword_again", 1, 160, "")) == {"hand0": True} and not tracker._healer
    assert places(hold(tracker, "skills_spear", 1, 161, "")) == {"hand0": False, "hand1": True}
    assert places(hold(tracker, "skills_umbrella_q28", 1, 230, "")) == {"hand1": True} and tracker._healer        # and back


def test_a_new_weapon_never_stands_on_another_one(tracker):
    """Somebody who plays fan or umbrella with something else: the other weapon takes the place that is free."""
    hold(tracker, "skills_umbrella_q28", 1, 100, "")
    assert places(hold(tracker, "skills_sword_again", 1, 101, "")) == {"hand0": True, "hand1": False}
    assert places(hold(tracker, "skills_umbrella_q28", 1, 102, "")) == {"hand0": False, "hand1": True}


def test_only_healers_are_told_to_heal():
    lines = {"无法躲避，叠加流血，注意治疗！": "血棺错影斩", "首领即将易武，后续普攻伤害提高": "帚中藏锋", "使用太极击飞木板！": "破浪回旋"}
    for line, title in lines.items():
        for healer in (True, False):
            m, words = BOOK.explain(title, line, 1.0, healer), ""
            while m is not None:
                words, m = words + m.call + m.say, m.then
            assert ("抬血" in words) == healer, line


def test_a_key_is_settled_by_three_readings_and_can_change():
    from wwmhud.keys import Keys

    k = Keys()
    slots = ["Q", "E", "1"]
    assert k.wanted(slots) == slots and k.open
    for slot, name in zip(slots, "12F"):
        assert [k.heard(slot, name) for _ in range(3)] == [False, False, True]
    assert k.names == {"Q": "1", "E": "2", "1": "F"}
    assert len(k.wanted(slots)) == 1 and not k.open                      # only a look now and then
    assert not k.heard("Q", "") and not k.heard("Q", "7") and k.names["Q"] == "1"       # a spark over the plate
    assert k.wanted(slots) == slots                                      # but reason enough to read all of them again
    assert [k.heard("Q", "Q") for _ in range(3)] == [False, False, True] and k.names["Q"] == "Q"


def test_a_key_that_cannot_be_read_has_no_name():
    """The picture of a mouse button is read as a 1 now and then. Nothing is better than that."""
    from wwmhud.keys import Keys

    k = Keys()
    slots = ["Q", "E"]
    for i in range(40):
        for slot in k.wanted(slots):
            k.heard(slot, "2" if slot == "E" else "1" if i % 9 == 1 else "")
    assert k.names == {"Q": "", "E": "2"}
    k = Keys()
    for i in range(12):                              # a spell over the plate in the first moments only delays it
        k.heard("Q", "" if i in (1, 2) else "R")
    assert k.names == {"Q": "R"}
    assert not any(k.heard("Q", name) for name in ("", "", "R", "", "")) and not k.wanted(["Q"]) == [] and not k.open
    k.heard("Q", "")                                 # three looks in a row, a minute apart: it is another key now
    k.wanted(["Q"])
    assert k.open
    assert any(k.heard("Q", "") for _ in range(10)) and k.names == {"Q": ""}


def test_only_clear_letters_count_as_a_key():
    from wwmhud.keys import read_key

    plate = np.zeros((48, 72, 3), np.uint8)
    for text, score, key in (("r", 0.95, "R"), ("F1", 0.9, "F1"), ("F12", 0.9, "F12"), ("R", 0.7, ""), ("TAB", 0.99, ""), ("F13", 0.99, ""), ("", 0.0, ""), ("口", 0.9, "")):
        assert read_key(lambda picture: (text, score), plate) == key
    widths = []
    plate[:8] = 255                                  # the drawing of the skill above
    for half in (12, 24, 34):                        # a longer name is not cut off: F10 would become F1
        plate[10:38, 36 - half : 36 + half] = 230
        read_key(lambda picture: (widths.append(picture.shape[1] - 80), ("", 0.0))[1], plate)
    assert widths == [38, 56, 72]


def test_a_new_weapon_is_a_reason_to_read_the_keys_again(tracker):
    hold(tracker, "skills_sword_again", 1, 100)
    for _ in range(3):
        tracker.keys.heard("Q", "1")
    tracker.keys.wanted(["Q"])
    assert not tracker.keys.open
    hold(tracker, "skills_spear", 1, 101)
    assert tracker.keys.open and tracker.keys.names == {"Q": "1"}        # the old name stays until something else is read


def test_a_learned_icon_the_program_knows_by_now_is_dropped(tmp_path):
    import json
    import shutil

    from wwmhud.tracker import Tracker
    from wwmhud.vision.buffs import BuffReading

    assets = Path(__file__).resolve().parent.parent / "assets"
    (tmp_path / "icons").mkdir()
    shutil.copy(assets / "buffs" / "yudou.png", tmp_path / "icons" / "new1.png")
    shutil.copy(assets / "skills" / "team_z.png", tmp_path / "icons" / "new4.png")
    (tmp_path / "learned.json").write_text(json.dumps({"icons": {"new1": {"length": 12}, "new4": {"length": 30}}}), encoding="utf-8")
    t = Tracker(assets, tmp_path)
    assert "new1" not in t.icon_ids and "new4" in t.icon_ids
    shape = np.random.default_rng(3).normal(size=len(t.icon_shapes[0])).astype(np.float32)
    shape /= np.linalg.norm(shape)
    for i in range(10):
        t.hud_seen = 100 + i / 10
        t.update(reading(100 + i / 10, buffs=[BuffReading(shape, 1.0, 0.0, None, "blue", 480, np.zeros((74, 50, 3), np.uint8))]))
    assert [i for i in t.icon_ids if i.startswith("new")] == ["new4", "new5"]      # and no number is given twice


def test_scenery_is_not_learned_as_a_buff(tmp_path):
    """The robes of a character on the page that shows him: 25 of them were stored in one evening."""
    import json
    import shutil

    from wwmhud.tracker import Tracker
    from wwmhud.vision.buffs import BuffReading

    assets = Path(__file__).resolve().parent.parent / "assets"
    noise, shapes = np.random.default_rng(5), []
    for _ in range(3):
        shape = noise.normal(size=572).astype(np.float32)
        shapes.append(shape / np.linalg.norm(shape))
    picture = np.full((74, 50, 3), 120, np.uint8)

    def watch(tracker, shape, start, length=None, skills=True):
        for i in range(40):
            now = start + i / 10
            if skills:
                tracker.hud_seen = now
            tracker.update(reading(now, buffs=[BuffReading(shape, 1.0 if length is None else 1 - i / 10 / length, 0.0, None, "gold", 480, picture)]))
        return [i for i in tracker.icon_ids if i.startswith("new")]

    t = Tracker(assets, tmp_path)
    assert watch(t, shapes[0], 100, skills=False) == []                  # no skills on the screen: a menu
    assert watch(t, shapes[1], 110) == ["new1"]                          # in a fight it is shown, whatever it is
    assert watch(t, shapes[2], 120, length=5) == ["new1", "new2"]
    t.save_memory()
    stored = json.loads((tmp_path / "learned.json").read_text(encoding="utf-8"))["icons"]
    assert list(stored) == ["new2"] and stored["new2"]["length"] == pytest.approx(5, abs=0.5)        # but only what was seen running is kept
    assert [i for i in Tracker(assets, tmp_path).icon_ids if i.startswith("new")] == ["new2"]
    shutil.copy(tmp_path / "icons" / "new2.png", tmp_path / "icons" / "new7.png")
    (tmp_path / "learned.json").write_text(json.dumps({"icons": {"new7": {"name": "", "length": None}}}), encoding="utf-8")
    assert not [i for i in Tracker(assets, tmp_path).icon_ids if i.startswith("new")]                 # nor what older versions stored


# ---- dice, bombs and markers in the scene --------------------------------------------------------

def thrown(tracker, title, text, wind_up, row, until, burn=0.4, fps=15):
    """A prompt that asks for dice. `row(age)` is what stands over a head then: a tuple, a list of Dice, or None."""
    from wwmhud.vision.field import Dice
    from wwmhud.vision.prompt import PromptReading

    letters, calls, said, wanted = np.zeros((70, 940, 3), np.uint8), [], [], []
    letters[20:50, 200:700:7] = 255
    for i in range(int(until * fps)):
        age, t = i / fps, 100 + i / fps
        prompt = PromptReading("red", min(1.0, age / wind_up), age >= wind_up, letters, letters) if age < wind_up + burn else None
        seen = row(age)
        dice = seen if isinstance(seen, list) else [Dice(seen, "", 44)] if seen else []
        look = tracker.looking(t)
        wanted.append((age, look))
        banner = tracker.update(reading(t, prompt=prompt, prompt_read=True, boss=FULL, boss_read=True, dice=dice if look == "dice" and i % 2 else None))
        if banner is not None:
            tracker.set_text(banner, title, text, 1.0, t)
        said += [w for _, w in tracker.take_sounds()]
        scene = tracker.scene(t)
        if scene.alert is not None:
            shown = " | ".join([scene.alert.call, *scene.side])
            if not calls or calls[-1][1] != shown:
                calls.append((round(age, 1), shown))
    return calls, said, wanted


THREE = "三军落帅", "去点数对应区域卸势首领攻击", 9.3


def test_the_ground_to_go_to_is_called_by_its_number(tracker):
    calls, said, wanted = thrown(tracker, *THREE, lambda age: (4, 2, 1) if age < 2.7 else (1, 2, 1), 16.0)
    assert [c for _, c in calls] == ["连卸三次", "去 1 号地「壹」卸 | 后两下依次去 2「贰」 → 1「壹」", "去 2 号地「贰」卸 | 最后一下去 1 号地「壹」", "去 1 号地「壹」卸"]
    assert 3.0 < calls[1][0] < 4.0                   # the first throw never counts: it is always followed by another one
    assert said == ["连卸三次", "一号地", "#tick", "#tick", "#beep", "二号地", "#beep", "一号地", "#beep"]
    looked = [age for age, what in wanted if what == "dice"]
    assert looked[0] < 0.3 and looked[-1] == pytest.approx(8.7, abs=0.2)        # and not a moment longer than needed


def test_twice_the_same_ground_is_said_so(tracker):
    calls, said, _ = thrown(tracker, *THREE, lambda age: (5, 2, 2), 16.0)
    assert [c for _, c in calls][-3:] == ["去 5 号地「伍」卸 | 后两下都在 2 号地「贰」", "去 2 号地「贰」卸 | 最后一下还在 2 号地「贰」", "留在 2 号地「贰」再卸"] and "原地再卸" in said


def test_a_die_nobody_can_read_stays_open(tracker):
    calls, said, _ = thrown(tracker, *THREE, lambda age: (0, 2, 1), 8.6)
    assert [c for _, c in calls] == ["连卸三次", "连卸三次 | 后两下依次去 2「贰」 → 1「壹」"] and not any("号地" in w for w in said)


def test_dice_that_flicker_are_never_shown(tracker):
    flicker = lambda age: tuple(1 + int(age * 7.5 + k) % 6 for k in range(3)) if int(age * 7.5) % 4 else None     # noqa: E731
    calls, said, _ = thrown(tracker, *THREE, flicker, 16.0)
    assert not [c for _, c in calls if "号地" in c] and not [w for w in said if "号地" in w]


def test_only_the_players_own_dice_send_him_somewhere(tracker):
    from wwmhud.vision.field import Dice

    line = "财神点名", "被点名游侠去点数对应区域卸势首领攻击", 8.9
    calls, said, _ = thrown(tracker, *line, lambda age: [Dice((6, 2, 5), "other", 52)], 17.0)
    assert calls[0][1] == "有骰子的 连卸三次" and not any("号地" in c for _, c in calls)
    tracker.__init__(Path(__file__).resolve().parent.parent / "assets")
    calls, said, _ = thrown(tracker, *line, lambda age: [Dice((6, 2, 5), "other", 52), Dice((2, 4, 5), "me", 46)], 17.0)
    assert [c for _, c in calls] == ["有骰子的 连卸三次", "去 2 号地「贰」卸 | 后两下依次去 4「肆」 → 5「伍」", "去 4 号地「肆」卸 | 最后一下去 5 号地「伍」", "去 5 号地「伍」卸"]


def test_nothing_is_looked_for_without_a_prompt_that_needs_it(tracker):
    assert tracker.looking(100.0) == ""
    play(tracker, "天罗", "注意躲避！", 6.8, 1.5, until=3.0)
    assert tracker.banners.current is not None and tracker.looking(103.0) == ""


BOMBS = 33.0                                         # so long after the prompt, in every round recorded so far


def delivery(tracker, cast=None, again=None, dew=4.0, role="healer", hand="skills_fan_ready", red=lambda age: True, more=lambda age: [], since_when=0.0, until=38.0, before=None,
             seen=lambda age: True, boss=lambda age: True, down=lambda age: False, wipe=lambda age: False, route=("通货·金丝", "投币备货，转镜送货！", 65.0, BOMBS), areas=None):
    """The delivery with its bombs. The player casts the circle at `cast` and presses again at `again`; without dew the second
    press never lights up. `red`: when he has the number on the bombs in sight, `since_when`: the prompt was not seen earlier,
    `seen`: when it is in sight at all, `boss`: when there is a boss bar, `down`: when he lies on the ground, `wipe`: when all ten do.
    `areas`: only these are open, and the skills are read as seldom as that allows."""
    import math
    from dataclasses import replace

    import cv2

    from wwmhud.reader import HudReader
    from wwmhud.vision.digits import Number
    from wwmhud.vision.prompt import PromptReading
    from wwmhud.vision.slots import SlotReading

    root = Path(__file__).resolve().parent.parent
    read = {h: HudReader(root / "assets").slots.read(cv2.imread(str(root / "tests" / "fixtures" / f"{h}.png"))) for h in {hand, "skills_fan_ready", "skills_umbrella_q28"}}
    letters, calls, said, wanted = np.zeros((70, 940, 3), np.uint8), [], [], {}
    letters[20:50, 200:700:7] = 255
    title, text, whole, bombs = route
    usual, lit, picture = np.eye(400)[0], np.eye(400)[1], np.zeros((120, 120, 3), np.uint8)
    if areas is not None:
        tracker.watch(areas)
    for i in range(int((since_when - 1) * 15), int(until * 15)):
        age, t = i / 15, 100 + i / 15
        held = read["skills_umbrella_q28" if before is not None and age < before else hand]
        since = age - cast if cast is not None else -1
        if since < 0 or since > 20:
            q = SlotReading("ready", None, usual, picture)
        elif 0.3 < since < 3.2 and dew >= 3 and (again is None or age < again):
            q = SlotReading("ready", None, lit, picture)
        else:
            q = SlotReading("cooldown", Number(math.floor(19.99 - since), False))
        slots = {**held.slots, "Q": q} if held is read["skills_fan_ready"] else held.slots
        look = tracker.looking(t)
        wanted[round(age, 2)] = look
        left = bombs - age
        beads = ([math.ceil(left)] * 2 if 0 < left < 12 and red(age) else []) + more(age)
        reads = {"party": [replace(m, down=True, health=0.0) if wipe(age) or m.me and down(age) else m for m in raid(me_role=role)]} if i % 2 else {"boss": FULL if boss(age) else None, "boss_read": True}
        due = areas is None or 2 * i % tracker.paces(look)["skills"] < 2       # two pictures in every step
        banner = tracker.update(reading(t, skills=replace(held, slots=slots, dew=dew) if due else None, prompt=PromptReading("gold", line_of(age, whole), False, letters, letters) if age >= since_when and seen(age) else None, prompt_read=True,
                                        beads=beads if look == "beads" and i % 3 == 0 else None, **reads))
        if banner is not None:
            tracker.set_text(banner, title, text, 1.0, t)
        said += [(round(age - bombs, 1), w) for _, w in tracker.take_sounds()]
        scene = tracker.scene(t)
        if scene.alert is not None and (not calls or calls[-1][1] != scene.alert.call):
            calls.append((round(age - bombs, 1), scene.alert.call))
    return calls, [(at, w) for at, w in said if w not in ("送货，搬炸弹", "换路送货，搬炸弹", "补伞")], wanted


def near(at):
    return pytest.approx(at, abs=0.15)


def test_a_healer_is_led_through_the_bombs(tracker):
    calls, said, _ = delivery(tracker, cast=30.9, again=33.6)
    assert calls[1:] == [(near(-10), "算珠 留着奶圈"), (near(-2.5), "放奶圈 扇Q"), (near(-2.1), "等炸完 再按"), (near(0), "再按扇Q"), (near(0.6), "送货 搬炸弹")]
    assert said == [(near(-21), "先留奶圈"), (near(-2.5), "放奶圈"), (near(-1), "一"), (near(0), "再按一次")]


@pytest.mark.parametrize("cast", [30.9, 32.3, 32.6, 32.8])
def test_with_the_skills_closed_the_bombs_sound_the_same(tracker, cast):
    """Then the skills are read five times a second only, except around the moment when the second press lights up."""
    said = {}
    for areas in (None, {"alert"}):
        tracker.__init__(Path(__file__).resolve().parent.parent / "assets")
        said[areas is None] = delivery(tracker, cast=cast, again=33.9, areas=areas)[1]
    assert [w for _, w in said[True]] == [w for _, w in said[False]] and "再按一次" in [w for _, w in said[False]]
    assert all(b == pytest.approx(a, abs=0.25) for (a, _), (b, _) in zip(said[True], said[False]))


@pytest.mark.parametrize("areas,expected", [
    ({"strip", "alert", "party", "next"}, {"skills": 1, "buffs": 2, "prompt": 1, "boss": 2, "party": 2, "meter": 80, "field": 2, "lamp": 0}),
    ({"alert", "party", "next"}, {"skills": 6, "buffs": 6, "prompt": 1, "boss": 2, "party": 2, "meter": 80, "field": 2, "lamp": 0}),
    ({"strip", "party", "next"}, {"skills": 1, "buffs": 2, "prompt": 3, "boss": 2, "party": 2, "meter": 80, "field": 0, "lamp": 0}),
    ({"strip", "alert", "next"}, {"skills": 1, "buffs": 2, "prompt": 1, "boss": 2, "party": 3, "meter": 80, "field": 2, "lamp": 0}),
    ({"alert"}, {"skills": 6, "buffs": 6, "prompt": 1, "boss": 2, "party": 3, "meter": 80, "field": 2, "lamp": 0}),
    ({"strip"}, {"skills": 1, "buffs": 2, "prompt": 0, "boss": 6, "party": 10, "meter": 0, "field": 0, "lamp": 0}),
    ({"next"}, {"skills": 6, "buffs": 0, "prompt": 3, "boss": 2, "party": 10, "meter": 0, "field": 0, "lamp": 0}),
    ({"party"}, {"skills": 6, "buffs": 0, "prompt": 0, "boss": 6, "party": 2, "meter": 80, "field": 0, "lamp": 0}),
    (set(), dict.fromkeys(("skills", "buffs", "prompt", "boss", "party", "meter", "field", "lamp"), 0)),
])
def test_how_often_each_part_is_read(tracker, areas, expected):
    fight(tracker, [], 2)                                                # a healer with the fan in hand
    assert tracker._healer
    tracker.watch(areas)
    assert tracker.paces("dice") == expected


def test_with_only_the_skills_open_the_party_is_still_looked_at(tracker):
    """Whatever it says about the player's role: a badge misread once must not end that."""
    tracker.watch({"strip"})
    _, scenes = fight(tracker, [], 6, others=lambda age: 0.4, role="damage")
    assert not tracker._healer and tracker.paces()["party"] == 10
    _, scenes = fight(tracker, [], 10, others=lambda age: 0.4 if age < 5 else 1.0)
    assert tracker._healer and circle(at_age(scenes, 4)).good and not circle(at_age(scenes, 9)).good


def test_what_is_closed_says_nothing_and_what_is_opened_again_catches_up(tracker, monkeypatch):
    """Without the umbrella for so long that the reminder is due while nobody can hear it."""
    monkeypatch.setattr(type(tracker), "_throws", property(lambda self: True))
    def play(seconds, start):
        said = []
        for i in range(int(seconds * 15)):
            t = start + i / 15
            tracker.hud_seen = tracker.buffs_seen_at = t
            tracker.update(reading(t, party=raid()) if i % 2 else reading(t, boss=BossReading(0.5, 0.9, False), boss_read=True))
            said += [w for _, w in tracker.take_sounds()]
        return said

    fight(tracker, [], 2)
    tracker.watch({"strip", "party", "next"})
    assert play(15, 110) == []
    tracker.watch({"strip", "alert", "party", "next"})
    assert play(12, 125) == ["补伞"] and play(10, 137) == []


def test_who_has_no_circle_left_is_warned_three_seconds_before(tracker):
    """In a real raid only 抬血 was heard, in the moment they went off: too late to do anything."""
    calls, said, _ = delivery(tracker, cast=21.0, again=22.0)
    assert calls[1:] == [(near(-10), "算珠要炸"), (near(-3), "准备抬血"), (near(0), "马上抬血"), (near(1.5), "送货 搬炸弹")]
    assert said == [(near(-21), "先留奶圈"), (near(-3), "准备抬血"), (near(-2), "二"), (near(-1), "一"), (near(0), "抬血")]


def test_the_bombs_need_not_be_seen(tracker):
    calls, said, wanted = delivery(tracker, red=lambda age: False)
    assert [w for _, w in said] == ["先留奶圈", "放奶圈", "一", "抬血"] and tracker.bombs.end is None
    looked = [age for age, look in wanted.items() if look == "beads"]
    assert looked[0] == pytest.approx(BOMBS - 14, abs=0.2) and looked[-1] == pytest.approx(BOMBS + 1, abs=0.2)     # only to compare the two


def about(at):
    return pytest.approx(at, abs=0.7)


@pytest.mark.parametrize("late", [2.5, 4.0, 7.0, 15.0])
@pytest.mark.parametrize("red", [True, False])
def test_a_prompt_seen_late_is_timed_from_when_it_began(tracker, late, red):
    """Right after a revival. Counted from when he saw it, 放奶圈 came after the bombs."""
    _, said, _ = delivery(tracker, since_when=late, red=lambda age: red)
    assert said == [(about(max(-21, late - BOMBS + 0.2)), "先留奶圈"), (about(-2.5), "放奶圈"), (about(-1), "一"), (about(0), "抬血")]


@pytest.mark.parametrize("gone", [(2.0, 5.0), (8.0, 9.0), (8.0, 12.0), (14.0, 17.0), (20.0, 22.0)])
def test_the_clock_goes_on_while_the_prompt_is_covered(tracker, gone):
    _, said, _ = delivery(tracker, seen=lambda age: not gone[0] < age < gone[1], red=lambda age: False)
    assert said == [(about(-21), "先留奶圈"), (near(-2.5), "放奶圈"), (near(-1), "一"), (near(0), "抬血")]


@pytest.mark.parametrize("again", [None, 22.0])
def test_a_boss_bar_that_stays_after_a_wipe_changes_nothing(tracker, again):
    calls, said, _ = delivery(tracker, seen=lambda age: age < 12, boss=lambda age: age < 16 or again is not None and age > again, wipe=lambda age: 12 < age < 20, red=lambda age: False)
    assert not {w for _, w in said} & {"放奶圈", "准备抬血", "一", "抬血"} and not {c for _, c in calls} & {"算珠 留着奶圈", "放奶圈 扇Q", "马上抬血"}


@pytest.mark.parametrize("again", [None, 22.0])
def test_after_a_wipe_the_bombs_are_forgotten(tracker, again):
    """Nothing about them any more, neither while waiting nor in a new pull right after."""
    calls, said, _ = delivery(tracker, seen=lambda age: age < 8, boss=lambda age: age < 9 or again is not None and age > again, down=lambda age: 8 < age < 14, red=lambda age: False)
    assert [c for _, c in calls] == ["送货 搬炸弹"] and not {w for _, w in said} & {"先留奶圈", "放奶圈", "准备抬血", "一", "抬血"}


@pytest.mark.parametrize("cast", [None, 24.9])
def test_the_other_route_has_its_own_time(tracker, cast):
    _, said, _ = delivery(tracker, cast=cast, route=("通货·元宝", "飞天镜被封，换路送货！", 75.0, 36.9), until=42.0)
    rest = [(near(-2.5), "放奶圈"), (near(-1), "一")] if cast is None else [(near(-3), "准备抬血"), (near(-2), "二"), (near(-1), "一")]
    assert said == [(near(-21), "先留奶圈"), *rest, (near(0), "抬血")]


def test_a_circle_that_gets_ready_in_the_last_seconds(tracker):
    _, said, _ = delivery(tracker, cast=11.5)                            # ready again 1.5 s before
    assert said == [(near(-21), "先留奶圈"), (near(-2.5), "准备抬血"), (pytest.approx(-1.6, abs=0.25), "放奶圈"), (near(-1), "一"), (near(0), "抬血")]


@pytest.mark.parametrize("cast", [12.5, 12.7, 12.9])
def test_nothing_talks_over_the_moment_they_go_off(tracker, cast):
    """Ready half a second before is too late to be followed."""
    _, said, _ = delivery(tracker, cast=cast)
    assert "放奶圈" not in [w for _, w in said] and said[-2:] == [(near(-1), "一"), (near(0), "抬血")]


def test_a_second_press_that_is_about_to_run_out_is_not_called_for(tracker):
    calls, said, _ = delivery(tracker, cast=30.2)                        # it ends 0.2 s after the bombs
    assert said[-1] == (near(0), "抬血") and "再按一次" not in [w for _, w in said] and "马上抬血" in [c for _, c in calls]


@pytest.mark.parametrize("off", [-2.0, 2.0])
def test_the_red_number_overrules_a_clock_that_is_wrong(tracker, off):
    title, text, whole, _ = ("通货·金丝", "投币备货，转镜送货！", 65.0, BOMBS)
    _, said, _ = delivery(tracker, route=(title, text, whole, BOMBS + off))
    assert said[-3:] == [(about(-2.5), "放奶圈"), (about(-1), "一"), (about(0), "抬血")]


def test_without_dew_there_is_no_second_press(tracker):
    calls, said, _ = delivery(tracker, cast=31.2, dew=1.0)
    assert [c for _, c in calls] == ["送货 搬炸弹", "算珠 留着奶圈", "放奶圈 扇Q", "等炸完 抬血", "马上抬血", "送货 搬炸弹"]
    assert [w for _, w in said] == ["先留奶圈", "放奶圈", "一", "抬血"]


def test_a_second_press_wasted_before_the_bombs_is_followed_by_a_call_to_heal(tracker):
    calls, said, _ = delivery(tracker, cast=31.2, again=32.0)
    assert [c for _, c in calls][-3:] == ["等炸完 抬血", "马上抬血", "送货 搬炸弹"] and said[-1][1] == "抬血"


@pytest.mark.parametrize("dew,last", [(4.0, ["再按扇Q", "再按一次"]), (1.8, ["马上抬血", "抬血"])])
def test_a_circle_cast_in_the_last_moment_is_not_guessed_about(tracker, dew, last):
    """The second press lights up half a second after the first, and by then the bombs have gone off."""
    calls, said, _ = delivery(tracker, cast=32.9, dew=dew)
    assert calls[-2][1] == last[0] and [w for _, w in said] == ["先留奶圈", "放奶圈", "一", last[1]]


def test_a_circle_cast_much_too_early_does_not_count(tracker):
    calls, _, _ = delivery(tracker, cast=24.0)
    assert "等炸完 再按" not in [c for _, c in calls] and (near(-3), "准备抬血") in calls


def test_the_umbrella_in_hand_is_called_out_in_time(tracker):
    _, said, _ = delivery(tracker, before=29.5, cast=31.0, again=33.5)
    assert [(at, w) for at, w in said if w == "换扇子"] == [(near(-5), "换扇子")]


@pytest.mark.parametrize("hand", ["skills_fan_ready", "skills_sword_again"])
def test_nobody_but_a_healer_pays_for_the_bombs(tracker, hand):
    calls, said, wanted = delivery(tracker, role="damage", hand=hand)
    assert [c for _, c in calls] == ["送货 搬炸弹"] and said == [] and set(wanted.values()) == {""}


def test_other_numbers_during_the_delivery_change_nothing(tracker):
    g = np.random.default_rng(3)
    _, said, _ = delivery(tracker, red=lambda age: False, more=lambda age: [int(g.integers(1, 14))] if g.random() < 0.06 else [])
    assert said == [(near(-21), "先留奶圈"), (near(-2.5), "放奶圈"), (near(-1), "一"), (near(0), "抬血")]


def test_the_call_makes_room_once_for_a_marker_behind_it(tracker):
    from wwmhud.vision.prompt import PromptReading

    letters, spare = np.zeros((70, 940, 3), np.uint8), []
    letters[20:50, 200:700:7] = 255
    marked = lambda i: 30 <= i < 33 or 60 <= i < 70     # noqa: E731 - something flashes past; later one really stands there
    for i in range(110):
        t = 100 + i / 15
        banner = tracker.update(reading(t, prompt=PromptReading("gold", i / 200, False, letters, letters), prompt_read=True, boss=FULL, boss_read=True, marked=marked(i)))
        if banner is not None:
            tracker.set_text(banner, "天罗", "注意躲避！", 1.0, t)
        words = tracker.scene(t).words
        spare.append(words.spare if words is not None else None)
    assert all(spare[2:62]) and not any(spare[65:])  # it moves away once and does not come back


# ---- three, two, one -----------------------------------------------------------------------------

def test_the_last_three_seconds_of_a_known_attack_are_counted(tracker):
    _, said = play(tracker, "天罗", "注意躲避！", 6.8, 1.5, until=6.8)
    assert [(at, w) for at, w in said if w in "三二一"] == [(pytest.approx(6.8 - n, abs=0.15), w) for n, w in ((3, "三"), (2, "二"), (1, "一"))]


def test_an_unknown_attack_only_beeps(tracker):
    _, said = play(tracker, "某招", "小心首领横扫，及时卸势！", 6.8, 0.5, until=7.5)
    assert [w for _, w in said] == ["卸势", "#beep"]


def test_a_short_attack_is_not_counted_into_its_own_call(tracker):
    _, said = play(tracker, "童儿追", "躲避布娃娃！还童曲可吸引布娃娃！", 2.95, 0.3, until=3.5)
    assert [w for _, w in said] == ["躲娃娃", "一"]


# ---- what comes next -----------------------------------------------------------------------------

MONEY, FAN, CHARGES = ("千金散尽", "引金光入镜，卸势钱雨！", 6.8), ("算无遗策", "避开扇形，再躲铜镜前后！", 3.9), ("无处可逃", "每段冲刺至少需要借助缠丝拦截一次！", 16.0)
RINGS = ("算无遗策", "跳过扩散环，留意铜镜！", 3.8)


def fight(tracker, prompts, until, others=lambda age: 1.0, cast=None, role="healer", hand="skills_fan_ready", boss=lambda age: 0.9, down=lambda age: False, tired=lambda age: False):
    """A stretch of a fight. `prompts`: (when, title, words, how long the line takes); `others`: the health of everybody but the
    player; `cast`: when he uses the healing circle; `boss`: his health, None while his bar is away. Returns what was said and
    the scene twice a second."""
    import math
    from dataclasses import replace

    import cv2

    from wwmhud.reader import HudReader
    from wwmhud.vision.digits import Number
    from wwmhud.vision.prompt import PromptReading
    from wwmhud.vision.slots import SlotReading

    root = Path(__file__).resolve().parent.parent
    held = HudReader(root / "assets").slots.read(cv2.imread(str(root / "tests" / "fixtures" / f"{hand}.png")))
    said, scenes, now = [], {}, None
    for i in range(int(until * 15)):
        age, t = i / 15, 100 + i / 15
        since = age - cast if cast is not None else -1
        q = SlotReading("cooldown", Number(math.floor(19.99 - since), False)) if 0 <= since < 20 else SlotReading("ready", None, np.eye(400)[0], np.zeros((120, 120, 3), np.uint8))
        now = next((p for p in prompts if 0 <= age - p[0] < p[3] + 1), None)
        line = None
        if now is not None:
            letters = np.zeros((70, 940, 3), np.uint8)
            letters[20:50, 200 + 40 * prompts.index(now) : 700 : 7 + prompts.index(now)] = 255
            line = PromptReading("gold", min(1.0, line_of(age - now[0], now[3])), age - now[0] >= now[3], letters, letters)
        party = [replace(m, health=1.0 if m.me else others(age), down=down(age)) for m in raid(me_role=role)]
        parts = {"party": party} if i % 2 else {"boss": BossReading(boss(age), 0.0 if tired(age) else 0.9, tired(age)) if boss(age) is not None else None, "boss_read": True}
        banner = tracker.update(reading(t, skills=replace(held, slots={**held.slots, "Q": q} if hand == "skills_fan_ready" else held.slots, dew=5.0), prompt=line, prompt_read=True, **parts))
        if banner is not None:
            tracker.set_text(banner, now[1], now[2], 1.0, t)
        said += [(round(age, 1), w) for _, w in tracker.take_sounds()]
        if i % 8 == 7:
            scenes[round(age, 1)] = tracker.scene(t)
    return said, scenes


def at_age(scenes, age):
    return scenes[min(scenes, key=lambda a: abs(a - age))]


def circle(scene):
    return next(c for c in scene.cells if c.group == "hand0" and c.key == "Q")


def soonest(tracker, name):
    """The shortest time from this attack to the next one in the order that is shipped; it changes with every fight that is measured."""
    step = next(s for script in tracker.course.known for s in script if s.name == name)
    return step.ways[0].after[0]


def test_the_attacks_after_this_one_are_shown(tracker):
    _, scenes = fight(tracker, [(1, *MONEY)], 60)
    assert not at_age(scenes, 0.6).coming
    assert [c.name for c in at_age(scenes, 3).coming] == ["躲扇形", "送货 搬炸弹", "滚金球"]
    assert at_age(scenes, 13).coming[0].left == pytest.approx(soonest(tracker, "躲铜镜后") - 12, abs=0.6)
    assert at_age(scenes, 26).coming[0].left == 0                        # late: any moment
    assert not at_age(scenes, 50).coming                                 # it never came, so nobody knows where the fight is


def test_half_a_minute_at_the_drum_does_not_end_a_fight(tracker):
    """Who beats it sees neither a prompt nor the boss's bar."""
    prompts = [(1, "", "躲避布娃娃！还童曲可吸引布娃娃！", 5), (16, "", "奏响还童曲，变身孩童敲击大鼓！", 6)]
    _, scenes = fight(tracker, prompts, 74, boss=lambda age: 0.8 if age < 23 else None)
    assert at_age(scenes, 24).coming and [c.name for c in at_age(scenes, 53).coming] == [c.name for c in at_age(scenes, 24).coming]
    assert not at_age(scenes, 72).coming


def test_the_next_attack_waits_as_long_as_the_group_is_at_its_task(tracker):
    _, scenes = fight(tracker, [(1, "", "投币备货，转镜送货！", 70)], 84)
    waits = at_age(scenes, 55).coming[0], at_age(scenes, 69).coming[0], at_age(scenes, 79).coming[0]
    assert [c.name for c in waits] == ["滚金球"] * 3
    assert waits[0].left == waits[1].left > 5 and waits[2].left == pytest.approx(waits[1].left - 7, abs=1)


@pytest.mark.parametrize("breaks,expected", [(True, "躲扇形"), (False, None)])
def test_an_attack_may_come_later_by_as_much_as_the_boss_was_out_of_breath(tracker, breaks, expected):
    _, scenes = fight(tracker, [(1, *MONEY)], 46, tired=lambda age: breaks and 10 < age < 22)
    assert next((c.name for c in at_age(scenes, 44).coming), None) == expected


def twice_hurt(age):
    return 0.4 if 8 < age < 9.5 or 37 < age < 40 else 1.0


def test_a_healer_keeps_the_circle_until_the_hit_is_there(tracker):
    said, scenes = fight(tracker, [(1, *MONEY), (23.5, *FAN)], 41, others=twice_hurt, cast=9.2)
    words = [(age, w) for age, w in said if w in ("先留奶圈", "抬血")]
    assert [w for _, w in words] == ["先留奶圈", "抬血"] * 2
    assert [age for age, _ in words] == [pytest.approx(a, abs=0.4) for a in (1.1, 8.1, 27.8, 37.1)]        # the second time as soon as he could waste it
    before, after = circle(at_age(scenes, 5)), circle(at_age(scenes, 8.9))
    assert before.keep == pytest.approx(3, abs=0.6) and not before.good
    assert after.keep is None and after.good
    assert circle(at_age(scenes, 25)).keep is None                       # it is not there, so there is nothing to keep


def test_a_circle_that_is_there_is_kept_for_eighteen_seconds(tracker):
    said, scenes = fight(tracker, [(1, *MONEY), (23.5, *FAN)], 41, others=twice_hurt)
    assert [w for _, w in said if w in ("先留奶圈", "抬血")] == ["先留奶圈", "抬血"] * 2
    assert circle(at_age(scenes, 15)).keep is None                       # cast now it is back in time
    assert circle(at_age(scenes, 25)).keep == pytest.approx(12, abs=0.8)


@pytest.mark.parametrize("early", [1.5, 3.6])
def test_a_hit_before_its_time_is_not_waited_for_again(tracker, early):
    hit = 37 - early
    said, scenes = fight(tracker, [(1, *MONEY), (23.5, *FAN)], 41, others=lambda age: 0.4 if age > hit else 1.0)
    assert [(age, w) for age, w in said if age > 23 and w in ("先留奶圈", "抬血")] == [(pytest.approx(hit, abs=0.4), "抬血")]
    after = circle(at_age(scenes, hit + 0.8))
    assert after.keep is None and after.good


def test_a_group_that_is_hurt_already_needs_the_circle_now(tracker):
    said, scenes = fight(tracker, [(1, *MONEY), (23.5, *FAN)], 36, others=lambda age: 0.5 if 14 < age < 40 else 1.0)
    assert circle(at_age(scenes, 21)).keep is None and circle(at_age(scenes, 21)).good
    assert circle(at_age(scenes, 28)).keep == pytest.approx(9, abs=0.8) and not circle(at_age(scenes, 28)).good            # too late for that: it is needed more after the hit
    assert [age for age, w in said if w == "先留奶圈"] == [pytest.approx(1.1, abs=0.4), pytest.approx(25, abs=0.5)]


def test_two_who_are_hurt_can_wait(tracker):
    from wwmhud import tracker as rules

    fight(tracker, [(1, *MONEY)], 4)
    assert tracker._keep(104) == pytest.approx(4, abs=0.6)
    tracker.members[2].health = tracker.members[3].health = 0.3
    assert tracker._keep(104) is not None and rules.KEEP == 18


def test_nothing_is_kept_that_the_game_has_taken_away(tracker):
    fight(tracker, [(1, *MONEY)], 4)
    for i in range(20):
        tracker.update(reading(104 + i / 15, boss=FULL, boss_read=True, prompt_read=True))
    cell = circle(tracker.scene(105.3))
    assert cell.state == "unknown" and cell.keep is None


@pytest.mark.parametrize("title,words,full", [("母子连心", "治疗布娃娃！还童曲可吸引布娃娃！", 9.95), ("破浪回旋", "使用太极击飞木板！", 4.7)])
def test_only_the_three_charges_are_counted_for_a_healer(tracker, title, words, full):
    said, _ = fight(tracker, [(1, title, words, full)], 24)
    assert not {"一", "二", "三"} & {w for age, w in said if age > 1.5 + full}


def test_a_title_that_is_read_late_still_says_where_the_fight_is(tracker):
    fight(tracker, [], 2, boss=lambda age: 0.55)
    letters = np.zeros((70, 940, 3), np.uint8)
    letters[20:50, 200:700:7] = 255
    from wwmhud.vision.prompt import PromptReading

    banner = None
    for i in range(30):
        banner = tracker.update(reading(102 + i / 15, boss=BossReading(0.55, 0.9, False), boss_read=True, prompt_read=True, prompt=PromptReading("gold", line_of(i / 15, 6.8), False, letters, letters))) or banner
        if banner is not None and i in (10, 14):
            tracker.set_text(banner, "" if i == 10 else "知身无我", "注意卸势！", 1.0, 102 + i / 15, final=True)
    assert tracker.course._places and all(script[i].is_it("知身无我|注意卸势！") for script, i in tracker.course._places)


def test_nothing_is_called_when_the_hit_does_not_hurt(tracker):
    said, _ = fight(tracker, [(1, *MONEY)], 20)
    assert "抬血" not in [w for _, w in said]


@pytest.mark.parametrize("hand,role", [("skills_fan_ready", "damage"), ("skills_spear", "damage"), ("skills_spear", "healer")])
def test_only_who_has_the_circle_is_told_to_keep_it(tracker, hand, role):
    said, scenes = fight(tracker, [(1, *MONEY)], 12, others=lambda age: 0.4 if age > 8 else 1.0, role=role, hand=hand)
    assert not {"先留奶圈", "抬血"} & {w for _, w in said} and all(c.keep is None for s in scenes.values() for c in s.cells)
    assert at_age(scenes, 5).coming                                      # but everybody sees what comes


def test_after_a_wipe_the_order_starts_over(tracker):
    _, scenes = fight(tracker, [(1, *MONEY)], 14, down=lambda age: age > 6)
    assert at_age(scenes, 5).coming and not at_age(scenes, 8).coming


def test_the_first_attack_at_full_health_is_a_new_fight(tracker):
    _, scenes = fight(tracker, [(1, *MONEY), (23.5, *FAN), (50, *MONEY)], 54, boss=lambda age: 0.9 if age < 30 else 1.0)
    assert at_age(scenes, 29).coming[0].name == "送货 搬炸弹"
    assert not at_age(scenes, 40).coming                                 # he has all his health back, so that fight is over
    assert at_age(scenes, 53).coming[0].name == "躲扇形" and at_age(scenes, 53).coming[0].left == pytest.approx(soonest(tracker, "躲铜镜后") - 3, abs=0.6)


def test_a_glance_at_another_window_does_not_lose_the_place(tracker):
    fight(tracker, [(1, *MONEY)], 8)
    for i in range(12 * 15):
        tracker.update(reading(108 + i / 15, prompt_read=True, boss_read=True))
    assert not tracker.scene(120).coming                                 # nothing of the fight is in sight
    tracker.update(reading(120.1, boss=FULL, boss_read=True, prompt_read=True))
    assert tracker.scene(120.1).coming[0].name == "躲扇形"


def test_joined_in_the_middle_nothing_is_claimed(tracker):
    _, scenes = fight(tracker, [(1, *RINGS)], 8, boss=lambda age: 0.39)   # he does this twice, and with that much health it may be either of them
    assert not any(s.coming for s in scenes.values())


def test_joined_in_the_middle_his_health_can_say_where_the_fight_is(tracker):
    _, scenes = fight(tracker, [(1, *MONEY)], 8, boss=lambda age: 0.5)    # twice as well, but the first time he has nearly all of it
    assert [(c.name, c.instead) for c in at_age(scenes, 5).coming][:2] == [("钻镜子", False), ("跳两次", False)]


def test_three_charges_hurt_even_when_they_are_blocked(tracker):
    said, scenes = fight(tracker, [(1, *CHARGES)], 45)
    heal = [(age, w) for age, w in said if w in ("准备抬血", "抬血", "绷直别动")]
    assert [w for _, w in heal] == ["准备抬血", "抬血", "抬血", "抬血"]
    assert [age for age, _ in heal] == [pytest.approx(a, abs=0.3) for a in (16.3, 18.5, 22.5, 26.5)]
    assert at_age(scenes, 20).alert.call == "抬血 还有两次" and at_age(scenes, 20).alert.left == pytest.approx(2.5, abs=0.6)
    assert at_age(scenes, 30).alert.call == "抬血 破盾"


def test_who_holds_the_silk_is_still_told_to_stand_still(tracker):
    said, _ = fight(tracker, [(1, *CHARGES)], 30, role="damage", hand="skills_spear")
    assert "绷直别动" in [w for _, w in said] and "抬血" not in [w for _, w in said]


@pytest.mark.parametrize("line,kind,call", [
    ("无法卸势，注意躲避！", "dodge", "躲开"), ("不可卸势！快躲开！", "dodge", "躲开"), ("无法卸势！跳跃躲避！", "jump", "跳"), ("该攻击无法卸势！", "dodge", "别卸 躲开"),
    ("无法躲避，注意治疗！", "heal", "治疗"), ("无法躲避和卸势！", "dodge", "别卸 躲开"), ("无法通过卸势化解，注意躲避！", "dodge", "躲开"), ("快速击破护盾，否则无法躲避！", "attack", "快打"), ("特别注意躲避！", "dodge", "躲开"), ("无法躲避或卸势！", "dodge", "别卸 躲开"), ("不可闪避和卸势，注意治疗！", "heal", "治疗"),
    ("若无法卸势，将被击飞！", "parry", "卸势"), ("不能卸势则全员倒地！", "parry", "卸势"), ("无法卸势将会受到重创！", "parry", "卸势"), ("不能打断则团灭！", "attack", "打断"),
    ("该攻击无法卸势并将会击飞玩家！", "dodge", "别卸 躲开"), ("此招不可卸势且会被击飞！", "dodge", "别卸 躲开"), ("无法卸势的攻击将会来临！", "dodge", "别卸 躲开"),
    ("This attack cannot be deflected and will stun you! Roll away!", "dodge", "别卸 躲开"), ("The boss will use an attack that cannot be deflected!", "dodge", "别卸 躲开"), ("If you cannot deflect, you will be stunned!", "parry", "卸势"),
    ("集合分散伤害！", "move", "集合"), ("摧毁分散的阵眼！", "attack", "快打"), ("躲避分散的落石！", "dodge", "躲开"), ("全员分散！", "move", "分散"), ("迅速散开！", "move", "分散"), ("注意卸势反击！", "parry", "卸势"), ("Cannot Deflect! Dodge or Jump!", "jump", "跳"), ("Can't be deflected!", "dodge", "别卸 躲开")])
def test_what_a_prompt_forbids_is_not_called(line, kind, call):
    """Up to 0.4.0 an unknown boss whose prompt said "cannot be deflected" was answered with "deflect"."""
    meaning = BOOK.explain("没见过的招", line, 0.95)
    assert (meaning.kind, meaning.call) == (kind, call) and "卸势" not in meaning.say.replace(call, "") or kind == "parry"


def swap_through(tracker, *pictures, start=100.0, each=1.5):
    """Holds the weapons of these pictures one after the other."""
    import cv2

    from wwmhud.reader import HudReader

    root = Path(__file__).resolve().parent.parent
    slots = HudReader(root / "assets").slots
    read = [slots.read(cv2.imread(str(root / "tests" / "fixtures" / f"{p}.png"))) for p in pictures]
    for i in range(int(len(read) * each * 30)):
        t = start + i / 30
        tracker.update(reading(t, skills=read[int(i / 30 / each)], party=raid() if i % 2 else None))
    tracker.take_sounds()
    return start + len(read) * each


FAN_AND_SWORD = ("skills_fan_beside_sword", "skills_sword_beside_fan") * 2
FAN_AND_UMBRELLA = ("skills_fan_ready", "skills_umbrella_q28") * 2


@pytest.mark.parametrize("pictures,roles,call", [
    (FAN_AND_SWORD, ["", "fan"], "气竭"),             # up to 0.4.0 the sword was taken for the umbrella, because a fan is beside it
    (FAN_AND_UMBRELLA, ["fan", "umbrella"], "丢伞"),
])
def test_only_who_has_the_umbrella_is_told_to_throw_it(tracker, pictures, roles, call):
    t = swap_through(tracker, *pictures)
    assert sorted(h.role for h in tracker.hands) == roles and tracker._healer
    shown, said = bars(tracker, t, 3, stamina=0.0, exhausted=True)
    assert shown[-1] == call and said == [call]
    after = []                                       # and nobody asks for it to be put up again
    for i in range(40 * 15):
        now = t + 20 + i / 15
        tracker.hud_seen = tracker.buffs_seen_at = now
        tracker.update(reading(now, boss=BossReading(0.5, 0.9, False), boss_read=True))
        after += [w for _, w in tracker.take_sounds()]
    assert ("补伞" in after) == (call == "丢伞")


def test_an_umbrella_is_known_at_once_when_the_program_starts_in_a_fight(tracker):
    """Its Q may be cooling down for half a minute. The E belongs to three styles, but only one of them heals."""
    t = swap_through(tracker, "skills_umbrella_q28", each=1.0)
    assert not tracker._throws or any(m.me and m.role == "healer" for m in tracker.members)
    assert tracker._throws and bars(tracker, t, 2, stamina=0.0, exhausted=True)[0][-1] == "丢伞"


def test_a_weapon_that_is_exchanged_in_the_menu_is_known_anew(tracker):
    """Beside the fan nothing else shows it: the tile for swapping looks the same with an umbrella and with a sword in hand."""
    t = swap_through(tracker, *FAN_AND_UMBRELLA)
    assert tracker._throws
    t = swap_through(tracker, *FAN_AND_SWORD, start=t + 20)
    assert not tracker._throws and bars(tracker, t, 2, stamina=0.0, exhausted=True)[0][-1] == "气竭"
    swap_through(tracker, *FAN_AND_UMBRELLA, start=t + 30)
    assert tracker._throws


def test_with_few_pictures_a_second_one_look_at_a_weapon_has_to_do(tracker):
    """Five a second and a weapon held for a second: that is all there is to see of it."""
    import cv2

    from wwmhud.reader import HudReader

    root = Path(__file__).resolve().parent.parent
    slots = HudReader(root / "assets").slots
    tracker.step = slots.step = 4
    read = [slots.read(cv2.imread(str(root / "tests" / "fixtures" / f"{p}.png"))) for p in FAN_AND_UMBRELLA]
    for i in range(len(read) * 5):
        tracker.update(reading(100 + i / 5, skills=read[i // 5], party=raid()))
    assert sorted(h.role for h in tracker.hands) == ["fan", "umbrella"] and tracker._throws


def test_the_fan_is_known_beside_any_weapon(tracker):
    swap_through(tracker, *FAN_AND_SWORD)
    fan = next(h for h in tracker.hands if h.role == "fan")
    sword = next(h for h in tracker.hands if h is not fan)
    assert fan.proof["fan"] >= 3 and sword.proof["fan"] == sword.proof["umbrella"] == 0
    assert fan.skills["Q"].second_picture is not None and sword.skills["Q"].second_picture is None      # the second press of the fan's Q
