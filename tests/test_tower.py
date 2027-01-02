"""The fights of the tower that want more than the prompts watched: the lamp of 天禄 and the shield of 听梅点雪."""

from pathlib import Path

import numpy as np
import pytest

from wwmhud.prompts import PromptBook
from wwmhud.reader import HudReading
from wwmhud.tracker import LAMP_AGAIN, LIGHTING, Tracker
from wwmhud.vision.boss import BossReading
from wwmhud.vision.prompt import PromptReading

ASSETS = Path(__file__).resolve().parent.parent / "assets"
BOOK = PromptBook(ASSETS / "prompts.json")
NIGHT, WOLVES, SONG = ("长夜", "危！尽快点亮流萤灯"), ("盗光之狼", "击杀盗能源的群狼"), ("长歌相应", "使用狮吼正声扰乱琴师攻击！")
LETTERS = np.zeros((70, 940, 3), np.uint8)
LETTERS[20:50, 200:700:7] = 255


def fight(monkeypatch, healer, light, prompts=(), seconds=90, step=0.1, shield=lambda t: False, skills=lambda t: True, gone=(), bar=lambda t: True, hidden=lambda t: False, fire=lambda t: False, party=None):
    """Runs a fight and returns what was said and every call that was shown, with the seconds. `light` is the lamp at a second,
    `prompts` are (second, title, text, seconds until the line is full); `skills` says when the game shows them, `gone` when all prompts go, `bar` when the
    bar of the boss is there, `hidden` when something lies over the prompt and `fire` when its line looks as if it was burning."""
    monkeypatch.setattr(Tracker, "_healer", property(lambda self: healer))
    tracker, shown = Tracker(ASSETS), []
    for i in range(int(seconds / step)):
        t = 100 + i * step
        banner = next(((t - 100 - a, *p) for a, *p in prompts if 0 <= t - 100 - a < p[2] + 1), None) if not any(x <= t - 100 for x in gone) and not hidden(t - 100) else None
        if skills(t - 100):
            tracker.hud_seen = t
        reading = None if banner is None else PromptReading("gold", min(1.0, banner[0] / banner[3]) if banner[0] < banner[3] else 1 - (banner[0] - banner[3]) / 7, banner[0] >= banner[3] or fire(t - 100), LETTERS, LETTERS)
        lamp = light(t - 100)
        r = HudReading(t, prompt=reading, prompt_read=True, boss=BossReading(None if shield(t - 100) else 0.9, 0.9, False) if bar(t - 100) else None, boss_read=True, party=party, lamp=lamp, lamp_read=True)
        fresh = tracker.update(r)
        if fresh is not None:
            tracker.set_text(fresh, banner[1], banner[2], 1.0, t)
        alert = tracker.scene(t).alert
        if alert is not None and (not shown or shown[-1][1] != alert.call):
            shown.append((round(t - 100, 1), alert.call, alert.text))
    return [(round(t - 100, 1), s) for t, s in tracker.take_sounds()], shown


def test_a_healer_is_sent_for_light_again_and_again(monkeypatch):
    """In the groups that win, the healers feed the lamp from the beginning to the end, not only when it is low."""
    said, shown = fight(monkeypatch, True, lambda t: 0.7, [(0, *WOLVES, 1.0)])
    sent = [t for t, s in said if s == "去补灯" and t > LIGHTING + 2]
    assert len(sent) >= 2 and all(LAMP_AGAIN - 0.2 <= b - a for a, b in zip(sent, sent[1:]))
    assert any(call == "捡绿光补灯 70%" and "按 F" in tip for _, call, tip in shown)


def test_the_others_are_sent_when_half_of_the_light_is_gone(monkeypatch):
    light = lambda t: max(0.3, 0.9 - 0.0105 * t)
    said, _ = fight(monkeypatch, False, light, [(0, *WOLVES, 1.0)], seconds=70)
    sent = [t for t, s in said if s == "去补灯"]
    assert sent and light(sent[0]) == pytest.approx(0.5, abs=0.02)


def test_nobody_is_sent_while_a_light_more_would_be_wasted(monkeypatch):
    assert not [s for t, s in fight(monkeypatch, True, lambda t: 0.93, [(0, *WOLVES, 1.0)])[0] if s == "去补灯" and t > 3]


def test_everybody_hears_once_that_the_lamp_is_nearly_out(monkeypatch):
    for healer in (True, False):
        said, _ = fight(monkeypatch, healer, lambda t: max(0.05, 0.6 - 0.0105 * t), [(0, *WOLVES, 1.0)], seconds=60)
        assert [s for _, s in said].count("灯快灭了") == 1


def test_nothing_is_said_while_it_is_being_lit(monkeypatch):
    """At the beginning it is dark and the prompt of the boss sends everybody."""
    said, _ = fight(monkeypatch, True, lambda t: 0.0 if t < 3 else min(0.8, 0.15 * (t - 2)), [(0, *NIGHT, 5.5)], seconds=14)
    assert [s for _, s in said].count("去点灯") == 1 and not {"灯快灭了", "去补灯"} & {s for _, s in said}


def test_the_lamp_waits_for_a_prompt_to_be_over(monkeypatch):
    said, _ = fight(monkeypatch, True, lambda t: 0.6, [(0, *WOLVES, 1.0), (30, "青瘴环绕", "被点名者远离流萤灯", 3.5)], seconds=45)
    assert not [t for t, s in said if s == "去补灯" and 30.5 < t < 39]


def test_without_that_boss_no_lamp_is_looked_for(monkeypatch):
    said, shown = fight(monkeypatch, True, lambda t: 0.3, [(0, *SONG, 2.9)], seconds=40)
    assert not [s for _, s in said if "灯" in s] and not [c for _, c, _ in shown if "灯" in c]


def test_the_shield_is_counted_and_what_hides_behind_another_prompt_is_told(monkeypatch):
    """Brought down too fast, 听梅点雪 puts up its shield while another prompt is still there, and the game shows none for it."""
    hidden = fight(monkeypatch, False, lambda t: None, [(0, *SONG, 2.9)], seconds=70, shield=lambda t: t > 15)
    assert "弹琴破盾" in [s for _, s in hidden[0]] and "躲开光柱" in [s for _, s in hidden[0]] and "快打" in [s for _, s in hidden[0]]
    told = fight(monkeypatch, False, lambda t: None, [(0, *SONG, 2.9), (14, "古琴三奏", "弹奏古琴快速击破护盾！", 4.8)], seconds=70, shield=lambda t: t > 15)
    assert "弹琴破盾" not in [s for _, s in told[0]] and "快打" in [s for _, s in told[0]]


def test_when_the_bell_is_rung_the_group_is_hit_at_once(monkeypatch):
    """The prompt goes away long before its line is full, and not two seconds later everybody loses a third."""
    task = [(0, *SONG, 2.9), (20, "五音正律", "攻击音符球使其转为正确之音", 40.4)]
    said, shown = fight(monkeypatch, True, lambda t: None, task, seconds=60, gone=(45.0,))
    at = next(t for t, s in said if s == "马上抬血" and t > 20)
    assert 45.4 <= at <= 46.0 and "钟敲对了 马上抬血" in [c for _, c, _ in shown] and "全队抬血" in [c for _, c, _ in shown]
    assert "钟敲对了 马上掉血" in [c for _, c, _ in fight(monkeypatch, False, lambda t: None, task, seconds=60, gone=(45.0,))[1]]
    for end in (28.0, 61.2):                         # ended by something else, and not rung at all
        assert not [c for _, c, _ in fight(monkeypatch, True, lambda t: None, task, seconds=75, gone=(end,))[1] if "敲对" in c]


def test_in_the_fog_the_way_out_is_told_until_the_skills_are_back(monkeypatch):
    """Some are out after twenty seconds and some after forty. Who is still in it can neither heal nor feed the lamp."""
    for healer, then, call in ((True, "马上抬血", "出来了 抬全队"), (False, "快打树", "出来了 先打枯树")):
        said, shown = fight(monkeypatch, healer, lambda t: 0.4, [(0, *WOLVES, 1.0), (20, "青蒿祭仪", "跟随萤火指引，击杀青蒿破除祭仪", 1.0)], seconds=80, skills=lambda t: not 20.5 < t < 57)
        assert [s for t, s in said if 19.5 < t < 56.9] == ["跟着绿光走"], said
        out = next(t for t, c, _ in shown if c == call)
        assert 57.4 <= out <= 57.8 and next(t for t, s in said if s == then and t > 50) == pytest.approx(out, abs=0.2)


BELL = [(0, *SONG, 2.9), (20, "五音正律", "攻击音符球使其转为正确之音", 40.4)]
FOG = [(0, *WOLVES, 1.0), (20, "青蒿祭仪", "跟随萤火指引，击杀青蒿破除祭仪", 1.0)]


def test_a_death_or_a_menu_is_not_the_bell(monkeypatch):
    """It takes the prompt away as well, but together with everything else."""
    away = lambda t: 40 < t < 44  # noqa: E731
    _, shown = fight(monkeypatch, True, lambda t: None, BELL, seconds=52, skills=lambda t: not away(t), bar=lambda t: not away(t), hidden=away)
    assert not [c for _, c, _ in shown if "敲对" in c]


def test_fire_over_the_line_of_a_long_task_does_not_end_it(monkeypatch):
    """A great skill was called for twenty seconds too early in four bells of ten."""
    said, _ = fight(monkeypatch, False, lambda t: None, BELL, seconds=66, fire=lambda t: 25 < t < 26.5 or 39 < t < 40)
    assert [round(t) for t, s in said if s == "没敲响就开大"] == [60]


def test_a_task_that_was_only_covered_for_a_moment_goes_on(monkeypatch):
    said, shown = fight(monkeypatch, True, lambda t: None, BELL, seconds=64, hidden=lambda t: 40 < t < 41.3, gone=(52.0,))
    assert [t for t, s in said if s == "马上抬血" and t > 51] and any(c.startswith("打球") and t > 41 for t, c, _ in shown)


def test_one_picture_with_skills_does_not_lead_out_of_the_fog(monkeypatch):
    """The screen turns grey when somebody falls, and that looks like a row of skills for a moment."""
    said, _ = fight(monkeypatch, True, lambda t: 0.9, FOG, seconds=70, skills=lambda t: not 20.5 < t < 57 or 30 < t < 30.25)
    assert [t for t, s in said if s == "马上抬血"] == [pytest.approx(57.6, abs=0.2)]


def test_the_way_out_of_the_fog_does_not_need_the_bar_of_the_boss(monkeypatch):
    from wwmhud.vision.party import MemberReading

    group = [MemberReading(1.0, False, False, np.full((20, 90, 3), 20 * k, np.uint8), role="damage", me=k == 0) for k in range(10)]
    said, shown = fight(monkeypatch, True, lambda t: 0.9, FOG, seconds=70, skills=lambda t: not 20.5 < t < 57, bar=lambda t: not 20.5 < t < 57, party=group)
    assert [t for t, s in said if s == "马上抬血"] == [pytest.approx(57.6, abs=0.2)] and any(c == "跟绿光 看米数" for _, c, _ in shown)


def test_a_prompt_in_sight_again_when_its_attack_is_over_is_not_called_again(monkeypatch):
    """The lines of hints in the fight with 容鸢 cover the long prompt of the burning sea again and again."""
    sea = [(0, "火海", "搬开连爆炸药桶！", 5.0)]
    said, _ = fight(monkeypatch, True, lambda t: None, sea, seconds=14, hidden=lambda t: 5.2 < t < 5.7)
    assert [s for _, s in said].count("搬炸药桶") == 1


def test_who_is_marked_is_told_to_roar_just_before_the_blades(monkeypatch):
    said, shown = fight(monkeypatch, True, lambda t: None, [(0, *SONG, 2.9)], seconds=12)
    roar = next(t for t, s in said if s == "放狮吼")
    assert 2.5 < roar < 3.5 and any("狮吼" in call for _, call, _ in shown)


def test_all_prompts_of_the_tower_are_short_and_clear():
    for title, text in (NIGHT, WOLVES, SONG, ("", "弹奏古琴快速击破护盾！"), ("", "攻击音符球使其转为正确之音")):
        for healer in (False, True):
            m = BOOK.explain(title, text, 1.0, healer)
            assert m.sure and m.call and m.tip and len(m.call) <= 10 and len(m.tip) <= 28, (text, m.call, m.tip)
