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


def fight(monkeypatch, healer, light, prompts=(), seconds=90, step=0.1, shield=lambda t: False):
    """Runs a fight and returns what was said and every call that was shown, with the seconds. `light` is the lamp at a second,
    `prompts` are (second, title, text, seconds until the line is full)."""
    monkeypatch.setattr(Tracker, "_healer", property(lambda self: healer))
    tracker, shown = Tracker(ASSETS), []
    for i in range(int(seconds / step)):
        t = 100 + i * step
        banner = next(((t - 100 - a, *p) for a, *p in prompts if 0 <= t - 100 - a < p[2] + 1), None)
        reading = None if banner is None else PromptReading("gold", min(1.0, banner[0] / banner[3]) if banner[0] < banner[3] else 1 - (banner[0] - banner[3]) / 7, banner[0] >= banner[3], LETTERS, LETTERS)
        lamp = light(t - 100)
        r = HudReading(t, prompt=reading, prompt_read=True, boss=BossReading(None if shield(t - 100) else 0.9, 0.9, False), boss_read=True, lamp=lamp, lamp_read=True)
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


def test_who_is_marked_is_told_to_roar_just_before_the_blades(monkeypatch):
    said, shown = fight(monkeypatch, True, lambda t: None, [(0, *SONG, 2.9)], seconds=12)
    roar = next(t for t, s in said if s == "放狮吼")
    assert 2.5 < roar < 3.5 and any("狮吼" in call for _, call, _ in shown)


def test_all_prompts_of_the_tower_are_short_and_clear():
    for title, text in (NIGHT, WOLVES, SONG, ("", "弹奏古琴快速击破护盾！"), ("", "攻击音符球使其转为正确之音")):
        for healer in (False, True):
            m = BOOK.explain(title, text, 1.0, healer)
            assert m.sure and m.call and m.tip and len(m.call) <= 10 and len(m.tip) <= 28, (text, m.call, m.tip)
