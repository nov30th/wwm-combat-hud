"""The damage ranking next to the party list, and whom to revive first."""

from pathlib import Path

import numpy as np

from wwmhud.ranking import Names, is_damage, places
from wwmhud.reader import HudReading
from wwmhud.tracker import Tracker
from wwmhud.vision.boss import BossReading
from wwmhud.vision.party import MemberReading

PARTY = ["东风夜放花", "小满", "千里", "一川烟草", "不系舟客"]


def test_long_names_are_cut_off_in_the_panel():
    assert places(["一川烟…", "千里", "东风夜…", "不系舟…", "小满"], PARTY) == [3, 5, 2, 1, 4]


def test_better_no_place_than_a_wrong_one():
    assert places(["长风万…", "小满"], ["长风万里", "长风万年", "小满"]) == [None, None, 2]
    assert places(["甲乙丙丁"], PARTY) == [None] * 5


def test_a_misread_name_takes_the_place_that_is_left():
    assert places(["一川烟…", "千里", "东风夜…", "不系舟…", "小满"], ["东风夜放花", "口口", "千里", "一川烟草", "不系舟客"]) == [3, 5, 2, 1, 4]


def test_ten_players_but_only_five_rows():
    assert places(["千里", "小满"], [*PARTY, "山雨"]) == [None, 2, 1, None, None, None]


def test_only_the_damage_page_counts():
    assert is_damage("伤害总量") and is_damage("价害总量")
    assert not any(map(is_damage, ("治疗总量", "承伤总量", "受到伤害", "Damage Taken")))


def test_a_name_is_read_only_once():
    asked = []

    def read(picture):
        asked.append(1)
        return "小满", 0.99

    picture = np.zeros((50, 294, 3), np.uint8)
    picture[12:40, 20:90:6] = 255
    names = Names(read)
    assert names(picture) == names(picture.copy()) == "小满" and len(asked) == 1


def test_the_fallen_with_the_most_damage_comes_first():
    tracker = Tracker(Path(__file__).resolve().parent.parent / "assets")
    name = np.zeros((40, 200, 3), np.uint8)

    def show(down, start):
        for i in range(20):
            party = [MemberReading(0.0 if k in down else 1.0, False, k in down, name, me=k == 0) for k in range(5)]
            tracker.update(HudReading(start + i / 15, party=party, boss=BossReading(0.5, 0.5, False), boss_read=True))
        return tracker.scene(start + 19 / 15).party

    show((), 100)
    assert tracker.rank(["一川烟…", "千里", "东风夜…", "不系舟…", "小满"], PARTY)
    assert [r.place for r in show((), 102)] == [3, 5, 2, 1, 4]
    assert [r.first for r in show((1, 2, 4), 104)] == [False, False, True, False, False]
    # the row of somebody who is down is dark: his name is remembered
    assert not tracker.rank(["一川烟…", "千里", "东风夜…", "不系舟…", "小满"], ["东风夜放花", "", "", "一川烟草", ""])
    assert not any(r.first for r in show((0,), 106))          # nobody revives himself


def test_how_to_revive_the_right_one_is_shown_for_a_while(monkeypatch):
    tracker = Tracker(Path(__file__).resolve().parent.parent / "assets")
    monkeypatch.setattr(type(tracker), "_healer", property(lambda self: True))
    name, side = np.zeros((40, 200, 3), np.uint8), {}
    for i in range(20 * 15):
        party = [MemberReading(0.0 if k in (1, 3) and i > 30 else 1.0, False, k in (1, 3) and i > 30, name, me=k == 0) for k in range(5)]
        tracker.update(HudReading(100 + i / 15, party=party, boss=BossReading(0.5, 0.5, False), boss_read=True))
        if i == 20:
            tracker.rank(["一川烟…", "千里", "东风夜…", "不系舟…", "小满"], PARTY)
        side[i // 15] = tracker.scene(100 + i / 15).side
    assert side[1] == [] and side[5] == ["救4号：按住Ctrl点绿圈"] and side[18] == []
