"""What a boss does next."""

import json
from dataclasses import replace
from pathlib import Path

import pytest

from wwmhud.course import DOUBT, LATE, Course
from wwmhud.prompts import PromptBook

ASSETS = Path(__file__).resolve().parent.parent / "assets"
# its prompt, when the group is hurt, what comes after it: where to, shortest and longest time, and more; and what else there is to say
SCRIPT = {
    "0火": ("火", [7], [("1水", 20, 24, {}), ("4雷", 20, 24, {"below": 0.5})], {"health": [0.9, 1]}),
    "1水": ("水", [], [("2风", 30, 30, {}), ("4雷", 30, 30, {"below": 0.5})], {}),
    "2风": ("风", [4, 12], [("3水", 25, 25, {}), ("4雷", 25, 25, {"below": 0.5})], {}),
    "3水": ("水", [], [("4雷", 15, 40, {"below": 0.5})], {}),
    "4雷": ("雷|注意！", [6], [("5山", 50, 52, {}), ("5雪", 53, 60, {})], {"hides": True, "health": [0, 0.5]}),
    "5山": ("山|注意！", [], [("6火", 10, 10, {})], {"health": [0, 0.5]}),
    "5雪": ("雪", [], [("6火", 30, 31, {})], {"health": [0, 0.5]}),
    "6火": ("火", [], [("7云", 20, 20, {})], {"health": [0, 0.5]}),
    "7云": ("云", [], [], {"health": [0, 0.5]}),
}


def course_of(folder, steps=SCRIPT, **more):
    attacks = {
        name: {"prompt": prompt, "name": name, "kind": "dodge", "heal": heal, "then": [{"to": to, "after": [a, b], **m} for to, a, b, m in then], **extra}
        for name, (prompt, heal, then, extra) in steps.items()
    }
    (folder / "orders.json").write_text(json.dumps({"某首领": {"attacks": attacks, **more}}, ensure_ascii=False), encoding="utf-8")
    course = Course(folder / "orders.json")
    course.see(1.0, 0)
    course.clear()
    return course


@pytest.fixture()
def course(tmp_path):
    return course_of(tmp_path)


def names(course, t):
    return [c.name for c in course.coming(t)]


def test_the_next_three_with_the_shortest_time_they_ever_took(course):
    course.heard("火", 100)
    assert [(c.name, c.left, c.heal) for c in course.coming(105)] == [("1水", 15, False), ("2风", 45, True), ("3水", 70, False)]


def test_overdue_means_any_moment_and_moves_all_that_follow(course):
    course.heard("火", 100)
    assert [c.left for c in course.coming(123)] == [0, 30, 55]
    assert course.coming(124 + LATE - 1) and not course.coming(124 + LATE + 1)          # it does not come any more: nothing is known now


def test_a_prompt_that_comes_twice_is_told_apart_by_when_it_comes(course):
    course.heard("火", 100)
    course.heard("水", 121)
    assert names(course, 122)[0] == "2风"
    course.heard("风", 151)
    course.heard("水", 176)
    assert names(course, 177)[0] == "4雷"


def test_one_that_was_missed_does_not_matter(course):
    course.heard("火", 100)
    course.heard("风", 152)                                  # another window was in front when the water came
    assert names(course, 153) == ["3水", "4雷", "5山"]
    assert [c.instead for c in course.coming(153, 9)] == [False, False, False, True]


def test_joined_in_the_middle_nothing_is_said_before_it_is_certain(course):
    course.see(0.5, 299)
    course.heard("水", 300)
    assert course.coming(301) == [] and course.wounds(301) == []
    course.heard("雷|注意！", 320)
    assert names(course, 321)[0] == "5山"


def test_an_attack_that_comes_only_once_is_certain_at_once(course):
    course.see(0.6, 299)
    course.heard("风", 300)
    assert names(course, 301)[0] == "3水"


def test_an_attack_out_of_order_changes_nothing(course):
    course.heard("火", 100)
    course.heard("没见过的", 110)
    assert course.coming(111)[0].left == 9
    course.heard("水", 124)
    assert names(course, 125)[0] == "2风"


def test_small_attacks_in_between_never_lose_the_place(tmp_path):
    course = course_of(tmp_path, between=["砸", "火"])       # the first one of the script is also one of them later on
    course.heard("火", 100)
    for t in (103, 108, 112):
        course.heard("砸", t)
    assert names(course, 113)[0] == "1水" and course.coming(113)[0].left == 7
    course.see(0.7, 114)
    course.heard("火", 115)
    assert names(course, 116)[0] == "1水" and course.coming(116)[0].left == 4
    course.clear()
    course.see(0.97, 199)
    course.heard("火", 200)                                  # but with all his health it is a new fight
    assert course.coming(201)[0].left == 19


def test_two_in_a_row_that_do_not_fit_mean_the_place_was_wrong(course):
    course.see(0.53, 99)
    course.heard("风", 100)
    course.heard("水", 105)                                  # far too early for the second one
    assert names(course, 106)[0] == "3水"
    course.heard("水", 110)
    assert course.place is None                              # it may be either of them
    course.heard("雷|注意！", 141)                           # which follows on both
    assert course.place[1] == 4


def test_one_that_comes_only_once_says_where_the_fight_is(course):
    course.see(0.5, 99)
    course.heard("风", 100)
    course.heard("山|注意！", 104)
    assert names(course, 105) == ["6火", "7云"]


def test_the_boss_starts_over_after_a_wipe(course):
    course.heard("火", 100)
    course.heard("水", 121)
    course.see(1.0, 140)
    course.heard("火", 141)                                  # far too early for the second one, and he has all his health
    assert names(course, 142) == ["1水", "2风", "3水"]


def test_with_little_health_left_he_skips_what_stands_before_it(course):
    course.see(0.53, 99)
    course.heard("风", 100)
    shown = {}
    for i in range(1, 20):
        course.see(0.53 - i * 0.004, 100 + i)                # half of it is gone after seven seconds
        shown[i] = [(c.name, c.instead) for c in course.coming(100 + i)][:2]
    assert shown[2] == [("3水", False), ("4雷", False)]
    assert shown[8] == [("4雷", False), ("3水", True)]       # he decides before his prompt appears, so near the limit it may be either
    assert shown[16][0] == ("4雷", False) and "3水" not in dict(shown[16])
    assert course.coming(119)[0].left == 6                   # as soon as the wind is over
    course.heard("雷|注意！", 126)
    assert names(course, 127)[0] == "5山"


def test_what_cannot_be_his_health_is_not_believed(course):
    for t in range(20):
        course.see(0.8 - t * 0.002, 100 + t)
    for t in range(10):
        course.see((0.03, 1.0, 0.45)[t % 3], 120 + t)        # another bar stands in its place
    assert course.health == pytest.approx(0.762)
    course.see(0.74, 131)
    assert course.health == 0.74
    for t in range(int(DOUBT) + 2):
        course.see(0.3, 140 + t)                             # unless it stays like that: then the first one was wrong
    assert course.health == 0.3


def test_his_bar_is_not_looked_at_while_something_else_stands_there(course):
    course.see(0.45, 100)
    course.heard("雷|注意！", 101)
    for t in range(60):
        course.see(0.02, 101 + t)
    assert course.health == 0.45


def test_one_of_two_attacks(course):
    course.see(0.4, 99)
    course.heard("雷|注意！", 100)
    assert [(c.name, c.left, c.instead) for c in course.coming(145)] == [("5山", 5, False), ("5雪", 8, True)]      # nobody knows what comes after that
    assert names(course, 153) == ["5山", "5雪"] and names(course, 155) == ["5雪", "6火", "7云"]      # the first one would have come by now
    course.heard("雪", 155)
    assert names(course, 156)[0] == "6火" and course.coming(156)[0].left == 29               # after this one it takes longer
    course.clear()
    course.heard("雷|注意！", 100)
    course.heard("山|注意！", 151)
    assert course.coming(152)[0].left == 9


def test_a_title_that_could_not_be_read(course):
    course.see(0.6, 99)
    course.heard("风", 100)
    course.heard("水", 125)
    course.heard("注意！", 141)                               # only the thunder can be meant now
    assert names(course, 142) == ["5山", "5雪"]


def test_started_in_the_middle_of_an_attack_the_first_prompt_is_not_taken_for_the_beginning(tmp_path):
    course_of(tmp_path)
    course = Course(tmp_path / "orders.json")                # his health has not been read yet
    course.heard("火", 100)
    assert not names(course, 101)


def test_words_that_many_bosses_use_do_not_start_a_script(course):
    course.heard("注意！", 100)
    assert not names(course, 101)


def test_the_same_prompt_seen_again_changes_nothing(course):
    course.heard("火", 100)
    course.heard("火", 103)
    assert course.coming(105)[0].left == 15
    course.heard("水", 121)
    course.heard("风", 151)
    course.heard("风", 170)                                  # something had covered it; it comes only once, so it can only be this one
    assert course.coming(171)[0].left == 5


def test_the_clock_runs_on_while_the_boss_is_out_of_breath(course):
    course.heard("火", 100)
    for _ in range(100):
        course.pause(0.1)
    assert course.coming(116)[0].left == 4                   # in two of three breaks he attacked as if there was none
    assert course.coming(124 + LATE + 9)                     # and in the others so much later


def test_when_the_group_will_be_hurt(course):
    course.heard("火", 100)
    assert course.wounds(101)[:3] == [6, 53, 61]             # by the prompt on the screen, then twice by the third
    assert course.wounds(108)[0] == 46


def test_a_prompt_that_had_been_there_before_it_was_seen(course):
    course.heard("火", 100)
    course.correct(96)
    assert course.coming(100)[0].left == 16


def test_of_some_bosses_only_the_beginning_is_known(tmp_path):
    course = course_of(tmp_path, opening=True)
    course.heard("火", 100)
    assert names(course, 101)
    course.clear()
    course.see(0.5, 299)
    course.heard("风", 300)                                  # later in the fight anything can come after it
    assert not names(course, 301)


def test_a_new_pull_is_not_taken_for_a_later_part_of_the_old_one(course):
    course.see(0.45, 99)
    course.heard("雷|注意！", 100)
    course.heard("山|注意！", 150)
    course.see(0.97, 159)                                    # all were dead, and he has been attacked again
    course.heard("火", 160)                                  # it is also what comes ten seconds after the last one
    assert names(course, 161) == ["1水", "2风", "3水"]
    course.see(0.96, 170)
    assert course.health == 0.96                             # what he had before does not count any more


def test_the_first_prompt_may_come_before_the_bar_of_the_next_boss(tmp_path):
    course = course_of(tmp_path)
    course.see(0.01, 90)                                     # the one before him has just died
    course.known[0] = tuple(replace(s, ways=tuple(w for w in s.ways if w.to < 7)) for s in course.known[0][:7])      # now the first attack comes only once
    course.heard("火", 100)
    for i in range(10):
        course.see(1.0, 101 + i)
    assert names(course, 111) == ["1水", "2风", "3水"] and course.health == 1.0


def test_another_bar_that_is_full_does_not_begin_a_new_fight(course):
    course.see(0.45, 99)
    course.heard("雷|注意！", 100)
    for i in range(12):
        course.see(1.0, 138 + i)                             # it stands in the place of his own, up to the next prompt
    course.heard("山|注意！", 150)
    course.see(1.0, 159)
    course.heard("火", 160)
    assert names(course, 161) == ["7云"]


@pytest.mark.parametrize("prompt,after,over", [("水", 3, False), ("水", 6, True), ("雷|注意！", 12, False), ("雷|注意！", 24, True)])
def test_when_he_is_back_at_full_health_the_old_fight_is_over(course, prompt, after, over):
    course.see(0.6, 299)
    course.heard("风", 300)
    if prompt != "水":
        course.see(0.45, 310)
    course.heard(prompt, 326)
    for i in range(after + 1):
        course.see(1.0, 330 + i)                             # where another bar can stand it takes longer to be sure
    assert bool(names(course, 330 + after)) != over


def test_without_a_file_nothing_is_known(tmp_path):
    empty = Course(tmp_path / "none.json")
    empty.see(1.0, 99)
    empty.heard("火", 100)
    assert empty.coming(101) == [] and empty.wounds(101) == []


def test_where_the_group_has_a_task_the_next_attack_waits_for_the_end_of_it(tmp_path):
    attacks = {
        "送": {"prompt": "送货", "name": "送", "kind": "interact", "then": [{"to": "球", "after": [44, 60], "gone": [17, 18]}]},
        "球": {"prompt": "球", "name": "球", "kind": "move", "then": [{"to": "鼠", "after": [40, 47]}]},
        "鼠": {"prompt": "鼠", "name": "鼠", "kind": "move"},
    }
    (tmp_path / "orders.json").write_text(json.dumps({"某首领": {"attacks": attacks}}, ensure_ascii=False), encoding="utf-8")
    course = Course(tmp_path / "orders.json")
    course.see(1.0, 99)

    def left(until):
        """What is shown right after each of these times; the prompt is on the screen up to the last but one."""
        out = []
        for t in until:
            course.shown(t)
            out.append(course.coming(t + 0.1)[0].left)
        return out

    course.heard("送货", 100)
    assert left([110, 120]) == pytest.approx([33.9, 23.9])   # nobody has ever been faster
    assert left([130, 140, 200]) == pytest.approx([17] * 3)  # not before they are done, and that may take long
    assert [round(course.coming(t)[0].left) for t in (202, 210, 217, 230)] == [15, 7, 0, 0]
    assert course.coming(218 + LATE - 1) and not course.coming(218 + LATE + 1)
    course.heard("球", 219)
    assert names(course, 220) == ["鼠"]
    course.clear()
    course.heard("送货", 300)                                # a slow one, and its last seconds were not seen
    for i in range(110):
        course.shown(300 + i)
    course.heard("球", 430)
    assert names(course, 431) == ["鼠"]
    course.clear()
    course.heard("送货", 300)                                # a quick one; nobody was ever so quick, so it may also be something in front of it
    course.shown(310)
    assert course.coming(312)[0].left == 32
    course.heard("球", 327)
    assert names(course, 328) == ["鼠"]


def test_what_follows_in_every_case_is_shown_although_the_place_is_not_certain(tmp_path):
    def attack(prompt, *then):
        return {"prompt": prompt, "name": prompt, "kind": "move", "then": [{"to": to, "after": [a, a + 2]} for to, a in then]}

    attacks = {"一甲": attack("甲", ("一乙", 20)), "一乙": attack("乙", ("一丙", 30)), "一丙": attack("丙", ("二甲", 10)), "二甲": attack("甲", ("二乙", 22)), "二乙": attack("乙", ("丁", 30)), "丁": attack("丁", ("一甲", 9))}
    (tmp_path / "orders.json").write_text(json.dumps({"某首领": {"attacks": attacks}}, ensure_ascii=False), encoding="utf-8")
    course = Course(tmp_path / "orders.json")
    course.heard("甲", 100)                                  # the first or the second time
    assert course.place is None and [(c.name, c.left) for c in course.coming(105)] == [("乙", 15)]
    course.heard("乙", 121)
    assert course.coming(122) == []
    course.heard("丁", 152)
    assert names(course, 153) == ["甲", "乙", "丙"]


def test_an_attack_that_was_missed_while_its_place_was_lost(course):
    course.heard("火", 100)
    assert not course.coming(145)                            # the water did not come, so it was not seen
    course.heard("风", 152)
    assert names(course, 153)[0] == "3水"


def test_when_all_of_them_are_late_the_last_one_stays(course):
    course.see(0.45, 99)
    course.heard("雷|注意！", 100)
    assert names(course, 153)[:2] == ["5山", "5雪"] and names(course, 159)[0] == "5雪" and names(course, 170)[0] == "5雪"


def test_what_came_while_nobody_looked_is_not_announced(course):
    course.heard("风", 100)
    course.see(0.7, 110)
    course.see(0.69, 140)                                    # another window was in front, and the water must have come in that time
    assert not course.coming(141) and course.wounds(141) == []
    course.heard("雷|注意！", 150)
    assert names(course, 151) == ["5山", "5雪"]


def test_the_first_pictures_of_his_bar_may_be_wrong(course):
    course.see(0.62, 100)
    for t, health in ((130, 0.40), (130.5, 0.42), (131, 0.55), (131.5, 0.55)):       # something else stood in its place, and it is just changing back
        course.see(health, t)
    assert course.health == 0.55
    course.see(0.61, 140)
    assert course.health == 0.55                             # but later it does not rise any more


def test_his_health_says_which_of_several_it_is(course):
    course.see(0.3, 499)
    course.heard("火", 500)                                  # the other one only comes at the beginning
    assert names(course, 501) == ["7云"]


def test_a_heal_is_kept_for_what_may_come_as_well(course):
    course.heard("火", 100)
    assert [round(w) for w in course.wounds(101)] == [6, 53, 61, 95]         # the last one by the thunder
    course.see(0.5, 102)                                     # so close to the limit it may be the water or the thunder
    assert names(course, 103)[:2] == ["4雷", "1水"] and [round(w) for w in course.wounds(103)] == [4, 23]


def test_no_heal_is_kept_for_what_waits_for_the_group(tmp_path):
    attacks = {"送": {"prompt": "送货", "name": "送", "kind": "interact", "heal": [37], "then": [{"to": "雨", "after": [44, 60], "gone": [10, 17]}]}, "雨": {"prompt": "雨", "name": "雨", "kind": "move", "heal": [7]}}
    (tmp_path / "orders.json").write_text(json.dumps({"某首领": {"attacks": attacks}}, ensure_ascii=False), encoding="utf-8")
    course = Course(tmp_path / "orders.json")
    course.heard("送货", 100)
    for i in range(1200):
        course.shown(100 + i / 10)
    assert course.wounds(120) == [17] and course.wounds(219.9) == []         # they may take two minutes
    assert course.wounds(222) == [pytest.approx(219.9 + 17 - 222)]           # now they are done


def test_every_attack_of_the_shipped_scripts_is_in_the_prompt_book():
    book, course = PromptBook(ASSETS / "prompts.json"), Course(ASSETS / "orders.json")
    assert len(course.known) >= 14
    for script in course.known:
        reached = {w.to for step in script for w in step.ways}
        between = course._between[id(script)]
        assert all(book.explain("", k, 1.0).known == k for k in between)
        assert reached >= set(range(1, len(script))), "nothing leads there"
        for step in script:
            title, _, words = step.prompt.rpartition("|")
            meaning = book.explain(title, words, 1.0)
            assert step.name and meaning.sure and meaning.known == step.prompt, step.prompt
            assert 0 <= step.health[0] <= step.health[1] <= 1
            for w in step.ways:
                assert 0 < w.after[0] <= w.after[1] and (w.gone is None or 0 <= w.gone[0] <= w.gone[1] <= w.after[1])
            assert len([w for w in step.ways if w.below]) < 2 and len({w.to for w in step.ways}) == len(step.ways)


# Fights as they were recorded, of the player's own groups with NPCs and of groups of players: when each prompt came and when it was gone,
# if it was the first one of a new pull, how much health the boss had, and his breaks.
# ---- groups unlike those that were measured ---------------------------------------------------

ROUND = {
    "1火": ("火", [], [("2水", 20, 24, {})], {"health": [0.9, 0.94]}),
    "2水": ("水", [], [("3火", 20, 24, {})], {"health": [0.78, 0.84]}),
    "3火": ("火", [], [("4风", 20, 24, {})], {"health": [0.6, 0.7]}),              # the same words as at the beginning
    "4风": ("风", [], [("5水", 20, 24, {})], {"health": [0.4, 0.5]}),
    "5水": ("水", [], [("6云", 20, 24, {})], {"health": [0.2, 0.3]}),
    "6云": ("云", [], [], {"health": [0.05, 0.1]}),
}


def test_a_group_that_hurts_him_less_than_all_before_it_is_followed_as_well(tmp_path):
    course = course_of(tmp_path, ROUND)
    for t, key, health in ((0, "火", 0.99), (22, "水", 0.96), (44, "火", 0.84), (66, "风", 0.79), (88, "水", 0.7)):
        course.see(health, t - 0.5)
        course.heard(key, t)
    assert names(course, 90) == ["6云"]


def test_the_words_of_the_next_attack_begin_a_new_fight_when_he_has_all_his_health_again(tmp_path):
    course = course_of(tmp_path, ROUND)
    course.see(0.97, 0)
    course.heard("火", 0)
    course.see(0.82, 21)
    course.heard("水", 22)
    course.see(0.98, 43)                     # all died, and the first attack is announced with the words that were due anyway
    course.heard("火", 44)
    assert names(course, 45) == ["2水", "3火", "4风"]


def test_the_first_attack_may_come_before_anybody_has_hit_him(tmp_path):
    course = course_of(tmp_path, ROUND)
    course.see(1.0, 0)
    course.heard("火", 1)
    assert names(course, 2) == ["2水", "3火", "4风"]


@pytest.mark.parametrize("health,ahead", [(0.24, ["6云"]), (0.55, ["6云"]), (0.79, ["3火", "4风", "5水"]), (0.74, ["3火", "4风", "5水"]), (0.1, ["6云"])])
def test_joining_a_fight_looks_at_his_health_but_allows_for_slower_and_quicker_groups(tmp_path, health, ahead):
    """Half as much damage as the slowest that was measured, and a quarter more than the quickest."""
    course = course_of(tmp_path, ROUND)
    course.see(health, 0)
    course.heard("水", 1)
    assert names(course, 2) == ahead


def test_a_reading_that_is_off_by_a_little_does_not_make_the_forecast_jump(course):
    """Right at the limit where he skips an attack: each reading is off by up to 0.7 percent."""
    course.heard("火", 100)
    seen = []
    for i, health in enumerate((0.535, 0.522, 0.531, 0.518, 0.53, 0.523, 0.517, 0.528)):
        course.see(health, 101 + i / 5)
        seen.append(tuple(names(course, 101 + i / 5)))
    assert sum(x != y for x, y in zip(seen, seen[1:])) <= 1, seen


TWICE = {
    "1火": ("火", [], [("2火", 30, 31, {})], {"health": [0.5, 0.7]}),
    "2火": ("火", [], [("3水", 27, 29, {})], {"health": [0.2, 0.6]}),
    "3水": ("水", [], [], {}),
}


@pytest.mark.parametrize("health", [0.55, 0.1])
def test_the_same_prompt_twice_in_a_row_is_two_attacks(tmp_path, health):
    """Also when only one of the two places fits the health he has then."""
    course = course_of(tmp_path, TWICE)
    course.see(0.65, 0)
    course.heard("火", 1)
    for t in range(2, 32):
        course.see(0.65 + (health - 0.65) * t / 32, t)
    course.heard("火", 32)
    assert names(course, 33) == ["3水"]


def test_a_small_attack_that_comes_at_any_time_says_where_the_fight_is_only_at_its_beginning(tmp_path):
    course = course_of(tmp_path, ROUND, between=["火"])
    course.see(0.65, 0)
    course.heard("火", 1)
    assert names(course, 2) == []
    course.clear()
    course.see(0.97, 50)
    course.heard("火", 51)
    assert names(course, 52) == ["2水", "3火", "4风"]


def test_a_fight_that_begins_again_is_noticed_although_nobody_saw_the_group_die(tmp_path):
    course = course_of(tmp_path, ROUND, between=["火"])
    course.see(0.45, 0)
    course.heard("风", 1)
    assert names(course, 2) == ["5水", "6云"]
    for t in range(6, 9):                    # somebody has hit him already, so his bar is not quite full
        course.see(0.98, t)
    assert names(course, 8) == ["5水", "6云"]
    course.heard("火", 9)                    # and the first attack is one of those that may come at any time
    assert names(course, 10) == ["2水", "3火", "4风"]


def test_nearly_all_his_health_back_for_some_seconds_ends_the_old_fight(tmp_path):
    course = course_of(tmp_path, ROUND)
    course.see(0.45, 0)
    course.heard("风", 1)
    for t in range(3, 9):
        course.see(0.98, t)
    assert names(course, 9) == []


UNSEEN = {
    "1火": ("火", [], [("2水", 17, 31, {})], {}),
    "2水": ("水", [], [("3风", 16, 18, {})], {"brief": True}),
    "3风": ("风", [], [("4云", 10, 10, {})], {}),
    "4云": ("云", [], [], {}),
}


def test_what_follows_a_prompt_that_is_easily_missed_does_not_wait_for_it(tmp_path):
    course = course_of(tmp_path, UNSEEN)
    course.heard("火", 0)
    left = lambda t: [(c.name, round(c.left, 1)) for c in course.coming(t)]  # noqa: E731
    assert left(10) == [("2水", 7), ("3风", 23), ("4云", 33)]
    assert left(25) == [("2水", 0), ("3风", 8), ("4云", 18)]                # it may have been there already
    assert left(32) == [("3风", 1), ("4云", 11)]                            # now it must have been
    assert left(48) == [("3风", 0), ("4云", 10)]
    course.heard("风", 49)
    assert left(50) == [("4云", 9)]


def test_two_in_a_row_that_nobody_saw(tmp_path):
    """The second wave of the donkeys of 睡道人 has the same two prompts as the first, and often all of it is read as one."""
    course = course_of(tmp_path, {
        "1门": ("门", [], [("2跑", 5, 7, {})], {}),
        "2跑": ("跑", [], [("3门", 15, 18, {})], {}),
        "3门": ("门", [], [("4跑", 3, 7, {})], {"brief": True}),
        "4跑": ("跑", [], [("5阵", 20, 26, {})], {"brief": True}),
        "5阵": ("阵", [], [("6牢", 14, 16, {})], {}),
        "6牢": ("牢", [], [], {}),
    })
    course.heard("门", 0)
    course.heard("跑", 6)
    left = lambda t: [(c.name, round(c.left, 1)) for c in course.coming(t)]  # noqa: E731
    assert left(10) == [("3门", 11), ("4跑", 14), ("5阵", 34)]
    assert left(25) == [("4跑", 0), ("5阵", 19), ("6牢", 33)]                # the gate must have been there
    assert left(32) == [("5阵", 12), ("6牢", 26)]                            # and the herd as well
    course.heard("阵", 49.5)
    assert left(50) == [("6牢", 13.5)]


def test_a_brief_prompt_that_was_seen_sets_the_clock(tmp_path):
    course = course_of(tmp_path, UNSEEN)
    course.heard("火", 0)
    course.heard("水", 25)
    assert [(c.name, c.left) for c in course.coming(26)] == [("3风", 15), ("4云", 25)]


RECORDED = json.loads((Path(__file__).parent / "fixtures" / "orders_seen.json").read_text(encoding="utf-8"))


@pytest.mark.parametrize("name", RECORDED)
def test_recorded_fights_are_foretold(name):
    fight, course = RECORDED[name], Course(ASSETS / "orders.json")
    right, wrong, early, last, gone = 0, [], [], fight["prompts"][0][0] - 3, 0
    health = iter(fight["health"])
    at, value = next(health)
    for t, key, until, again in fight["prompts"]:
        shown, options = [], []
        while last < t - 0.25:
            last += 0.1
            while at is not None and at <= last:
                course.see(value, at)
                at, value = next(health, (None, None))
            if last <= gone:
                course.shown(last)
            if any(a <= last < b for a, b in fight["breaks"]):
                course.pause(0.1)
            shown, options = course.coming(last, 1), course._rest(last)[:1]
        small = any(key in course._between[id(script)] for script, _ in course._places)      # nobody claims to know when these come
        if shown and not again:
            when = next((when for step, when, _ in options[0] if step.is_it(key)), None)
            if when is None and not small:
                wrong.append((t, key, [step.name for step, _, _ in options[0]]))
            elif when is not None:
                right += 1
                early += [(t, key, round(when - last, 1))] if when - last > 0.5 else []
        course.heard(key, t)
        last, gone = t, until
    assert right >= fight["right"] and len(wrong) <= fight["wrong"], wrong
    assert len(early) <= fight.get("early", 0), early        # he hardly ever comes before the clock is at zero
