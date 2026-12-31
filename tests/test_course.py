"""What a boss does next."""

import json
from pathlib import Path

import pytest

from wwmhud.course import BETWEEN, DOUBT, LATE, Course
from wwmhud.prompts import PromptBook

ASSETS = Path(__file__).resolve().parent.parent / "assets"
# prompt, shortest and longest time after the one before it, when the group is hurt, and more
SCRIPT = [
    ("火", 0, 0, [7], {}), ("水", 20, 24, [], {}), ("风", 30, 30, [4, 12], {}), ("水", 25, 25, [], {}), ("雷|注意！", 15, 40, [6], {"below": 0.5, "hides": True}),
    ("山|注意！", 50, 52, [], {"or": ["雪"]}), ("火", 10, 10, [], {"after_or": [30, 31]}), ("云", 20, 20, [], {}),
]


def course_of(folder, **more):
    steps = [{"prompt": p, "name": f"{i}{p[0]}", "kind": "dodge", "after": [a, b], "heal": h, **m} for i, (p, a, b, h, m) in enumerate(SCRIPT)]
    (folder / "orders.json").write_text(json.dumps({"某首领": {"steps": steps, **more}}, ensure_ascii=False), encoding="utf-8")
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


def test_joined_in_the_middle_nothing_is_said_before_it_is_certain(course):
    course.see(0.6, 299)
    course.heard("水", 300)
    assert course.coming(301) == [] and course.wounds(301) == []
    course.heard("雷|注意！", 320)
    assert names(course, 321)[0] == "5山"


def test_an_attack_that_comes_only_once_is_certain_at_once(course):
    course.see(0.6, 299)
    course.heard("风", 300)
    assert names(course, 301)[0] == "3水"


def test_an_attack_out_of_order_only_moves_the_next_one(course):
    course.heard("火", 100)
    course.heard("没见过的", 118)
    assert course.coming(119)[0].left == BETWEEN - 1
    course.heard("水", 134)
    assert names(course, 135)[0] == "2风"


def test_two_in_a_row_that_do_not_fit_mean_the_place_was_wrong(course):
    course.see(0.6, 99)
    course.heard("风", 100)
    course.heard("火", 105)                                  # far too early for the second one
    assert names(course, 106)[0] == "3水"
    course.heard("火", 121)
    assert not names(course, 122)                            # it may be either of them
    course.heard("云", 141)
    assert course.place[1] == 7


def test_one_that_comes_only_once_says_where_the_fight_is(course):
    course.see(0.6, 99)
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
    course.heard("火", 100)
    course.heard("水", 121)
    shown = {}
    for i in range(20):
        course.see(0.52 - i * 0.002, 121 + i)                # half of it is gone after ten seconds
        shown[i] = names(course, 121 + i)[0]
    assert shown[9] == "2风" and shown[12] == "4雷"
    assert names(course, 140)[0] == "4雷" and course.coming(140)[0].left == 11             # as soon as the water is over
    course.heard("雷|注意！", 151)
    assert names(course, 152)[0] == "5山"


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
    course.heard("雪", 151)
    assert names(course, 152)[0] == "6火" and course.coming(152)[0].left == 29               # after this one it takes longer
    course.clear()
    course.heard("雷|注意！", 100)
    course.heard("山|注意！", 151)
    assert course.coming(152)[0].left == 9


def test_a_title_that_could_not_be_read(course):
    course.see(0.6, 99)
    course.heard("风", 100)
    course.heard("水", 125)
    course.heard("注意！", 141)                               # only the thunder can be meant now
    assert names(course, 142) == ["5山", "6火", "7云"]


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


def test_the_boss_does_nothing_while_he_is_out_of_breath(course):
    course.heard("火", 100)
    for i in range(121):
        course.pause(115 + i / 10, 12 - i / 10, 0.1)
    assert course.coming(116)[0].left == pytest.approx(11, abs=0.01)
    assert course.coming(124 + LATE + 5)                     # and it may come so much later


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
    course.known[0] = course.known[0][:6]                    # now the first attack comes only once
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


def test_every_attack_of_the_shipped_scripts_is_in_the_prompt_book():
    book, course = PromptBook(ASSETS / "prompts.json"), Course(ASSETS / "orders.json")
    assert len(course.known) >= 4
    for script in course.known:
        for i, step in enumerate(script):
            assert step.name and (i == 0) == (step.after == (0.0, 0.0)) and step.after[0] <= step.after[1]
            for prompt in step.prompts:
                title, _, words = prompt.rpartition("|")
                meaning = book.explain(title, words, 1.0)
                assert meaning.sure and meaning.known == prompt, prompt


# Two raids and three visits to a dungeon of five as they were recorded: when each prompt came, how much health the boss had, and his breaks.
RECORDED = json.loads((Path(__file__).parent / "fixtures" / "orders_seen.json").read_text(encoding="utf-8"))


@pytest.mark.parametrize("name", RECORDED)
def test_recorded_fights_are_foretold(name):
    fight, course = RECORDED[name], Course(ASSETS / "orders.json")
    right, wrong, early, last = 0, [], [], fight["prompts"][0][0] - 3
    health = iter(fight["health"])
    at, value = next(health)
    for t, key in fight["prompts"]:
        shown = None
        while last < t - 0.25:
            last += 0.1
            while at is not None and at <= last:
                course.see(value, at)
                at, value = next(health, (None, None))
            for start in fight["breaks"]:
                if start <= last < start + 12:
                    course.pause(last, start + 12 - last, 0.1)
            shown = course.coming(last, 1)
        if shown:
            step = course._rest(last)[0][0]
            if step.is_it(key):
                right += 1
                early += [shown[0].left] if shown[0].left > 0.5 else []
            else:
                wrong.append((t, key, shown[0].name))
        course.heard(key, t)
        last = t
    assert right >= fight["right"] and len(wrong) <= fight["wrong"], wrong
    assert not early                                         # he never comes before the clock is at zero
