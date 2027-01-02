"""The global client: its prompts are English, everything else is the same."""
import json
from pathlib import Path

import numpy as np
import pytest

from wwmhud.course import Course
from wwmhud.prompts import PromptBook

ASSETS = Path(__file__).resolve().parent.parent / "assets"
TABLE = json.loads((ASSETS / "english.json").read_text(encoding="utf-8"))
SAME = [tuple(row) for row in TABLE["same"]]


@pytest.fixture()
def book():
    b = PromptBook(ASSETS / "prompts.json", ASSETS / "english.json")
    b.speak(True)
    return b


def both(book, title, line, chinese_title, chinese_line, **more):
    """What the English words mean, and what the Chinese ones do."""
    abroad = book.explain(title, line, 0.95, **more)
    book.speak(False)
    home = book.explain(chinese_title, chinese_line, 0.95, **more)
    book.speak(True)
    return abroad, home


@pytest.mark.parametrize("row", SAME, ids=[r[0] for r in SAME])
def test_an_english_prompt_means_what_its_chinese_twin_means(book, row):
    title, line, *chinese = row
    for healer in (False, True):
        abroad, home = both(book, title, line, *chinese, healer=healer)
        assert abroad == home and abroad.known and abroad.sure, title
    readings = [(title.replace(" ", ""), line), (title, ""), (title[1:-1], line[3:]), (title, line.lower())]
    if len(line) > 40:                               # such a line scrolls through its window
        readings += [(title, line[len(line) // 3 :]), (title, line[: len(line) * 2 // 3])]
    for a, b in readings:
        assert book.explain(a, b, 0.95).known == home.known, (a, b)


@pytest.mark.parametrize("title,line,known", [       # as they were read from videos
    ("eam] XiaoHanYuurevivDe a d ly W a v e s", "Waves incoming! Dion't get pushed in!", "注意躲避，避免被产生的浪潮推入海中！"),
    ("PhantomSlash", "Unavoidable Bleed! Keep healinghgWar", "无法躲避，叠加流血，注意治疗！"),
    ("Wraith Wave", "PronisUse the coffins for cover!3", "躲到影棺身后阻挡追魂波！"),
    ("Returning Wraith", "MasterofJianghin", "寻棺归煞"),
    ("Thousand Tides", "vaves and break River Master's shield! ne Sword Holds Ten Tho", "躲避不断出现的浪潮，击破河伯的护盾！"),
    ("TidalDevastation", "Pijump to avoid all expanding tides!", "跳跃躲过所有扩散的激浪！"),
    ("Separated Coffin", "e the real coffin away and leave the Shadow Coffin behind!Ziark", "搬离真棺，留下影棺！"),
])
def test_names_of_players_and_cut_off_ends_do_no_harm(book, title, line, known):
    assert book.explain(title, line, 0.95).known.split("|")[-1] == known


@pytest.mark.parametrize("title,line,kind", [
    ("Some New Attack", "Deflect to avoid the attack!", "parry"),
    ("Some New Attack", "Cannot Deflect! Roll away!", "dodge"),
    ("Some New Attack", "Watch out and dodge the attack!", "dodge"),
    ("Some New Attack", "Heal when necessary!", "heal"),
    ("Some New Attack", "Stay away from the group.", "move"),
    ("Phantom Slash", "Gather behind the pillar and share the damage!", "move"),       # the name alone is not enough when something else stands there
])
def test_a_prompt_nobody_knows_is_told_by_its_words(book, title, line, kind):
    meaning = book.explain(title, line, 0.95)
    assert meaning.kind == kind and meaning.known not in {r[3] for r in SAME}


def test_the_course_of_a_fight_follows_english_prompts_too(book):
    def next_after(titles, english):
        course = Course(ASSETS / "orders.json")
        course.see(1.0, 0.0)
        rows = {r[2]: r for r in SAME}
        for i, title in enumerate(titles):
            row = rows[title]
            book.speak(english)
            meaning = book.explain(*(row[:2] if english else row[2:]), 0.95)
            course.heard(meaning.known, 10.0 + 12 * i)
        return [(c.name, c.kind) for c in course.coming(12.0 + 12 * (len(titles) - 1))]

    fight = ["三击斫浪", "浪涌千叠"]
    assert next_after(fight, True) == next_after(fight, False) != []


def test_the_chinese_client_is_not_touched_by_any_of_this():
    plain, both_ = PromptBook(ASSETS / "prompts.json"), PromptBook(ASSETS / "prompts.json", ASSETS / "english.json")
    assert not both_.english and both_.known == plain.known and both_.windups() == plain.windups() and both_.phrases() == plain.phrases()
    for line, entry in plain.known.items():
        for title in ["", *entry.get("title", []), *entry.get("titles", {})]:
            assert both_.explain(title, line, 0.95) == plain.explain(title, line, 0.95)


def test_its_long_titles_are_read_whole():
    from wwmhud.reader import HudReader

    reader = HudReader(ASSETS).prompt
    frame = np.zeros((520, 1040, 3), np.uint8)
    size = reader.ornament.shape[0]
    top, left = 140 - size // 2, 519 - size // 2
    frame[top : top + size, left : left + reader.ornament.shape[1]] = reader.ornament[..., None]
    assert reader.read(frame).title_image.shape[1] == 481
    reader.wide = True
    assert reader.read(frame).title_image.shape[1] >= 1030


NEW = [(title, line) for line, entry in TABLE["new"].items() for title in [*entry.get("title", []), *entry.get("titles", {})]]


@pytest.mark.parametrize("title,line", NEW, ids=[t for t, _ in NEW])
def test_a_boss_only_the_global_client_has(book, title, line):
    """Every attack is told from all the others, also by what is left of its words while they scroll."""
    entry = TABLE["new"][line]
    wanted = entry.get("titles", {}).get(title, entry)
    readings = [(title, line), (title.replace(" ", ""), line)] + ([(title, line[3:]), (title, line[len(line) // 3 :])] if len(line) > 40 else [])
    for a, b in readings:
        meaning = book.explain(a, b, 0.95)
        assert (meaning.call, meaning.tip, meaning.sure) == (wanted["call"], wanted["tip"], True), (a, b)
    assert meaning.kind in ("parry", "dodge", "jump", "move", "heal", "attack", "interact", "info")
    while wanted:                                    # short enough to be read in a fight
        assert len(wanted["call"]) <= 10 and len(wanted["tip"]) <= 28, wanted
        wanted = wanted.get("then")


@pytest.mark.parametrize("title,line,first,second,hits", [
    ("Magnetic Slash", "Leave the fan-shaped warning area to avoid being pulled.", "离开黄扇形 退远", "远离 大金圈要炸", (3.2, 6.3)),
    ("Dual-Weapon Skill - Colossal Blade", "Watch out and dodge the attack!", "躲扇形", "抬血", (4.7, 8.2)),
    ("Dual-Weapon Skill - Hheng Blade", "Use the extra skill to create a floral wall and block attacks!", "放花墙 躲墙后", "抬血", (6.8, 9.7)),
])
def test_an_attack_that_hits_before_its_line_is_full_still_ends_after_it(title, line, first, second, hits):
    """The second hit was measured from the full line, the program counts it from the first one."""
    from test_rules import play

    from wwmhud.tracker import Tracker

    tracker = Tracker(ASSETS)
    tracker.speak(True)
    entry = TABLE["new"][line]
    shown, _ = play(tracker, title, line, entry.get("titles", {}).get(title, entry)["windup"], 1.5)
    one, two = ([age for age, call, _ in shown if call == c] for c in (first, second))
    assert one[-1] == pytest.approx(hits[0], abs=0.25) and two[0] == pytest.approx(hits[0], abs=0.25) and two[-1] == pytest.approx(hits[1] + 0.3, abs=0.25)
    assert all(left == pytest.approx(max(0.0, hits[1] - age), abs=0.25) for age, call, left in shown if call == second)


def test_a_title_over_two_lines_waits_for_its_line(book):
    """Heaven Cleaver has to be deflected, or led to the portal."""
    assert not book.explain("Heaven Cleaver", "", 0.0).sure
    assert book.explain("Heaven Cleaver", "Deflect to avoid the attack!", 0.95).call == "卸势"
    assert book.explain("Heaven Cleaver", "Guide the linear attack to the portal!", 0.95).call == "红条对准传送门"


def test_general_words_under_the_title_of_another_boss_say_no_more_than_they_do(book):
    meaning = book.explain("Some New Attack", "Heal when necessary!", 0.95)
    assert meaning.call == "抬血" and not meaning.key and "火焰" not in meaning.tip       # nothing about when, and nothing of the other boss


OTHERS = ["Divine Vengeance", "Raging Inferno", "Flying Kick", "Giant Strike", "Blade Master", "Spinning Cage", "Heaven Fall", "Dragon Claw", "Magnetic Storm", "Wolf Drum", "Fae Shimmer", "Thousand Cuts",
          "Blossom Rain", "Phantom Step", "Iron Tide", "Azure Flame", "Twin Blades", "Ground Slam", "Combo Breaker", "Storm Eye", "Skyfall", "Final Verdict", "Rainbow Piercing the Sun", "Crimson Moon"]


@pytest.mark.parametrize("line,kind", [
    ("Deflect to avoid the attack!", "parry"), ("Avoid the attack!", "dodge"), ("Watch out and dodge the attack!", "dodge"), ("Heal when necessary!", "heal"), ("Spread out!", "move"), ("Leave the cone area.", "dodge"),
    ("Jump to avoid the attack!", "jump"), ("Interrupt the boss to avoid the attack!", "attack"), ("Cannot avoid the attack! Deflect it!", "parry"), ("Unable to avoid the attack! Gather and share the damage!", "move"),
    ("Deflect! Heal when necessary!", "parry"), ("CannotDeflect! Roll away!", "dodge"), ("Cannot be dodged or deflected!", "dodge"), ("Deflect the incoming attacks!", "parry"), ("Deflect!", "parry"), ("Jump to dodge!", "jump")])
def test_the_line_decides_whatever_stands_over_it(book, line, kind):
    """Under the title of any boss, known or not. Words of a few letters are found in many others."""
    for title in [*OTHERS, *(t for t, _ in NEW), *(r[0] for r in SAME if r[1])]:
        meaning = book.explain(title, line, 0.95)
        assert meaning.kind == kind, (title, meaning.call)
        if title in OTHERS:                          # and nothing of when or how from a boss that is not there
            assert not meaning.key or not meaning.known, (title, meaning.key)
            assert meaning.early == 0.0 and not any(w in meaning.tip for w in ("条满", "秒", "她")), (title, meaning.tip)


@pytest.mark.parametrize("title", ["Blade Master", "Dragonspine Sunderer", "Cleave", "Sweep", "Dragon", "Magnetic", "Heaven Cleaver", "Combo"])
def test_a_title_that_may_be_part_of_another_says_nothing_alone(book, title):
    meaning = book.explain(title, "", 0.0)
    assert not meaning.known and not meaning.sure


def test_a_title_alone_is_only_believed_until_its_line_is_read(book):
    first = book.explain("Magnetic Pull", "", 0.0)
    assert first.known and not first.sure            # shown after a while, and still open to better knowledge
    assert book.explain("Magnetic Pull", "Use electrified links to stop Peng", 0.95).sure


@pytest.mark.parametrize("line", ["use special skill to block and counter the boss.", "Beware of knockback!", "The boss gathers power!", "Clear the bleed stacks.", "Health will be drained!", "Do not gather!", "Don't jump!",
                                  "Do not break the shield!", "All players are confused.", "The boss recovers."])
def test_words_inside_other_words_ask_for_nothing(book, line):
    assert book.explain("Some New Attack", line, 0.95).say == ""
