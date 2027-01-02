"""Timing rules on made-up readings, where the right answer is known exactly."""

import json
from pathlib import Path

import math

import numpy as np
import pytest

from wwmhud.timers import Banner, DiceTimer, SceneTimer, BannerTracker, BuffTimer, SkillTimer
from wwmhud.vision.buffs import BuffReading
from wwmhud.vision.digits import Number
from wwmhud.vision.prompt import PromptReading
from wwmhud.vision.field import Dice
from wwmhud.vision.slots import SlotReading

A, B = np.eye(400)[0], np.eye(400)[1]


def shown(end: float, t: float) -> SlotReading:
    left = end - t
    n = Number(float(int(left)), False) if left >= 1 else Number(int(left * 10) / 10, True)
    return SlotReading("cooldown", n)


def ready(drawing=A) -> SlotReading:
    return SlotReading("ready", None, drawing, np.zeros((120, 120, 3), np.uint8))


def test_cooldown_is_exact_after_the_number_changes_once():
    k, t = SkillTimer(), 100.0
    for i in range(30):
        k.update(shown(117.35, t + i * 0.05), t + i * 0.05)
    now = t + 29 * 0.05
    assert k.status(now) == ("cooldown", pytest.approx(117.35 - now, abs=0.12))


def test_cast_teaches_the_full_cooldown_and_it_runs_on_while_hidden():
    k = SkillTimer()
    k.update(ready(), 10.0)
    k.update(shown(30.05, 10.1), 10.1)
    assert k.total == 20
    assert k.status(25.0)[0] == "cooldown"          # other weapon in hand, nothing seen since
    assert k.status(25.0)[1] == pytest.approx(5.05, abs=0.15)
    assert k.status(30.5)[0] == "ready"


def test_second_stage_is_not_mistaken_for_ready():
    k = SkillTimer()
    for i in range(6):
        k.update(ready(A), 5.0 + i * 0.05)
    k.update(shown(25.4, 5.5), 5.5)
    k.update(ready(B), 6.0)                          # lit, drawn differently, 19 s still to go
    assert k.status(6.0)[0] == "again"
    k.update(shown(25.4, 7.0), 7.0)
    assert k.status(7.0) == ("cooldown", pytest.approx(18.4, abs=0.3))


def test_a_red_drawing_can_be_pressed_again_without_a_cooldown():
    k = SkillTimer()
    usual, red = np.full((120, 120, 3), 60, np.uint8), np.full((120, 120, 3), 90, np.uint8)
    for i in range(8):
        k.update(SlotReading("ready", None, A, usual), 5.0 + i * 0.05)
    for i in range(40):
        k.update(SlotReading("ready", None, B, red, True), 5.4 + i * 0.05)
        assert k.status(5.4 + i * 0.05)[0] == "again"
    assert k.second_picture is red and k.picture is usual
    for i in range(12):
        k.update(SlotReading("ready", None, A, usual), 7.4 + i * 0.05)
    assert k.status(7.95)[0] == "ready" and k.picture is usual


def test_a_dark_moment_is_not_out_of_resource():
    k = SkillTimer()
    k.update(ready(), 1.0)
    k.update(SlotReading("blocked"), 1.1)
    assert k.status(1.2)[0] == "ready"
    k.update(SlotReading("blocked"), 1.8)
    assert k.status(1.8)[0] == "blocked"


def buff(left: float) -> BuffReading:
    return BuffReading(A, left, 0.01, None, "blue", 0, np.zeros((74, 50, 3), np.uint8))


def test_unknown_buff_length_is_measured():
    k = BuffTimer("new1", None)
    for i in range(60):
        k.update(buff(1 - i * 0.1 / 15), i * 0.1)
    assert k.length == 15
    assert k.remaining(5.9) == pytest.approx(9.1, abs=0.2)


def test_refreshed_buff_starts_over():
    k = BuffTimer("x", 12)
    for i in range(50):
        k.update(buff(1 - i * 0.1 / 12), i * 0.1)
    k.update(buff(1.0), 5.0)
    assert k.remaining(5.0) == pytest.approx(12, abs=0.1)


def words(seed: int) -> np.ndarray:
    picture = np.zeros((70, 940, 3), np.uint8)
    picture[15:55][:, np.random.default_rng(seed).random(940) > 0.6] = 255
    return picture


def banner(reach: float, text: int, burning: bool = False) -> PromptReading:
    return PromptReading("red", reach, burning, words(text), words(text))


@pytest.mark.parametrize("length", [2.5, 5.0, 15.0])
def test_countdown_follows_the_line_whatever_its_speed(length):
    k = BannerTracker()
    for i in range(24):
        t = i * 0.05
        k.update(banner(0.02 + t / length, 1), t)
    phase, left = k.current.status(1.15)
    assert phase == "windup"
    assert left == pytest.approx(length * 0.98 - 1.15, abs=0.15 + length * 0.02)


@pytest.mark.parametrize("step", [0.05, 0.2])
@pytest.mark.parametrize("back", [0.0, 0.6])
@pytest.mark.parametrize("known", [True, False])
def test_fire_over_the_line_does_not_move_the_countdown(known, back, step):
    """As seen with Hheng Blade: the boss burns behind its own line, 0.22 is read for two seconds, then the whole line again, at
    once or bit by bit. It was taken for a line that suddenly hurries, and the next step was called 1.3 s too early."""
    k, whole, noise = BannerTracker(), 7.8, np.random.default_rng(2)
    for i in range(round(7.6 / step)):
        t = i * step
        reach = 0.02 + t / whole
        if 3.0 <= t < 5.0:
            reach = 0.22 + noise.uniform(-0.01, 0.02)
        elif 5.0 <= t < 5.0 + back:
            reach = 0.22 + (reach - 0.22) * (t - 5.0) / back
        k.update(banner(reach + noise.uniform(-0.004, 0.004), 1), t)
        if known and i == 0:
            k.current.remembered = whole
        if t > 1.5:
            assert k.current.hit_at == pytest.approx(0.98 * whole, abs=0.4), round(t, 2)


@pytest.mark.parametrize("step", [0.05, 0.2])
@pytest.mark.parametrize("known", [True, False])
def test_a_line_that_stands_still_and_then_jumps_is_not_in_a_hurry(known, step):
    """Something covers only what comes from now on. The time may slip then, but the attack is never called too early."""
    k, whole = BannerTracker(), 7.8
    for i in range(round(7.4 / step)):
        t = i * step
        reach = 0.02 + t / whole
        k.update(banner(0.02 + 3.0 / whole if 3.0 <= t < 4.6 else reach, 1), t)
        if known and i == 0:
            k.current.remembered = whole
        if t > 1.5:
            assert k.current.hit_at > 0.98 * whole - 0.4, round(t, 2)
    assert k.current.hit_at == pytest.approx(0.98 * whole, abs=0.3)


def test_one_short_reading_does_not_stop_the_measuring():
    """The line runs slower than last time, and a spark cuts it off for a moment."""
    k = BannerTracker()
    for i in range(70):
        t = i * 0.05
        k.update(banner(0.1 if i == 30 else 0.02 + t / 9.0, 1), t)
        if i == 0:
            k.current.remembered = 6.0
    assert k.current.hit_at == pytest.approx(0.98 * 9.0, abs=0.3)


def test_countdown_follows_a_line_that_slows_down():
    k, reach = BannerTracker(), 0.02
    for i in range(80):
        reach += 0.05 / (4 if i < 30 else 10)
        k.update(banner(reach, 1), i * 0.05)
    assert k.current.status(79 * 0.05)[1] == pytest.approx((1 - reach) * 10, abs=0.5)


def test_countdown_follows_a_change_of_speed():
    k, reach = BannerTracker(), 0.02
    for i in range(80):
        reach += 0.05 / (10 if i < 40 else 4)
        k.update(banner(reach, 1), i * 0.05)
    assert k.current.status(79 * 0.05)[1] == pytest.approx((1 - reach) * 4, abs=0.2)


def test_a_prompt_that_vanishes_takes_its_countdown_with_it():
    k = BannerTracker()
    for i in range(20):
        k.update(banner(0.1 + i * 0.01, 1), i * 0.05)
    for i in range(20, 32):
        k.update(None, i * 0.05)
    assert k.current is None


def test_a_prompt_pushed_away_keeps_counting_small():
    k = BannerTracker()
    for i in range(60):
        k.update(banner(0.02 + i * 0.05 / 10, 1), i * 0.05)
    for i in range(60, 70):
        k.update(banner(0.02 + (i - 60) * 0.05 / 4, 2), i * 0.05)
    rest = k.leftover(3.5)
    assert rest is not None and rest.full_at == pytest.approx(9.8, abs=0.3)
    assert k.current is not rest


def test_line_that_burns_and_shrinks_is_the_attack_itself():
    k = BannerTracker()
    for i in range(40):
        k.update(banner(min(1, 0.02 + i * 0.05 / 2), 1), i * 0.05)
    for i in range(20):
        k.update(banner(1 - i * 0.05 / 2, 1, True), 2.0 + i * 0.05)
    phase, left = k.current.status(2.95)
    assert phase == "strike" and left == pytest.approx(1.05, abs=0.2)


# how the lines of six real attacks were read while they ran back, two of them in 1080p pictures
LINES = json.loads((Path(__file__).parent / "fixtures" / "running_lines.json").read_text(encoding="utf-8"))


def run_back(name: str) -> tuple[float, list[tuple[float, float | None]]]:
    """When the attack was over, and the number shown until then."""
    line = LINES[name]
    k, shown = BannerTracker(), []
    for i in range(20):
        k.update(banner(0.58 + i * 0.02, 1), i * 0.05 - 1)
    for t, reach in line["readings"]:
        k.update(banner(reach, 1, True), t)
        shown.append((t, k.current.status(t)[1]))
    while t < line["leaves"]:                        # the last fifth of the line is hidden, the banner is still there
        t += 0.05
        k.update(banner(0.0, 1), t)
        shown.append((t, k.current.status(t)[1]))
    return line["leaves"] - 0.42, shown


@pytest.mark.parametrize("name", LINES)
def test_a_running_attack_is_counted_to_its_end(name):
    end, shown = run_back(name)
    first = next(t for t, left in shown if left is not None)
    assert first < 0.3 + 0.08 * end
    assert all(left is not None for t, left in shown if t > first)
    assert all(left == pytest.approx(max(0.0, end - t), abs=0.3 + 0.04 * end) for t, left in shown if t > end / 2)


def test_an_attack_that_speeds_up_is_followed():
    k = BannerTracker()
    for i in range(20):
        k.update(banner(0.58 + i * 0.02, 1), i * 0.05 - 1)
    for i in range(100):                             # 20 s at first, twice as fast from the third second on
        t = i * 0.05
        k.update(banner(0.99 - t / 20 - max(0.0, t - 3) / 20, 1, True), t)
    assert k.current.status(4.95)[1] == pytest.approx((0.99 - 4.95 / 20 - 1.95 / 20 + 0.024) * 10, abs=0.6)


def test_the_next_prompt_may_have_almost_the_same_words():
    k = BannerTracker()
    first, second = words(1), words(1)
    second[15:55, 300:360] = 0                       # one word differs
    for i in range(60):
        k.update(PromptReading("red", 0.02 + i * 0.05 / 5, False, first, first), i * 0.05)
    for i in range(60, 90):
        k.update(PromptReading("red", 0.02 + (i - 60) * 0.05 / 4, False, second, second), i * 0.05)
    assert k.current.id == 2
    assert k.current.status(89 * 0.05)[1] == pytest.approx(4 * 0.98 - 29 * 0.05, abs=0.2)


def test_second_press_counts_down_from_the_cast_not_from_when_it_lights_up():
    k = SkillTimer()
    k.second_for = 3.1
    for i in range(6):
        k.update(ready(A), 9.7 + i * 0.05)
    for i in range(1, 22):                          # not enough dew for two seconds: only the number shows
        k.update(shown(30.0, 10 + i * 0.1), 10 + i * 0.1)
    assert k.status(12.1)[0] == "cooldown"
    k.update(ready(B), 12.2)
    assert k.status(12.2)[0] == "again"
    assert k.second_left(12.2) == pytest.approx(0.9, abs=0.12)
    for i in range(1, 12):
        k.update(ready(B), 12.2 + i * 0.1)
    assert k.status(13.25)[0] == "cooldown"         # over, although the icon is still lit for a moment


def test_second_press_ends_the_moment_it_is_used():
    k = SkillTimer()
    k.second_for = 3.1
    for i in range(6):
        k.update(ready(A), 9.7 + i * 0.05)
    k.update(shown(30.0, 10.1), 10.1)
    k.update(ready(B), 10.5)
    assert k.status(10.5)[0] == "again"
    k.update(shown(30.0, 11.0), 11.0)
    assert k.status(11.0)[0] == "cooldown"


def test_an_odd_look_long_after_the_cast_is_no_second_press():
    k = SkillTimer()
    k.second_for = 3.1
    for i in range(6):
        k.update(ready(A), 9.7 + i * 0.05)
    k.update(shown(30.0, 10.1), 10.1)
    k.update(ready(B), 18.0)                        # the HUD fading back in
    assert k.status(18.0) == ("cooldown", pytest.approx(12.0, abs=0.15))


def test_the_icon_goes_back_to_normal_after_the_second_press():
    k = SkillTimer()
    normal, second = np.full((120, 120, 3), 60, np.uint8), np.full((120, 120, 3), 200, np.uint8)
    for i in range(8):
        k.update(SlotReading("ready", None, A, normal), 9.6 + i * 0.05)
    k.update(shown(30.0, 10.05), 10.05)
    for i in range(5):
        k.update(SlotReading("ready", None, B, second), 10.4 + i * 0.05)
    assert k.second_picture is second and k.picture is normal
    k.update(shown(30.0, 11.0), 11.0)
    assert k.picture is normal


def test_a_blur_during_a_weapon_swap_is_not_kept_as_the_icon():
    k = SkillTimer()
    sharp = np.full((120, 120, 3), 60, np.uint8)
    for i in range(8):
        k.update(SlotReading("ready", None, A, sharp), 1 + i * 0.05)
    for i, d in enumerate((B, np.eye(400)[2], np.eye(400)[3])):
        k.update(SlotReading("ready", None, d, np.full((120, 120, 3), 230, np.uint8)), 1.5 + i * 0.05)
    assert k.picture is sharp


def test_a_flash_at_the_full_line_resumes_the_same_banner():
    text = np.zeros((70, 940, 3), np.uint8)
    text[20:50, 200:700:7] = 255
    blank = np.full((70, 940, 3), 90, np.uint8)
    b = BannerTracker()
    first = None
    for i in range(int(4.8 * 15)):
        first = b.update(PromptReading("gold", i / 72, False, text, text), 100 + i / 15) or first
    assert b.update(None, 105.4) is None and b.update(None, 105.5) is None
    assert b.update(PromptReading("gold", 0.8, True, blank, blank), 105.7) is None and b.current is first


# ---- numbers in the scene ------------------------------------------------------------------------

def roll(*pips, owner="me", size=40):
    return Dice(tuple(pips), owner, size)


def test_dice_count_once_they_were_read_several_times():
    d = DiceTimer(3, own=False)
    for i in range(3):
        d.update([roll(5, 2, 2)], i / 15)
    assert not any(d.numbers(0.2))
    d.update([roll(5, 2, 2)], 0.2)
    assert d.numbers(0.2) == (5, 2, 2)
    for i in range(30):                              # every third picture shows something wrong
        d.update([roll(6, 2, 3) if i % 3 == 0 else roll(5, 2, 2)], 0.3 + i / 15)
        assert d.numbers(0.3 + i / 15) == (5, 2, 2)


def test_each_die_is_followed_by_itself():
    d = DiceTimer(3, own=False)
    for i in range(8):
        d.update([roll(0, 2, 1)], i / 15)            # a letter covers the first one
    assert d.numbers(0.5) == (0, 2, 1)
    for i in range(6):
        d.update([roll(4, 0, 1)], 0.6 + i / 15)
    assert d.numbers(1.0) == (4, 2, 1)


def test_dice_thrown_again_replace_the_old_ones_and_old_ones_are_forgotten():
    d = DiceTimer(1, own=False)
    for i in range(10):
        d.update([roll(1)], i / 15)
    assert d.numbers(0.7) == (1,)
    for i in range(5):
        d.update([roll(2)], 1 + i / 15)
    assert d.numbers(1.4) == (2,) and d.numbers(3.0) == (2,)
    assert d.numbers(5.0) == (0,)                    # not seen for more than three seconds


def test_dice_that_are_always_thrown_again_do_not_count_before_that():
    d = DiceTimer(3, own=False, settled=3.0)
    for i in range(40):
        d.update([roll(4, 2, 1)], i / 15)
        assert not any(d.numbers(i / 15))
    for i in range(5):
        d.update([roll(1, 2, 1)], 3.0 + i / 15)
    assert d.numbers(3.4) == (1, 2, 1)
    d.land(9.0)                                      # the first hit: whatever flies past now changes nothing
    d.update([roll(1, 2, 1)], 8.9)
    for i in range(9):
        d.update([roll(6, 6, 6)], 9.1 + i / 15)
    assert d.numbers(3.4) == d._final


def test_the_dice_of_others_are_not_the_players():
    d = DiceTimer(3, own=True)
    for i in range(6):
        d.update([roll(6, 2, 5, owner="other", size=52), roll(3, 3, 3, owner="", size=50)], i / 15)
    assert not any(d.numbers(0.4))
    for i in range(6):
        d.update([roll(6, 2, 5, owner="other", size=52), roll(2, 4, 5, size=44)], 0.5 + i / 15)
    assert d.numbers(0.9) == (2, 4, 5)


def falling(timer, end, start, until, seen=lambda t: True, more=lambda t: [], rate=5):
    for i in range(int((until - start) * rate)):
        t = start + i / rate
        timer.update(([math.ceil(end - t)] if seen(t) and t < end else []) + more(t), t)


@pytest.mark.parametrize("offset", [0.05, 0.3, 0.6, 0.95])
def test_a_countdown_in_the_scene_is_known_to_half_a_second(offset):
    s, end = SceneTimer(), 112 + offset
    falling(s, end, 100.0, 103.0)
    assert s.end == pytest.approx(end, abs=0.5)
    falling(s, end, 103.0, 112.0, seen=lambda t: False)      # the player looks elsewhere: it runs on
    assert s.end == pytest.approx(end, abs=0.5)


def test_a_number_that_stays_is_no_countdown():
    s = SceneTimer()
    for i in range(200):
        s.update([5], i / 5)
        assert s.end is None


def test_numbers_that_flash_up_are_no_countdown():
    for seed in range(40):
        g, s = np.random.default_rng(seed), SceneTimer()
        for i in range(300):
            s.update([int(g.integers(1, 14))] if g.random() < 0.05 else [], i / 5)
        assert s.end is None, seed


def test_a_wrong_reading_now_and_then_does_not_move_a_countdown():
    s = SceneTimer()
    falling(s, 112.3, 100.0, 111.0, more=lambda t: [13] if round(t * 5) % 7 == 0 else [])
    assert s.end == pytest.approx(112.3, abs=0.5)


def line_of(age: float, whole: float) -> float:
    """What is read of the line of a prompt of a minute or more, as measured: nothing at first, then steps of one part in
    a hundred."""
    return round(100 * min(1.0, max(0.0, (age / whole - 0.034) / 0.95))) / 100


def long_prompt(first: float, until: float, real: float = 65.0, known: float = 65.0, rate: int = 30, blank: int = -1) -> list[tuple[float, float, float]]:
    """A prompt that appeared at 100 s and was first seen `first` seconds later: the time, what is shown, and what is right.
    When it is seen appearing, its first two pictures are a flash. In picture `blank` nothing of its line is read."""
    b = Banner(1, "gold", 100.0 + first, A, np.zeros((1, 1)), np.zeros((1, 1)), remembered=known)
    out = []
    for i in range(round(first * rate), int(until * rate)):
        t = 100.0 + i / rate
        b.add(PromptReading("gold", 0.0 if i - round(first * rate) == blank else 0.97 if i < 2 else line_of(i / rate, real), False, A, A), t)
        out += [(u, b.status(u)[1], 100 + real - u) for u in (t, t + 0.5 / rate)]
    return out


@pytest.mark.parametrize("rate", [10, 30, 60])
@pytest.mark.parametrize("first", [0.0, 1.0, 2.0, 3.0, 5.0, 8.0, 20.0])
def test_the_number_of_a_long_prompt_is_right_and_only_ever_goes_down(first, rate):
    shown_ = [(int(left), left - right) for t, left, right in long_prompt(first, 60.0, rate=rate) if t > 100 + first + (0 if first == 0 else 2)]
    assert all(b <= a for (a, _), (b, _) in zip(shown_, shown_[1:]))
    late = [wrong for _, wrong in shown_[8 * rate:]]                     # by then its line has come out
    assert max(map(abs, late)) < (0.05 if first == 0 else 1.1)


@pytest.mark.parametrize("blank", [0, 1, 7, 14, 40])
@pytest.mark.parametrize("first", [4.0, 7.0, 12.0, 20.0])
def test_a_single_picture_without_a_line_is_no_beginning(first, blank):
    """It happens once in some thousand pictures, or while the prompt fades in again."""
    assert max(abs(left - right) for t, left, right in long_prompt(first, 50.0, blank=blank) if t > 100 + first + 2) < 1.1


@pytest.mark.parametrize("real,known", [(58.0, 65.0), (61.0, 48.0), (75.0, 65.0)])
def test_a_long_prompt_that_takes_another_time_than_known_follows_its_line(real, known):
    shown_ = long_prompt(0.0, 50.0, real, known)
    assert max(abs(left - right) for t, left, right in shown_ if t > 120) < 1.5
    numbers = [int(left) for t, left, _ in shown_ if t > 120]
    assert sum(b > a for a, b in zip(numbers, numbers[1:])) <= 2
