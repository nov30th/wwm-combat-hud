"""What the prompts mean, for known and unknown bosses."""

from pathlib import Path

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
