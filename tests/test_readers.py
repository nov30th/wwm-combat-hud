"""The readers on real frames of a fight. Expected values were read off the frames by eye."""

from pathlib import Path

import cv2
import numpy as np
import pytest

from wwmhud.reader import HudReader
from wwmhud.vision.buffs import shape_of
from wwmhud.vision.slots import drawing_of

ROOT = Path(__file__).resolve().parent.parent
FIXTURES = ROOT / "tests" / "fixtures"


@pytest.fixture(scope="module")
def reader() -> HudReader:
    return HudReader(ROOT / "assets")


def frame(name: str) -> np.ndarray:
    return cv2.imread(str(FIXTURES / f"{name}.png"))


def test_cooldown_numbers(reader):
    s = reader.slots.read(frame("skills_fan_q7_flute24"))
    assert s.visible
    assert (s.slots["Q"].state, s.slots["Q"].number.value) == ("cooldown", 7)
    assert (s.slots["4"].state, s.slots["4"].number.value) == ("cooldown", 24)
    assert s.slots["E"].state == s.slots["1"].state == s.slots["3"].state == "ready"
    assert s.page == 0
    assert s.dew == pytest.approx(5, abs=0.1)


def test_the_two_weapons_are_told_apart(reader):
    fan, umbrella = (reader.slots.read(frame(n)) for n in ("skills_fan_q7_flute24", "skills_umbrella_q28"))
    assert umbrella.slots["Q"].number.value == 28
    assert float(fan.hand @ umbrella.hand) < 0.8
    assert float(fan.hand @ reader.slots.read(frame("skills_fan_ready")).hand) > 0.95
    icon = cv2.imread(str(ROOT / "assets/skills/tab_to_umbrella.png"))
    assert float(drawing_of(icon) @ fan.hand) > 0.9


def test_hidden_hud_reads_as_hidden(reader):
    assert not reader.slots.read(frame("skills_hidden")).visible


def test_a_loading_screen_is_no_skill_bar(reader):
    """Its light band covers all the places where a tile would be bright."""
    assert not reader.slots.read(frame("skills_loading_screen")).sure
    for real in ("skills_fan_ready", "skills_fan_q7_flute24", "skills_umbrella_q28"):
        assert reader.slots.read(frame(real)).sure


def named(reader, name):
    icons = {p.stem: shape_of(cv2.imread(str(p))) for p in (ROOT / "assets/buffs").glob("*.png")}
    out = {}
    for b in reader.buffs.read(frame(name)):
        best = max(icons, key=lambda k: float(icons[k] @ b.shape))
        assert float(icons[best] @ b.shape) > 0.85
        out[best] = b
    return out


def test_buff_row(reader):
    b = named(reader, "buffs_eight")
    assert list(b) == ["yishui", "hua", "zengshang", "qianshi", "drop", "flower", "mianxu", "clock"]
    assert (b["yishui"].stacks, b["drop"].stacks, b["flower"].stacks) == (5, 6, 6)
    # 增伤·霖 started at 209.3 s and lasts 12 s; this frame is from 216.0 s
    assert b["zengshang"].left * 12 == pytest.approx(5.3, abs=0.3)
    assert b["clock"].left * 20 == pytest.approx(19.2, abs=0.4)
    assert b["clock"].plate == "red"


def test_long_buff(reader):
    b = named(reader, "buffs_long")
    assert b["qianshi"].left * 60 == pytest.approx(24, abs=1.5)      # started at 260.0 s, frame from 296.0 s
    assert "dice" in b


def test_boss_prompt(reader):
    red, gold, burning = (reader.prompt.read(frame(n)) for n in ("prompt_red", "prompt_gold", "prompt_burning"))
    assert (red.colour, gold.colour, burning.colour) == ("red", "gold", "red")
    assert red.reach == pytest.approx(0.56, abs=0.03)
    assert gold.reach == pytest.approx(0.38, abs=0.03)
    assert burning.burning and not red.burning and not gold.burning
    assert reader.prompt.read(frame("prompt_none")) is None


@pytest.mark.parametrize("name", ["prompt_gold", "prompt_red", "prompt_burning"])
def test_prompts_also_stand_lower_where_the_boss_has_a_second_bar(name):
    usual = frame(name)
    lower = np.zeros((520, *usual.shape[1:]), np.uint8)
    lower[200:] = usual
    assets = Path(__file__).resolve().parent.parent / "assets"
    a, b = (HudReader(assets).prompt.read(f) for f in (usual, lower))
    assert (a.colour, a.burning) == (b.colour, b.burning) and a.reach == pytest.approx(b.reach, abs=0.01)
    assert np.array_equal(a.line_image, b.line_image) and np.array_equal(a.title_image[-60:], b.title_image[-60:])


def test_the_hud_follows_the_width_on_taller_screens():
    from wwmhud.layout import PROMPT

    assert PROMPT.on(3840, 2160) == (1400, 280, 1040, 520)
    assert PROMPT.on(1920, 1200) == PROMPT.on(1920, 1080) == (700, 140, 520, 260)
    assert PROMPT.on(5120, 2160)[1:] == (280, 1040, 520)       # an ultrawide only gets longer


def test_boss_bars(reader):
    full, empty, roped = (reader.boss.read(frame(n)) for n in ("boss_full", "boss_exhausted", "boss_roped"))
    assert full.stamina > 0.85 and not full.exhausted
    assert empty.exhausted and empty.stamina == 0
    assert roped is None or not roped.exhausted


def test_party(reader):
    marked = reader.party.read(frame("party_marked5"))
    assert [m.marked for m in marked] == [False, False, False, False, True]
    assert [round(m.health, 1) for m in marked] == [1.0, 0.7, 0.9, 0.7, 0.7]
    # a red floor behind the list is not a mark
    assert not any(m.marked for m in reader.party.read(frame("party_red_floor")))
    assert sum(m.health < 0.3 for m in reader.party.read(frame("party_low"))) == 4


def test_a_golden_frame_is_only_the_selected_team_mate(reader):
    marked = frame("party_marked5")
    assert [m.marked for m in reader.party.read(marked)] == [False] * 4 + [True]
    f = marked.astype(np.int16)
    selected = marked.copy()
    selected[f[..., 2] - (f[..., 0] + f[..., 1]) // 2 > 40] = (110, 187, 238)       # as measured on a golden one
    assert not any(m.marked for m in reader.party.read(selected))


def test_no_picture_can_break_the_readers(reader):
    """Spells, flashes, menus, loading screens: a reader may find nothing, but it must never fail."""
    names = {"skills": "skills_fan_q7_flute24", "buffs": "buffs_eight", "prompt": "prompt_red", "boss": "boss_exhausted", "party": "party_marked5"}
    rng = np.random.default_rng(5)
    for round_ in range(60):
        regions = {}
        for region, name in names.items():
            f = frame(name)
            h, w = f.shape[:2]
            kind = round_ % 6
            if kind == 0:
                f = rng.integers(0, 256, f.shape, np.uint8)
            elif kind == 1:
                f = np.full_like(f, rng.integers(0, 256, 3, np.uint8))
            else:                                    # real frame with coloured blobs thrown over it
                for _ in range(rng.integers(1, 14)):
                    centre = int(rng.integers(0, w)), int(rng.integers(0, h))
                    colour = tuple(int(c) for c in rng.integers(0, 256, 3))
                    cv2.circle(f, centre, int(rng.integers(5, 160)), colour, -1)
                if kind == 5:
                    f = cv2.convertScaleAbs(f, alpha=float(rng.uniform(0.2, 3)), beta=float(rng.uniform(-60, 90)))
            regions[region] = f
        reader.read(regions, float(round_))


def raid(name: str) -> list:
    from wwmhud.vision.party import RaidReader

    r = RaidReader()
    for _ in range(9):
        members = r.read(frame(name))
    return members


def test_ten_players_health_roles_and_the_fallen():
    m = raid("party_raid_hurt")
    assert [round(x.health, 1) for x in m] == [0.3, 0.7, 0.4, 0.2, 0.6, 0.4, 0.5, 0.4, 0.6, 0.0]
    assert [i + 1 for i, x in enumerate(m) if x.down] == [10]
    assert [x.role for x in m[:9]] == ["damage"] * 4 + ["healer"] + ["damage"] * 3 + ["tank"]


def test_ten_players_marks_and_the_flash_that_covers_health():
    m = raid("party_raid_marked")
    assert [i + 1 for i, x in enumerate(m) if x.marked] == [1, 10]
    assert [i + 1 for i, x in enumerate(m) if not x.sure] == [1, 10] and not any(x.down for x in m)


def test_ten_players_own_name():
    assert [i + 1 for i, x in enumerate(raid("party_raid_calm")) if x.me] == [1]


def test_five_and_ten_player_lists_are_told_apart(reader):
    from wwmhud.vision.party import RaidReader

    for name in ("party_marked5", "party_low", "party_red_floor"):
        r = RaidReader()
        assert not any(r.read(np.pad(frame(name), ((0, max(0, 760 - frame(name).shape[0])), (0, 0), (0, 0)))) for _ in range(5))
    fresh = HudReader(ROOT / "assets")
    assert len(fresh.read({"party": frame("party_raid_calm")}, 1.0).party) == 10
    assert len(fresh.read({"party": frame("party_raid_hurt")}, 1.1).party) == 10


def test_a_hit_that_leaves_everybody_nearly_dead_is_seen_at_once():
    """The coloured fill is gone from almost every tile and only the watermark is left: the moment a healer needs most."""
    from wwmhud.vision.party import RaidReader

    r = RaidReader()
    for _ in range(9):
        before = r.read(frame("party_raid_full"))
    after = r.read(frame("party_raid_empty"))
    assert all(x.health > 0.85 for x in before) and before[0].me
    assert [round(x.health, 2) for x in after] == [1.0, 0.01, 0.25] + [0.01] * 7
    assert all(x.sure and not x.down for x in after) and after[0].me
    assert [x.role for x in after] == ["healer", "healer", "tank"] + ["damage"] * 7


def test_a_hidden_list_is_not_read_as_ten_dying_players():
    from wwmhud.vision.party import RaidReader

    r = RaidReader()
    for _ in range(9):
        r.read(frame("party_raid_full"))
    rng = np.random.default_rng(1)
    scenery = np.clip(rng.normal(45, 18, (190, 190, 3)), 0, 255).astype(np.uint8).repeat(4, axis=0).repeat(4, axis=1)
    assert r.read(scenery) == []
