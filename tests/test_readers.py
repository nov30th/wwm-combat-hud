"""The readers on real frames of a fight. Expected values were read off the frames by eye."""

from pathlib import Path

import cv2
import numpy as np
import pytest

from wwmhud.reader import HudReader
from wwmhud.vision.buffs import shape_of
from wwmhud.tracker import SAME_WEAPON
from wwmhud.vision.slots import emblem_of, emblems_near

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
    assert float(emblem_of(icon) @ fan.hand) > 0.95


@pytest.mark.parametrize("height", [2160, 1440, 1080])
def test_sword_and_spear_are_not_taken_for_each_other_or_for_the_healers(reader, height):
    """On the swap tile a sword, a spear and a closed umbrella are all something thin between two arrows."""

    def hand(name):
        f = frame(name)
        if height < 2160:
            small = cv2.resize(f, None, fx=height / 2160, fy=height / 2160, interpolation=cv2.INTER_AREA)
            f = cv2.resize(small, f.shape[1::-1], interpolation=cv2.INTER_CUBIC)
        return reader.slots.read(f).hand

    hands = [hand(n) for n in ("skills_sword_again", "skills_spear", "skills_fan_ready", "skills_umbrella_q28")]
    assert max(float(a @ b) for i, a in enumerate(hands) for b in hands[i + 1 :]) < SAME_WEAPON - 0.03
    assert float(hands[0] @ hand("skills_swapping")) < SAME_WEAPON < float(hands[1] @ hand("skills_swapping"))
    for own, icon in ((hands[2], "tab_to_umbrella"), (hands[3], "tab_to_fan")):
        assert float(own @ emblem_of(cv2.imread(str(ROOT / f"assets/skills/{icon}.png")))) > SAME_WEAPON


def test_both_pages_of_mystic_arts_at_once():
    slots, sword = HudReader(ROOT / "assets").slots, frame("skills_sword_again")
    seen = [slots.read(sword) for _ in range(20)]
    assert not seen[0].first_page                    # a single picture proves nothing
    assert (seen[-1].first_page["4"].state, seen[-1].first_page["4"].number.value) == ("cooldown", 8)
    assert [seen[-1].first_page[n].state for n in "123"] == ["ready"] * 3
    covered = sword.copy()
    covered[40:400, :380] = 235                      # a spell over the whole wheel
    for _ in range(80):
        slots.read(sword)
    assert all(slots.read(covered).first_page for _ in range(60))
    for _ in range(150):
        slots.read(frame("skills_loading_screen"))
    assert slots.read(sword).first_page              # nor does a loading screen say that they are gone
    for _ in range(100):
        other = slots.read(frame("skills_fan_ready"))
    assert not other.first_page and not any(k.startswith("<") for k in other.labels)      # another character


@pytest.mark.parametrize("name", ["skills_fan_ready", "skills_fan_q7_flute24", "skills_umbrella_q28"])
def test_a_single_wheel_stays_single(name):
    slots = HudReader(ROOT / "assets").slots
    assert not any(slots.read(frame(name)).first_page for _ in range(20))


def test_the_keys_are_read_from_the_screen():
    from wwmhud.keys import read_key
    from wwmhud.vision.text import TextReader

    words = TextReader().read
    for name, keys in (
        ("skills_sword_again", {"Q": "1", "E": "2", "1": "F1", "2": "F2", "3": "F3", "4": "F4", "<1": "3", "<2": "4", "<3": "5", "<4": "R"}),
        ("skills_fan_ready", {k: k for k in "QE1234"}),
        ("skills_fan_q7_flute24", {k: k for k in "QE1234"}),
    ):
        slots = HudReader(ROOT / "assets").slots
        for _ in range(14):
            s = slots.read(frame(name))
        assert {slot: read_key(words, plate) for slot, plate in s.labels.items()} == keys
    assert read_key(words, np.full((48, 72, 3), 90, np.uint8)) == ""


def test_a_red_drawing_says_press_again(reader):
    s = reader.slots.read(frame("skills_sword_again")).slots
    assert s["E"].state == "ready" and s["E"].again
    assert (s["Q"].state, s["Q"].number.value) == ("cooldown", 1)
    for name in ("skills_spear", "skills_fan_ready", "skills_umbrella_q28"):
        assert not any(q.again for q in reader.slots.read(frame(name)).slots.values())


def test_tiles_that_dissolve_during_a_swap_say_nothing():
    """Without a look at the grain both would be ready in this picture, and the cooldown behind them forgotten."""
    slots = HudReader(ROOT / "assets").slots
    seen = [slots.read(frame("skills_swapping")).slots for _ in range(20)]
    assert seen[0]["Q"].state == seen[0]["E"].state == "unknown" and seen[0]["Z"].state == "ready"
    # no swap takes that long: a graphics card that sharpens the whole picture makes every tile coarse
    assert seen[-1]["Q"].state == seen[-1]["E"].state == "ready"


@pytest.mark.parametrize("size", [(1440, 900), (1360, 768), (1920, 1080), (2560, 1600)])
def test_fan_and_umbrella_are_known_on_screens_where_the_hud_starts_between_two_pixels(reader, size):
    from wwmhud.capture import cut_regions
    from wwmhud.layout import SKILLS
    from wwmhud.tracker import SAME_WEAPON

    width, height = size
    s, fine = min(width / 3840, height / 2160), 4
    left, top = width - (3840 - SKILLS.x) * s, height - (2160 - SKILLS.y) * s           # where it really starts
    own = {role: emblem_of(cv2.imread(str(ROOT / f"assets/skills/{icon}.png"))) for role, icon in (("fan", "tab_to_umbrella"), ("umbrella", "tab_to_fan"))}
    for name, weapon in (("skills_fan_ready", "fan"), ("skills_umbrella_q28", "umbrella"), ("skills_sword_again", ""), ("skills_spear", "")):
        k = fine * s
        place = np.float32([[k, 0, left * fine + (k - 1) / 2], [0, k, top * fine + (k - 1) / 2]])
        soft = cv2.GaussianBlur(frame(name), (0, 0), 0.35 / k) if k < 1 else frame(name)
        screen = cv2.resize(cv2.warpAffine(soft, place, (width * fine, height * fine)), size, interpolation=cv2.INTER_AREA)
        near = emblems_near(reader.slots.read(cut_regions(screen, (0, 0, *size), {"skills"})["skills"]).tab)
        alike = {role: max(float(look @ e) for e in near) for role, look in own.items()}
        assert [role for role in alike if alike[role] >= SAME_WEAPON] == ([weapon] if weapon else []), (name, alike)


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


def test_buff_row_of_the_sword(reader):
    b = named(reader, "buffs_sword")                 # from 146.0 s
    assert list(b) == ["qiyong", "qiyongcd", "jianqi", "hudun", "yudou", "yueyin"]
    assert b["qiyong"].left * 5 == pytest.approx(4.1, abs=0.3)            # started at 145.1 s
    assert b["yudou"].left * 12 == pytest.approx(6.8, abs=0.3)            # at 140.8 s
    b = named(reader, "buffs_sword_wind")            # from 152.0 s
    assert list(b) == ["dice", "qiyongcd", "changfeng", "yudou", "yueyin"]
    assert b["changfeng"].left * 12 == pytest.approx(8.8, abs=0.3)        # started at 148.8 s


def test_boss_prompt(reader):
    red, gold, burning = (reader.prompt.read(frame(n)) for n in ("prompt_red", "prompt_gold", "prompt_burning"))
    assert (red.colour, gold.colour, burning.colour) == ("red", "gold", "red")
    assert red.reach == pytest.approx(0.56, abs=0.03)
    assert gold.reach == pytest.approx(0.38, abs=0.03)
    assert burning.burning and not red.burning and not gold.burning
    assert reader.prompt.read(frame("prompt_none")) is None


@pytest.mark.parametrize("name", ["prompt_gold", "prompt_red", "prompt_burning"])
@pytest.mark.parametrize("drop", [160, 200])
def test_prompts_also_stand_lower_where_the_boss_has_more_to_show(name, drop):
    """200 under a second bar of the boss, 160 under the number of barrels in the fight with 容鸢."""
    usual = frame(name)
    lower = np.zeros((520, *usual.shape[1:]), np.uint8)
    lower[drop : drop + len(usual)] = usual
    assets = Path(__file__).resolve().parent.parent / "assets"
    a, b = (HudReader(assets).prompt.read(f) for f in (usual, lower))
    assert (a.colour, a.burning) == (b.colour, b.burning) and a.reach == pytest.approx(b.reach, abs=0.01)
    assert (a.low, b.low) == (0, drop)
    whole = HudReader(assets).read({"prompt": lower}, 0.0)           # all that is looked for around it follows it down
    assert whole.prompt is not None and whole.prompt.low == drop and not whole.marked
    assert np.array_equal(a.line_image, b.line_image) and np.array_equal(a.title_image[-60:], b.title_image[-60:])


def test_a_prompt_that_sways_with_the_camera_keeps_its_height():
    """Two of the three places are so near to each other that it may be seen from both."""
    reader, usual = HudReader(Path(__file__).resolve().parent.parent / "assets").prompt, frame("prompt_gold")
    seen = []
    for drop in (160, 166, 174, 182, 185, 178, 168, 158, 150):
        lower = np.zeros((520, *usual.shape[1:]), np.uint8)
        lower[drop : drop + len(usual)] = usual
        seen.append(reader.read(lower).low)
    assert set(seen) == {160}


def test_the_hud_follows_the_width_on_taller_screens():
    from wwmhud.layout import PROMPT

    assert PROMPT.on(3840, 2160) == (1400, 280, 1040, 520)
    assert PROMPT.on(1920, 1200) == PROMPT.on(1920, 1080) == (700, 140, 520, 260)
    assert PROMPT.on(5120, 2160)[1:] == (280, 1040, 520)       # an ultrawide only gets longer


def test_boss_bars(reader):
    full, empty = (reader.boss.read(frame(n)) for n in ("boss_full", "boss_exhausted"))
    assert full.stamina > 0.85 and not full.exhausted
    assert empty.exhausted and empty.stamina == 0


@pytest.mark.parametrize("name", ["boss_flowers", "boss_kite"])
def test_red_things_in_the_scenery_are_no_boss(reader, name):
    """A vase with red blossoms in the player's house and the kite of the result screen: both gave false warnings."""
    assert reader.boss.read(frame(name)) is None


def test_a_red_curtain_behind_the_bar_does_not_empty_it(reader):
    b = reader.boss.read(frame("boss_red_curtain"))
    assert b.health == pytest.approx(0.24, abs=0.01) and b.stamina == pytest.approx(0.47, abs=0.01)


@pytest.mark.parametrize("name", ["boss_ropes_coming", "boss_ropes", "boss_roped"])
def test_a_bar_wrapped_in_ropes_says_nothing_about_the_stamina(reader, name):
    b = reader.boss.read(frame(name))
    assert b.locked and b.stamina is None and not b.exhausted


def test_the_badge_in_the_middle_does_not_end_the_bars(reader):
    """天禄 wears one until half of his health is gone; it was read as 48 percent all the time."""
    b = reader.boss.read(frame("boss_badge"))
    assert b.health == pytest.approx(0.57, abs=0.02) and b.stamina == pytest.approx(0.88, abs=0.02) and not b.exhausted


@pytest.mark.parametrize("percent", [54, 83])
def test_the_light_left_in_the_lamp(percent):
    from wwmhud.vision import lamp

    assert lamp.read(frame(f"lamp_{percent}")) == pytest.approx(percent / 100, abs=0.03)


def test_scenery_and_other_rows_are_no_lamp():
    from wwmhud.vision import lamp

    for name in ("boss_flowers", "boss_kite", "boss_red_curtain", "skills_fan_ready", "party_marked5"):
        picture = frame(name)
        for x in range(0, max(1, picture.shape[1] - 700), 90):
            for y in range(0, max(1, picture.shape[0] - 140), 50):
                assert lamp.read(picture[y : y + 140, x : x + 700]) is None or picture[y : y + 140, x : x + 700].shape[:2] != (140, 700)


def test_a_golden_shield_over_the_health_bar_is_still_a_boss(reader):
    b = reader.boss.read(frame("boss_shield"))
    assert b is not None and b.health is None and not b.locked and not b.exhausted


def test_one_percent_of_stamina_is_not_yet_a_break(reader):
    """The empty part glows already; it took the group another eight seconds."""
    b = reader.boss.read(frame("boss_one_percent"))
    assert not b.exhausted and 0.005 < b.stamina < 0.02


def test_party(reader):
    marked = reader.party.read(frame("party_marked5"))
    assert [m.marked for m in marked] == [False, False, False, False, True]
    assert [round(m.health, 1) for m in marked] == [1.0, 0.7, 0.9, 0.7, 0.7]
    # a red floor behind the list is not a mark
    assert not any(m.marked for m in reader.party.read(frame("party_red_floor")))
    assert sum(m.health < 0.3 for m in reader.party.read(frame("party_low"))) == 4


def test_the_ground_behind_a_badge_does_not_change_the_role(reader):
    """A red floor shines through inside and round the ring, and there is more of it than of the green leaf."""
    from wwmhud.layout import PARTY_ROW_Y
    from wwmhud.vision.party import BADGE_RING

    f = frame("party_marked5")
    was = [m.role for m in reader.party.read(f)]
    assert set(was) == {"healer", "damage", "tank"}
    for ground in ((40, 45, 210), (40, 190, 60), (210, 90, 40), (30, 190, 220)):
        for y in PARTY_ROW_Y:
            f[y - 70 : y + 16, 28:114][~BADGE_RING] = ground
        assert [reader.party._role(f, y) for y in PARTY_ROW_Y] == was, ground


def test_roles_in_the_five_player_list(reader):
    assert [m.role for m in reader.party.read(frame("party_marked5"))] == ["healer", "damage", "damage", "tank", "damage"]
    assert [m.role for m in reader.party.read(frame("party_me_down"))] == ["", "damage", "damage", "tank", "damage"]     # grey


@pytest.mark.parametrize("name", ["party_curtain", "party_wood"])
def test_cream_coloured_scenery_is_no_party(reader, name):
    assert reader.party.read(frame(name)) == []


@pytest.mark.parametrize("name,health", [("party_me_down", (0.19, 0.20, 0.21, 0.17)), ("party_selected", (0.0, 0.0, 0.11, 0.0))])
def test_a_fallen_player_has_no_bar_and_a_lower_number(reader, name, health):
    party = reader.party.read(frame(name))
    assert [m.down for m in party] == [True] + [False] * 4
    assert [m.health for m in party[1:]] == pytest.approx(health, abs=0.01)
    assert not any(m.marked for m in party)          # a white frame is the player's own choice


def test_the_appointed_tank_is_not_at_zero(reader):
    """For a second and a half 指定承伤 is written over his name and his bar."""
    party = reader.party.read(frame("party_appointed"))
    assert [m.sure for m in party] == [True, True, True, False, True] and not any(m.down for m in party)


def test_the_ranking_panel(reader):
    from wwmhud.ranking import is_damage
    from wwmhud.vision.text import TextReader, tight

    panel, words = reader.meter.read(frame("meter")), TextReader()
    assert not is_damage(words.read(tight(panel.title))[0])        # it shows what was healed
    assert [words.read(tight(n))[0].strip(".…") for n in panel.names] == ["ANNA", "BERT", "CARL", "DORA", "EMIL"]
    assert reader.meter.read(np.full((540, 540, 3), 60, np.uint8)) is None


def test_something_lying_over_a_row_hides_only_that_row(reader):
    picture = frame("party_low").copy()
    picture[100:195] = 60                            # loot is announced over the first row
    party = reader.party.read(picture)
    assert [m.sure for m in party] == [False] + [True] * 4 and not party[0].down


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


# ---- marks in the scene itself -------------------------------------------------------------------

def test_dice_belong_to_the_name_under_them(reader):
    own, other = sorted(reader.field.dice(frame("scene_dice")), key=lambda d: -d.size)
    assert (own.pips, own.owner) == ((2, 4, 5), "me") and (other.pips, other.owner) == ((6, 2, 5), "other")


def test_a_letter_over_a_die_does_not_change_its_number(reader):
    assert [d.pips for d in reader.field.dice(frame("scene_dice_covered"))] == [(1, 2, 1)]


def test_a_die_that_is_half_hidden_is_not_guessed(reader):
    f = frame("scene_dice_boss")
    assert [d.pips for d in reader.field.dice(f)] == [(2,)]
    f[:, :26] = 90                                   # one of its two pips is gone now
    assert reader.field.dice(f) == []


@pytest.mark.parametrize("size", [28, 34, 44, 56])
def test_every_face_near_and_far(reader, size):
    from wwmhud.vision.field import FACES, PIPS

    for bits, number in FACES.items():
        big = np.full((400, 400, 3), 70, np.uint8)
        cv2.rectangle(big, (50, 50), (350, 350), (250, 250, 250), -1)
        for (x, y), bit in PIPS.items():
            if bits & bit:
                cv2.circle(big, (50 + round(300 * x), 50 + round(300 * y)), 30, (70, 70, 70), -1)
        f = cv2.resize(big, None, fx=size / 300, fy=size / 300, interpolation=cv2.INTER_AREA)
        assert [d.pips for d in reader.field.dice(f)] == [(number,)], (number, size)


def test_only_the_bombs_count_not_everything_with_a_number(reader):
    assert reader.field.beads(frame("scene_bombs")) == [10]
    assert reader.field.beads(frame("scene_bomb_and_cat")) == [1]       # the cat has such a disc as well, with a 5
    assert reader.field.beads(frame("scene_coins")) == []


def test_nothing_else_on_the_screen_looks_like_dice_or_bombs(reader):
    for path in FIXTURES.glob("*.png"):
        if not path.name.startswith("scene_"):
            f = frame(path.stem)
            assert reader.field.beads(f) == [] and not [d for d in reader.field.dice(f) if len(d.pips) == 3], path.name


@pytest.mark.parametrize("height", [2160, 1440, 1080])
def test_a_marker_of_the_game_behind_the_words_is_noticed(reader, height):
    def marked(f):
        if height < 2160:
            f = cv2.resize(cv2.resize(f, None, fx=height / 2160, fy=height / 2160, interpolation=cv2.INTER_AREA), f.shape[1::-1], interpolation=cv2.INTER_CUBIC)
        return reader.read({"prompt": f}, 0.0).marked

    f = frame("prompt_gold")
    assert not marked(f)
    mark = np.repeat(np.repeat(frame("scene_distance"), 2, axis=0), 2, axis=1)      # it was cut at half size
    f[60 : 60 + mark.shape[0], 700 : 700 + mark.shape[1]] = mark
    assert marked(f)
    assert not any(marked(frame(n)) for n in ("prompt_red", "prompt_burning", "prompt_none"))


def in_a_row(picture):
    """The same skills the other way the game can show them: a row of smaller tiles, two more above it, the keys below."""
    from wwmhud.layout import LABELS, ROW, ROW_KEYS, ROW_SIZE, SLOTS

    out = picture.copy()
    out[210:720, 120:660] = cv2.GaussianBlur(picture[600:720, 60:200], (0, 0), 9).mean(axis=(0, 1))
    size = round(120 * ROW_SIZE)
    diamond = np.abs(np.mgrid[0:size, 0:size] - (size - 1) / 2).sum(0) < 82 * ROW_SIZE
    tiles = {**{name: (place, name) for name, place in ROW.items()}, "light": ((267, 477), "TAB"), "heavy": ((396, 477), "TAB")}
    for (x, y), name in tiles.values():
        a, b = SLOTS[name]
        small = cv2.resize(picture[b - 60 : b + 60, a - 60 : a + 60], (size, size), interpolation=cv2.INTER_AREA)
        out[y - size // 2 : y - size // 2 + size, x - size // 2 : x - size // 2 + size][diamond] = small[diamond]
    for name in ("Q", "E"):
        a, b = LABELS[name]
        out[ROW_KEYS - 24 : ROW_KEYS + 24, ROW[name][0] - 36 : ROW[name][0] + 36] = picture[b - 24 : b + 24, a - 36 : a + 36]
    return out


@pytest.mark.parametrize("name", ["skills_fan_ready", "skills_fan_q7_flute24", "skills_umbrella_q28", "skills_sword_again", "skills_spear", "skills_sword_beside_fan"])
def test_skills_in_a_row_read_like_the_cross(name):
    picture = frame(name)
    cross = HudReader(ROOT / "assets").slots.read(picture)
    slots, row = HudReader(ROOT / "assets").slots, in_a_row(picture)
    seen = [slots.read(row) for _ in range(40)]
    assert not any(s.visible and s.sure for s in seen[:25]) and seen[-1].visible and seen[-1].sure and slots.in_row
    last = seen[-1]
    assert float(last.hand @ cross.hand) > 0.97
    for key in ("Q", "E", "1", "2", "3", "4"):
        a, b = last.slots[key], cross.slots[key]
        assert (a.state, a.again, a.number and a.number.value) == (b.state, b.again, b.number and b.number.value), key
        if a.state == "ready" and key in "QE":
            assert float(a.drawing @ b.drawing) > 0.97
    assert all(np.array_equal(last.labels[key], cross.labels[key]) for key in ("Q", "E"))
    again = [slots.read(picture) for _ in range(25)]                     # and back, when the setting is changed
    assert not slots.in_row and again[-1].slots["E"].state == cross.slots["E"].state


def test_nobody_with_the_cross_is_taken_for_one_with_the_row():
    slots = HudReader(ROOT / "assets").slots
    for picture in ["skills_fan_ready"] * 20 + ["skills_hidden"] * 90 + ["skills_loading_screen"] * 90 + ["skills_swapping"] * 90 + ["skills_umbrella_q28"]:
        seen = slots.read(frame(picture))
        assert not slots.in_row, picture
    assert seen.visible and seen.slots["Q"].number.value == 28


def test_a_red_drawing_counts_on_a_darker_tile_too():
    """Seen with one style: the paper of its second press is at 145 instead of 180 and more."""
    picture = frame("skills_sword_again")
    dim = np.clip(picture.astype(np.float32) * 0.78, 0, 255).astype(np.uint8)
    dim[517:637, 411:531] = picture[517:637, 411:531]                    # the tile for swapping as it was
    slot = HudReader(ROOT / "assets").slots.read(dim).slots["E"]
    assert slot.state == "ready" and slot.again

