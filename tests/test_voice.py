"""Speech: every phrase the rules can say has a file, urgent calls cut in, stale ones are dropped. Nothing is played."""

import re
import time
import wave
from pathlib import Path

import numpy as np
import pytest

from wwmhud import voice
from wwmhud.prompts import PromptBook

ROOT = Path(__file__).resolve().parent.parent
SOUNDS = ROOT / "assets" / "voice"


def test_every_phrase_has_a_playable_file():
    book = PromptBook(ROOT / "assets" / "prompts.json", ROOT / "assets" / "english.json")
    book.speak(True)
    phrases = set(voice.FIXED) | set(book.phrases())
    source = (ROOT / "wwmhud" / "tracker.py").read_text(encoding="utf-8")
    phrases |= {p for p in re.findall(r'_say\("([^"]+)"', source)}
    for phrase in phrases:
        with wave.open(str(SOUNDS / voice.file_name(phrase))) as f:
            assert 0.05 < f.getnframes() / f.getframerate() < 3, phrase


def test_the_other_speaker_says_everything_and_is_as_quick():
    """A call that takes longer is over too late, and a slow number of the countdown would be wrong."""
    usual, other = ({f.name: f for f in (ROOT / "assets" / name).glob("say_*.wav")} for name in ("voice", "voice_hoho"))
    assert not set(other) - set(usual)
    book = PromptBook(ROOT / "assets" / "prompts.json", ROOT / "assets" / "english.json")
    book.speak(True)
    needed = {voice.file_name(p) for p in set(voice.FIXED) | set(book.phrases())}
    assert not needed - set(other)
    for name, f in other.items():
        x = voice.samples(f)
        assert 2205 < len(x) < 1.3 * len(voice.samples(usual[name])) + 2205, name
        assert 0.05 < float(np.abs(x).max()) <= 1.0 and float(np.abs(x[:1100]).max()) > 0.01, name     # not silent, and it begins at once
    for n in voice.COUNT:
        assert len(voice.samples(other[voice.file_name(n)])) / 22050 < 0.5


@pytest.fixture()
def played(monkeypatch):
    out = []
    names = {voice.file_name(p): p for p in [*voice.FIXED, "#beep", "#low", "盖骰子"]}
    monkeypatch.setattr(voice.winsound, "PlaySound", lambda path, flags: out.append(names[Path(path).name]))
    return out


def test_urgent_calls_cut_in_and_the_rest_waits(played):
    v = voice.Voice([SOUNDS])
    v.say("补伞")
    time.sleep(0.15)
    v.say("点你了")
    time.sleep(0.15)
    assert played == ["补伞", "点你了"]
    v.say("#low")                       # less urgent than what is playing: waits its turn
    time.sleep(0.9)
    assert played == ["补伞", "点你了", "#low"]


def test_a_call_that_comes_too_late_is_dropped(played):
    v = voice.Voice([SOUNDS])
    v._queue.append((time.monotonic() - 1.0, "卸势"))
    v._wake.set()
    time.sleep(0.2)
    assert played == []


def test_phrases_start_at_once():
    import numpy as np

    for path in SOUNDS.glob("say_*.wav"):
        with wave.open(str(path)) as f:
            samples = np.abs(np.frombuffer(f.readframes(f.getnframes()), "<i2").astype(int))
            assert np.flatnonzero(samples > 500)[0] / f.getframerate() < 0.02, path.name


def test_switched_off_means_silent(played):
    v = voice.Voice([SOUNDS], enabled=False)
    v.say("卸势")
    time.sleep(0.2)
    assert played == []


def test_only_one_copy_runs():
    from wwmhud import app

    name = f"wwm-hud-test-{time.time_ns()}"
    assert app._already_running(name) is False
    assert app._already_running(name) is True


def test_where_to_go_is_said_before_that_it_is_you(played, monkeypatch):
    names = {voice.file_name(p): p for p in ["点名去场边", "点你了"]}
    out = []
    monkeypatch.setattr(voice.winsound, "PlaySound", lambda path, flags: out.append((time.monotonic(), names[Path(path).name])))
    v = voice.Voice([SOUNDS])
    v.say("点名去场边")
    time.sleep(0.3)
    v.say("点你了")
    time.sleep(1.4)
    assert [w for _, w in out] == ["点名去场边", "点你了"] and out[1][0] - out[0][0] > 0.8


def test_one_bad_sound_does_not_silence_the_rest(monkeypatch):
    out, log = [], []

    def play(path, flags):
        if not out:
            out.append("broken")
            raise RuntimeError("device busy")
        out.append(Path(path).name)

    monkeypatch.setattr(voice.winsound, "PlaySound", play)
    v = voice.Voice([SOUNDS], log=log.append)
    v.say("卸势")
    time.sleep(1.0)
    v.say("治疗")
    time.sleep(0.3)
    assert out == ["broken", voice.file_name("治疗")] and "device busy" in log[0]


def test_all_words_are_about_equally_loud():
    import sys

    sys.path.insert(0, str(ROOT / "tools"))
    from make_voice import loudness

    numbers = {voice.file_name(n) for n in voice.COUNT}
    levels = [loudness(p) for p in SOUNDS.glob("say_*.wav") if p.name not in numbers]
    assert max(levels) - min(levels) < 4


def test_three_and_two_are_heard_as_well_as_one():
    import sys

    sys.path.insert(0, str(ROOT / "tools"))
    from make_voice import _load, heard

    three, two, one = (heard(x, shape.framerate) for shape, x in (_load(SOUNDS / voice.file_name(n)) for n in "三二一"))
    assert abs(three - one) < 1 and abs(two - one) < 1


# ---- tones ---------------------------------------------------------------------------------------

LEVELS = PromptBook(ROOT / "assets" / "prompts.json").levels()


def spectrum(x):
    import numpy as np

    return np.abs(np.fft.rfft(x * np.hanning(len(x))))


def test_every_call_has_its_tone_and_the_words_stay_clear(tmp_path):
    import numpy as np

    v = voice.Voice([SOUNDS])
    v.prepare(LEVELS, tmp_path)
    assert set(voice.LEVELS) | set(LEVELS) == set(v._mixed)
    assert not set(voice.COUNT) & set(v._mixed)      # a countdown is short enough as it is
    for phrase in ("卸势", "点你了", "全员上墙"):
        level = {**LEVELS, **voice.LEVELS}[phrase]
        whole, words, lead = voice.samples(v._find(phrase)), voice.samples(SOUNDS / voice.file_name(phrase)), voice.TONES[level]
        start = int(lead * 22050)
        assert len(whole) == max(start + len(words), len(voice.samples(SOUNDS / f"tone_{level}.wav")))
        assert np.abs(whole[: start // 2]).max() > 0.1 and lead <= 0.3
        spoken = whole[start : start + len(words)]
        assert float(np.corrcoef(spoken, words)[0, 1]) > 0.9, phrase
    v.tones = False
    assert v._find("卸势").parent == SOUNDS


def test_the_tones_tell_how_bad_it_is():
    from collections import Counter

    assert LEVELS["全员上墙"] == "deadly" and LEVELS["连卸三次"] == "danger" and LEVELS["盖骰子"] == "notice"
    share = Counter(LEVELS.values())
    assert share["deadly"] < share["danger"] < share["notice"]       # the worst one has to stay rare
    parts = {level: spectrum(voice.samples(SOUNDS / f"tone_{level}.wav")[:2600]) for level in voice.TONES}
    for a in parts:
        for b in parts:
            assert a == b or float(parts[a] @ parts[b]) / float((parts[a] @ parts[a]) * (parts[b] @ parts[b])) ** 0.5 < 0.7, (a, b)


def test_sounds_of_the_players_own_come_first(tmp_path):
    import shutil

    own, log = tmp_path / "音效", []
    own.mkdir()
    shutil.copy(ROOT / "tests" / "fixtures" / "tone.ogg", own / "致命.ogg")
    shutil.copy(ROOT / "tests" / "fixtures" / "tone.ogg", own / "补伞.ogg")
    with wave.open(str(own / "嘀.wav"), "wb") as f:       # as sound programs write them
        f.setnchannels(2)
        f.setsampwidth(3)
        f.setframerate(48000)
        f.writeframes(b"\x00\x00\x20" * 2 * 4800)
    (own / "点名.mp3").write_bytes(b"this is not a sound")
    v = voice.Voice([SOUNDS], log=log.append, own=own)
    v.prepare(LEVELS, tmp_path / "mixed")
    assert (own / "说明.txt").exists() and len(log) == 1 and "#mark" in log[0]
    assert len(voice.samples(v._find("#beep"))) == pytest.approx(2205, abs=2) and float(voice.samples(v._find("#beep")).max()) == pytest.approx(0.25, abs=0.01)
    assert len(voice.samples(v._find("补伞"))) == pytest.approx(0.52 * 22050, rel=0.05)
    assert len(voice.samples(v._find("全员上墙"))) > len(voice.samples(SOUNDS / voice.file_name("全员上墙"))) + 0.4 * 22050
    assert v._find("点你了").parent == tmp_path / "mixed" and v._find("#low").parent == SOUNDS      # the rest is as shipped
    old = set((tmp_path / "mixed").glob("*.wav"))
    (own / "致命.ogg").unlink()
    again = voice.Voice([SOUNDS], own=own)
    again.prepare(LEVELS, tmp_path / "mixed")
    assert set((tmp_path / "mixed").glob("*.wav")) != old and all(p.exists() for p in again._mixed.values())


def test_a_number_that_has_to_wait_is_not_said_any_more(played, monkeypatch):
    names = {voice.file_name(p): p for p in ["一", "二", "三", "点名去场边"]}
    monkeypatch.setattr(voice.winsound, "PlaySound", lambda path, flags: played.append(names[Path(path).name]))
    v = voice.Voice([SOUNDS])
    v._queue.append((time.monotonic() - 0.4, "二"))
    v._wake.set()
    time.sleep(0.2)
    assert played == []
    v.say("点名去场边")
    time.sleep(0.5)
    v.say("一")                                      # the last one cuts in, whatever is being said
    time.sleep(0.15)
    assert played == ["点名去场边", "一"]
