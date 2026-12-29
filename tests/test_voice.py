"""Speech: every phrase the rules can say has a file, urgent calls cut in, stale ones are dropped. Nothing is played."""

import re
import time
import wave
from pathlib import Path

import pytest

from wwmhud import voice
from wwmhud.prompts import PromptBook

ROOT = Path(__file__).resolve().parent.parent
SOUNDS = ROOT / "assets" / "voice"


def test_every_phrase_has_a_playable_file():
    phrases = set(voice.FIXED) | set(PromptBook(ROOT / "assets" / "prompts.json").phrases())
    source = (ROOT / "wwmhud" / "tracker.py").read_text(encoding="utf-8")
    phrases |= {p for p in re.findall(r'_say\("([^"]+)"', source)}
    for phrase in phrases:
        with wave.open(str(SOUNDS / voice.file_name(phrase))) as f:
            assert 0.05 < f.getnframes() / f.getframerate() < 3, phrase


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

    levels = [loudness(p) for p in SOUNDS.glob("say_*.wav")]
    assert max(levels) - min(levels) < 4
