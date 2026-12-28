"""Speech: every phrase the rules can say has a file, urgent calls cut in, stale ones are dropped. Nothing is played."""

import json
import re
import time
import wave
from pathlib import Path

import pytest

from wwmhud import voice

ROOT = Path(__file__).resolve().parent.parent
SOUNDS = ROOT / "assets" / "voice"


def test_every_phrase_has_a_playable_file():
    book = json.loads((ROOT / "assets" / "prompts.json").read_text(encoding="utf-8"))
    phrases = set(voice.FIXED) | {e.get("say", e["call"]) for e in book.values()}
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
