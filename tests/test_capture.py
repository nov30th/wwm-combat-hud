"""When to give up on the game window, played through with a fake clock and a fake capture library."""

import numpy as np
import pytest

from wwmhud import capture as module


@pytest.fixture()
def world(monkeypatch):
    class World:
        now, window, front = 100.0, 7, False
        begun: list = []
        log: list = []

    w = World()
    w.begun, w.log = [], []
    monkeypatch.setattr(module.time, "monotonic", lambda: w.now)
    monkeypatch.setattr(module, "find_game", lambda: w.window)
    monkeypatch.setattr(module, "client_rect", lambda hwnd: (0, 0, 3840, 2160) if hwnd else None)
    monkeypatch.setattr(module, "monitors", lambda: [(0, 0, 3840, 2160)])
    monkeypatch.setattr(module, "covered", lambda hwnd, area: False)
    monkeypatch.setattr(module, "other_on_top", lambda hwnd, area: w.front)
    c = module.Capture(lambda shot: None, log=w.log.append)

    def begin(hwnd, monitor):
        c.mode = "window" if hwnd else "monitor"
        c._started = c._last_frame = c._last_bright = w.now
        c._control = object()
        c._now = hwnd, monitor
        w.begun.append(c.mode)

    def end():
        c._control = None

    monkeypatch.setattr(c, "_begin", begin)
    monkeypatch.setattr(c, "_end_session", end)

    def run(seconds, light):
        """`light`: None = no frames at all, 0 = black ones, 200 = a picture."""
        for _ in range(int(seconds * 2)):
            w.now += 0.5
            if light is not None and c._control is not None:
                c._frame(np.full((2160, 3840, 4), light, np.uint8), *c._now)
            c._tick()

    w.capture, w.run = c, run
    return w


def test_a_loading_screen_does_not_lose_the_window(world):
    world.run(5, 200)
    world.run(40, 0)            # black
    world.run(12, None)         # frozen
    world.run(5, 200)
    assert set(world.begun) == {"window"} and world.capture.mode == "window"


def test_a_window_that_stops_for_good_is_started_again(world):
    world.run(3, 200)
    world.run(20, None)
    assert world.begun == ["window", "window"]


def test_a_window_that_never_shows_anything_uses_the_monitor_and_tries_again(world):
    world.run(6, 0)
    assert world.capture.mode == "monitor"
    world.run(30, 200)          # the monitor has a picture, so the window gets another chance, and it works now
    assert world.capture.mode == "window"
    world.run(60, 200)
    assert world.begun.count("monitor") == 1


def test_other_windows_are_not_read_through_the_monitor(world):
    seen = []
    world.capture.on_shot = seen.append
    world.run(6, 0)
    world.front = True
    world.run(2, 200)
    seen.clear()
    world.run(10, 200)
    assert seen == []


def test_the_scene_is_only_cut_out_when_it_is_wanted(world):
    seen, every = [], [0]
    world.capture.on_shot = seen.append
    world.capture.field_every = lambda: every[0]
    world.run(10, 200)
    assert seen and not any("field" in s.regions for s in seen)
    seen.clear()
    every[0] = 2
    world.run(10, 200)
    cut = [s.regions["field"] for s in seen if "field" in s.regions]
    assert len(cut) == pytest.approx(len(seen) / 2, abs=1) and cut[0].shape == (540, 1440, 3)
