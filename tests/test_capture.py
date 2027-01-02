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
    seen, every = [], {"prompt": 1, "field": 0}
    world.capture.on_shot = seen.append
    world.capture.paces = lambda: every
    world.run(10, 200)
    assert seen and not any("field" in s.regions for s in seen)
    seen.clear()
    every["field"] = 2
    world.run(10, 200)
    cut = [s.regions["field"] for s in seen if "field" in s.regions]
    assert len(cut) == pytest.approx(len(seen) / 2, abs=1) and cut[0].shape == (540, 1440, 3)


def test_each_part_is_cut_out_as_often_as_it_is_wanted(world):
    seen = []
    world.capture.on_shot = seen.append
    world.capture.paces = lambda: {"skills": 6, "prompt": 3, "boss": 2, "party": 2, "buffs": 0}
    world.run(60, 200)
    counts = {n: sum(n in s.regions for s in seen) for n in ("skills", "prompt", "boss", "party", "buffs")}
    assert counts == pytest.approx({"skills": 20, "prompt": 40, "boss": 60, "party": 60, "buffs": 0}, abs=1)
    assert not any({"boss", "party"} <= set(s.regions) for s in seen)        # they take turns
    assert world.begun == ["window"]


def test_nothing_is_captured_while_everything_is_closed(world):
    paces, seen = {"skills": 0, "prompt": 0}, []
    world.capture.on_shot = seen.append
    world.capture.paces = lambda: paces
    world.run(10, 200)
    assert world.begun == [] and not seen and world.capture.mode == "idle"
    paces["prompt"] = 1
    world.run(5, 200)
    assert world.begun == ["window"] and seen
    paces["prompt"] = 0
    world.run(2, 200)
    assert world.capture._control is None and world.capture.mode == "idle"


# ---- older Windows ---------------------------------------------------------------------------------

SINCE = {"cursor_capture": 19041, "draw_border": 20348, "minimum_update_interval": 26100}     # the build that brought each of them


@pytest.fixture()
def library(monkeypatch):
    """Stands in for the capture library and for Windows itself: whoever asks for something this build does not have gets no
    capture at all, and there is room for one picture only, so that no other is made while one is held."""
    import windows_capture

    class Library:
        build, now, fetched, tries, refusal = module.BUILD, 100.0, 0, 0, None
        asked: dict = {}

        def play(self, seconds, rate):
            """A game that draws so many pictures in a second."""
            picture, end = np.full((1080, 1920, 4), 200, np.uint8), self.now + seconds
            while True:
                self.now = (int(self.now * rate + 1e-6) + 1) / rate
                if self.now >= end:
                    return
                self.fetched += 1
                self.handlers["on_frame_arrived"](type("Frame", (), {"frame_buffer": picture}), None)

    lib = Library()

    class Session:
        def __init__(self, monitor_index=None, window_hwnd=None, **wishes):
            lib.asked, lib.handlers = wishes, {}

        def event(self, handler):
            lib.handlers[handler.__name__] = handler

        def start_free_threaded(self):
            lib.tries += 1
            if lib.refusal:
                raise Exception(lib.refusal)
            for name, wish in lib.asked.items():
                if wish is not None and lib.build < SINCE[name]:
                    raise Exception(f"Capture session threw an exception: {name} is not supported")
            return type("Control", (), {"stop": lambda self: None})()

    def wait(event, seconds):
        lib.now += seconds

    monkeypatch.setattr(windows_capture, "WindowsCapture", Session)
    monkeypatch.setattr(module.time, "monotonic", lambda: lib.now)
    monkeypatch.setattr(module.threading.Event, "wait", wait)
    return lib


def started(library, build, seen):
    library.build = build
    c = module.Capture(seen.append, log=lambda line: None, build=build)
    c.area = (0, 0, 1920, 1080)
    c._begin(7, None)
    return c


@pytest.mark.parametrize("build", [18362, 18363, 19041, 19045, 20348, 22000, 22621, 22631, 26100, 26300])
def test_it_asks_windows_for_all_that_this_build_has_and_nothing_else(library, build):
    c = started(library, build, [])
    assert c._control is not None and c.mode == "window" and library.tries == 1
    assert {name for name, wish in library.asked.items() if wish is not None} == {name for name, since in SINCE.items() if build >= since}


@pytest.mark.parametrize("build", [26100, 26200, 26300])
def test_a_new_windows_11_is_asked_for_what_it_always_was_and_never_waits(library, build, monkeypatch):
    assert module.wishes(build) == {"cursor_capture": False, "draw_border": False, "minimum_update_interval": 33}
    monkeypatch.setattr(module.threading.Event, "wait", lambda event, seconds: pytest.fail("this one sends fewer pictures by itself"))
    seen = []
    c = module.Capture(seen.append, log=lambda line: None, build=build)
    library.build, c.area = 26300, (0, 0, 1920, 1080)
    c._begin(7, None)
    library.play(2, 30)
    assert len(seen) == pytest.approx(60, abs=2)


@pytest.mark.parametrize("build", [19045, 22631])
@pytest.mark.parametrize("rate", [30, 60, 144, 240])
def test_an_older_windows_is_kept_from_fetching_every_picture_of_the_game(library, build, rate):
    seen = []
    started(library, build, seen)
    library.play(5, rate)
    assert 27 <= len(seen) / 5 <= 37                                      # as often as on a new Windows 11
    assert library.fetched <= len(seen) * 1.05                            # and hardly any for nothing


@pytest.mark.parametrize("build", [19045, 22631])
def test_an_older_windows_that_has_less_than_its_number_says_still_gives_pictures(library, build):
    seen = []
    c = module.Capture(seen.append, log=lambda line: None, build=build)
    library.build, c.area = 18362, (0, 0, 1920, 1080)                     # what it really has
    c._begin(7, None)
    library.play(2, 144)
    assert c._control is not None and c.mode == "window" and not any(wish is not None for wish in library.asked.values())
    assert 54 <= len(seen) <= 74 and library.fetched <= len(seen) * 1.05


@pytest.mark.parametrize("build", [19045, 22631])
def test_one_refusal_for_another_reason_does_not_cost_the_rest_of_the_day(library, build):
    """The driver starts anew, or the game is just building its window: the next capture is asked for everything again."""
    c = module.Capture(lambda shot: None, log=lambda line: library.__setattr__("refusal", None), build=build)
    library.build, library.refusal, c.area = build, "device removed", (0, 0, 1920, 1080)
    c._begin(7, None)
    assert c._control is not None and library.tries == 2 and c.build == build
    c._end_session()
    c._begin(7, None)
    assert library.tries == 3 and library.asked == module.wishes(build) and library.asked["cursor_capture"] is False


@pytest.mark.parametrize("told,file,build", [
    (26300, 26100, 26300), (22631, 22621, 22631), (19045, 19041, 19045), (18363, 18362, 18363),      # as it is
    (9200, 26100, 26100), (7600, 22621, 22621), (6002, 19041, 19041)])                               # in a compatibility mode
def test_a_compatibility_mode_does_not_make_windows_older(monkeypatch, told, file, build):
    from types import SimpleNamespace

    monkeypatch.setattr(module.sys, "getwindowsversion", lambda: SimpleNamespace(build=told, platform_version=(10, 0, file)))
    assert module.windows_build() == build
    full = {name for name, wish in module.wishes(build).items() if wish is not None}
    assert full == {name for name, since in SINCE.items() if file >= since}


@pytest.mark.parametrize("build,tries", [(18362, 1), (19045, 2), (22631, 2), (26100, 1), (26300, 1)])
def test_a_window_that_cannot_be_captured_is_still_refused(library, build, tries):
    c = module.Capture(lambda shot: None, log=lambda line: None, build=build)
    library.build, library.refusal, c.area = build, "access denied", (0, 0, 1920, 1080)
    with pytest.raises(Exception, match="access denied"):
        c._begin(7, None)
    assert c._control is None and c.build == build and library.tries == tries      # and nothing is given up for the next window


# ---- how often ---------------------------------------------------------------------------------------

@pytest.mark.parametrize("build", [19045, 22631, 26300])
@pytest.mark.parametrize("rate", module.RATES)
def test_the_player_chooses_how_often_the_screen_is_read(library, build, rate):
    seen = []
    library.build = build
    c = module.Capture(seen.append, log=lambda line: None, build=build, paces=lambda: {"skills": 1, "boss": 2, "meter": 80, "field": 0}, rate=rate)
    c.area = (0, 0, 1920, 1080)
    c._begin(7, None)
    assert library.asked["minimum_update_interval"] == (round(1000 / rate) if rate < 30 else 33) or build < 26100
    library.play(20, min(60, rate) if build >= 26100 else 60)            # a new Windows sends no more than it was asked for
    assert len(seen) / 20 == pytest.approx(rate, rel=0.25)
    parts = {name: sum(name in shot.regions for shot in seen) / 20 for name in ("skills", "boss", "meter", "field")}
    assert parts["skills"] == pytest.approx(rate, rel=0.25) and parts["field"] == 0
    assert parts["boss"] == pytest.approx(min(rate, 15), rel=0.3)        # as often as before while there are enough pictures
    assert parts["meter"] == pytest.approx(0.375, rel=0.4)               # the ranking never needs more


def test_a_picture_that_is_held_is_let_go_when_the_capture_ends():
    import threading
    import time as clock

    c = module.Capture(lambda shot: None, log=lambda line: None, build=19045, rate=2)
    c._last_frame = clock.monotonic()
    holding = threading.Thread(target=c._hold)
    holding.start()
    clock.sleep(0.03)
    assert holding.is_alive()                        # for 0.4 s
    began = clock.monotonic()
    c._end_session()
    holding.join(1)
    assert clock.monotonic() - began < 0.15
