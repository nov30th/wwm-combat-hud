"""Getting pictures of the game: from its window, or from the whole screen it is on.

Only public Windows capture is used. The game process is never opened: its
window is found by matching process ids from a system-wide process list.
"""

from __future__ import annotations

import ctypes
import sys
import threading
import time
from ctypes import wintypes as w
from dataclasses import dataclass
from typing import Callable

import cv2
import numpy as np

from .layout import REGIONS

GAME_EXES = ("yysls.exe", "wwm.exe")
INTERVAL_MS = 33
FULL = 30                                   # pictures a second, as many as that interval gives
RATES = (30, 15, 10, 5, 2)                  # what the player can choose from


def windows_build() -> int:
    """A program that somebody has set to a compatibility mode is given the number of an old Windows. The second one comes from
    a system file: always true, but only the first build of its family, 26100 for all that is newer."""
    version = sys.getwindowsversion()
    return max(version.build, version.platform_version[2])


BUILD = windows_build()
OLDEST = 18362                              # Windows 10 1903: before that no program may take pictures of a window this way
WINDOWS_11 = 22000                          # the first build of it; before that it is Windows 10
PACED = 26100                               # Windows 11 24H2, the first that sends fewer pictures when it is asked to
SINCE = {"cursor_capture": 19041, "draw_border": 20348, "minimum_update_interval": PACED}       # the build that brought each of them
# These are cut out of the pictures between those that carry the rest, so that no picture has to carry everything.
LATER = {"buffs": 1, "party": 1, "meter": 1, "lamp": 1}
Rect = tuple[int, int, int, int]            # left, top, width, height in screen pixels

_user = ctypes.WinDLL("user32", use_last_error=True)
_user.GetForegroundWindow.restype = w.HWND
_user.WindowFromPoint.argtypes, _user.WindowFromPoint.restype = [w.POINT], w.HWND
_user.GetAncestor.argtypes, _user.GetAncestor.restype = [w.HWND, w.UINT], w.HWND
_kernel = ctypes.WinDLL("kernel32", use_last_error=True)
_kernel.CreateToolhelp32Snapshot.restype = w.HANDLE


class _ProcessEntry(ctypes.Structure):
    _fields_ = [
        ("dwSize", w.DWORD), ("cntUsage", w.DWORD), ("th32ProcessID", w.DWORD),
        ("th32DefaultHeapID", ctypes.c_size_t), ("th32ModuleID", w.DWORD), ("cntThreads", w.DWORD),
        ("th32ParentProcessID", w.DWORD), ("pcPriClassBase", ctypes.c_long), ("dwFlags", w.DWORD),
        ("szExeFile", ctypes.c_wchar * 260),
    ]


class _MonitorInfo(ctypes.Structure):
    _fields_ = [("cbSize", w.DWORD), ("rcMonitor", w.RECT), ("rcWork", w.RECT), ("dwFlags", w.DWORD)]


def _game_pids() -> set[int]:
    snapshot = _kernel.CreateToolhelp32Snapshot(0x2, 0)
    entry = _ProcessEntry()
    entry.dwSize = ctypes.sizeof(entry)
    pids: set[int] = set()
    ok = _kernel.Process32FirstW(w.HANDLE(snapshot), ctypes.byref(entry))
    while ok:
        if entry.szExeFile.lower() in GAME_EXES:
            pids.add(int(entry.th32ProcessID))
        ok = _kernel.Process32NextW(w.HANDLE(snapshot), ctypes.byref(entry))
    _kernel.CloseHandle(w.HANDLE(snapshot))
    return pids


def client_rect(hwnd: int) -> Rect | None:
    """The picture area of a window in screen pixels, without its title bar."""
    rect, origin = w.RECT(), w.POINT(0, 0)
    if not _user.IsWindow(hwnd) or _user.IsIconic(hwnd) or not _user.GetClientRect(hwnd, ctypes.byref(rect)):
        return None
    _user.ClientToScreen(hwnd, ctypes.byref(origin))
    size = rect.right - rect.left, rect.bottom - rect.top
    return (origin.x, origin.y, *size) if min(size) > 400 else None


def find_game() -> int | None:
    """The game's main window: the largest visible one that belongs to the client."""
    pids = _game_pids()
    if not pids:
        return None
    best: tuple[int, int] | None = None

    @ctypes.WINFUNCTYPE(ctypes.c_bool, w.HWND, w.LPARAM)
    def visit(hwnd: int, _: int) -> bool:
        nonlocal best
        pid = w.DWORD()
        _user.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
        if pid.value in pids and _user.IsWindowVisible(hwnd):
            rect = client_rect(hwnd)
            if rect and rect[2] >= 1000 and (best is None or rect[2] * rect[3] > best[0]):
                best = rect[2] * rect[3], int(hwnd)
        return True

    _user.EnumWindows(visit, 0)
    return best[1] if best else None


def covered(hwnd: int | None, area: Rect) -> bool:
    """Is another program's window in front, over the middle of the game?"""
    front = _user.GetForegroundWindow()
    if not hwnd or not front or front == hwnd:
        return False
    pids = w.DWORD(), w.DWORD()
    _user.GetWindowThreadProcessId(front, ctypes.byref(pids[0]))
    _user.GetWindowThreadProcessId(hwnd, ctypes.byref(pids[1]))
    if pids[0].value in (pids[1].value, _kernel.GetCurrentProcessId()):
        return False
    r = w.RECT()
    _user.GetWindowRect(front, ctypes.byref(r))
    cx, cy = area[0] + area[2] // 2, area[1] + area[3] // 2
    return r.left <= cx < r.right and r.top <= cy < r.bottom


def other_on_top(hwnd: int, area: Rect) -> bool:
    """Whose window is really on top in the middle of the game picture? The overlay's own let the mouse through."""
    top = _user.GetAncestor(_user.WindowFromPoint(w.POINT(area[0] + area[2] // 2, area[1] + area[3] // 2)), 2)
    if not top or top == hwnd:
        return False
    pids = w.DWORD(), w.DWORD()
    _user.GetWindowThreadProcessId(top, ctypes.byref(pids[0]))
    _user.GetWindowThreadProcessId(hwnd, ctypes.byref(pids[1]))
    return pids[0].value not in (pids[1].value, _kernel.GetCurrentProcessId())


def monitors() -> list[Rect]:
    """Monitors in the order the capture library numbers them (1, 2, ...)."""
    out: list[Rect] = []

    @ctypes.WINFUNCTYPE(ctypes.c_bool, w.HMONITOR, w.HDC, ctypes.POINTER(w.RECT), w.LPARAM)
    def visit(handle: int, _dc: int, _rect: object, _data: int) -> bool:
        info = _MonitorInfo()
        info.cbSize = ctypes.sizeof(info)
        _user.GetMonitorInfoW(w.HMONITOR(handle), ctypes.byref(info))
        r = info.rcMonitor
        out.append((r.left, r.top, r.right - r.left, r.bottom - r.top))
        return True

    _user.EnumDisplayMonitors(None, None, visit, 0)
    return out


def monitor_of(rect: Rect) -> int:
    cx, cy = rect[0] + rect[2] // 2, rect[1] + rect[3] // 2
    for i, (x, y, width, height) in enumerate(monitors()):
        if x <= cx < x + width and y <= cy < y + height:
            return i
    return 0


def cut_regions(frame: np.ndarray, area: Rect, wanted: set[str] | None = None) -> dict[str, np.ndarray]:
    """Copy the HUD regions out of a frame. `area` is where the game picture sits inside the frame."""
    ox, oy, width, height = area
    out: dict[str, np.ndarray] = {}
    for name, region in REGIONS.items():
        if wanted is not None and name not in wanted:
            continue
        x, y, rw, rh = region.on(width, height)
        x, y = x + ox, y + oy
        if x < 0 or y < 0 or x + rw > frame.shape[1] or y + rh > frame.shape[0]:
            continue
        part = frame[y : y + rh, x : x + rw, :3]
        size = region.w // region.shrink, region.h // region.shrink
        if (rw, rh) != size:
            part = cv2.resize(part, size, interpolation=cv2.INTER_CUBIC if rw < size[0] else cv2.INTER_AREA)
        out[name] = np.array(part, order="C", copy=True)
    return out


def between(rate: int) -> int:
    """Milliseconds from one picture to the next."""
    return INTERVAL_MS if rate >= FULL else round(1000 / max(rate, 1))


def wishes(build: int, interval: int = INTERVAL_MS) -> dict[str, bool | int | None]:
    """What the capture library is asked for: no mouse pointer, no yellow frame round the game, and not every picture. Only for
    as much of it as this Windows knows, because asked for anything else the library gives no picture at all."""
    wanted = {"cursor_capture": False, "draw_border": False, "minimum_update_interval": interval}
    return {name: wish if build >= SINCE[name] else None for name, wish in wanted.items()}


@dataclass
class Shot:
    t: float
    regions: dict[str, np.ndarray]


class Capture:
    """Keeps the newest shot. Falls back from the window to its monitor when the window never gives a picture.

    A window that worked before is never given up: loading screens are black or freeze for many seconds."""

    def __init__(self, on_shot: Callable[[Shot], None], whole_screen: bool = False, log: Callable[[str], None] = print, paces: Callable[[], dict[str, int]] = lambda: {"skills": 1, "prompt": 1}, build: int = BUILD, rate: int = FULL):
        self.on_shot = on_shot
        self.build = build                   # of Windows
        self.rate = rate                     # pictures a second
        self.paces = paces                   # in how many shots each part is wanted once, see Tracker.paces
        self.whole_screen = whole_screen
        self.log = log
        self.area: Rect | None = None        # the game picture on the screen
        self.mode = "waiting"
        self.frames = 0
        self._control = None
        self._hwnd: int | None = None
        self._last_frame = 0.0
        self._last_bright = 0.0
        self._started = 0.0
        self._count = 0
        self._window_failed: set[int] = set()        # captured through the monitor for now
        self._good: set[int] = set()                 # have given a picture
        self._tries: dict[int, int] = {}             # how often the window gave none
        self._retry_at = 0.0
        self._other_in_front = False
        self._stop = threading.Event()
        self._let_go = threading.Event()             # of a picture that is held, see _hold
        self._lock = threading.Lock()
        self._thread = threading.Thread(target=self._watch, name="capture-watch", daemon=True)

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self._end_session()

    @property
    def in_view(self) -> bool:
        """False while the player has another window over the game."""
        if self.mode == "monitor" and not self.whole_screen and self._other_in_front:
            return False
        return self.whole_screen or self.area is None or not covered(self._hwnd, self.area)

    def set_rate(self, rate: int) -> None:
        """Windows is told at the start of a capture how often it is to send a picture, so it begins anew."""
        self.rate = rate
        self._end_session()

    def restart(self, whole_screen: bool) -> None:
        self.whole_screen = whole_screen
        self._window_failed.clear()
        self._tries.clear()
        self._end_session()

    # ---- session handling ------------------------------------------------------------------------

    def _watch(self) -> None:
        while not self._stop.is_set():
            try:
                self._tick()
            except Exception as error:  # noqa: BLE001 - keep watching, the game may just be starting
                self.log(f"capture error: {type(error).__name__}: {error}")
                self._end_session()
                self._stop.wait(2.0)
            self._stop.wait(0.5)

    def _tick(self) -> None:
        now = time.monotonic()
        if not any(self.paces().values()):           # the player has closed everything: then nothing is captured either
            if self._control is not None:
                self._end_session()
            self.mode = "idle"
            return
        if self.whole_screen:
            index = monitor_of(client_rect(self._hwnd) or (0, 0, 10, 10)) if self._hwnd else 0
            self.area = monitors()[index]
            if self._control is None:
                self._begin(None, index)
            return
        hwnd = find_game()
        rect = client_rect(hwnd) if hwnd else None
        if hwnd is None or rect is None:
            if self._control is not None:
                self.log("game window gone")
                self._end_session()
            self.area, self.mode = None, "waiting"
            return
        if hwnd != self._hwnd:
            self._end_session()
            self._hwnd = hwnd
        self.area = rect
        if self._control is None:
            if hwnd in self._window_failed:
                self._begin(None, monitor_of(rect))
            else:
                try:
                    self._begin(hwnd, None)
                except Exception as error:  # noqa: BLE001 - for example a game running as administrator
                    self.log(f"window capture refused ({error}), using the whole monitor")
                    self._window_failed.add(hwnd)
        elif self.mode == "window":
            self._other_in_front = False
            if hwnd in self._good:
                if now - max(self._started, self._last_frame) > 15:
                    self.log("no new picture for 15 s, starting the window capture again")
                    self._end_session()
            elif now - self._started > 3 and now - self._last_bright > 3:
                self.log("window capture gives no picture, trying the whole monitor")
                self._window_failed.add(hwnd)
                self._tries[hwnd] = self._tries.get(hwnd, 0) + 1
                self._retry_at = now + min(120, 10 * 2 ** self._tries[hwnd])
                self._end_session()
        else:
            # the monitor also shows whatever lies over the game
            self._other_in_front = covered(hwnd, rect) or other_on_top(hwnd, rect)
            if now - max(self._started, self._last_frame) > 15:
                self.log("no new picture for 15 s, starting the monitor capture again")
                self._end_session()
                return
            if hwnd in self._tries and self._tries[hwnd] < 5 and now > self._retry_at and now - self._last_bright < 1 and not self._other_in_front:
                self.log("trying the window again")
                self._window_failed.discard(hwnd)
                self._end_session()

    def _begin(self, hwnd: int | None, monitor: int | None) -> None:
        from windows_capture import WindowsCapture

        session = WindowsCapture(
            **wishes(self.build, between(self.rate)),
            monitor_index=None if hwnd else (monitor or 0) + 1,
            window_hwnd=hwnd,
        )
        self.mode = "window" if hwnd else "monitor"
        self._started = self._last_frame = time.monotonic()
        self._last_bright = self._started
        self._let_go.clear()

        @session.event
        def on_frame_arrived(frame, control) -> None:  # noqa: ANN001
            self._frame(frame.frame_buffer, hwnd, monitor)
            if self.build < PACED:
                self._hold()

        @session.event
        def on_closed() -> None:
            self._control = None

        try:
            with self._lock:
                self._control = session.start_free_threaded()
        except Exception as error:  # noqa: BLE001
            if not OLDEST < self.build < PACED:
                raise
            # an older Windows that has less than its number says: a picture with a frame is better than none
            self.log(f"refused ({error}), asking for nothing but pictures")
            build, self.build = self.build, OLDEST
            try:
                return self._begin(hwnd, monitor)
            finally:
                self.build = build                   # the reason may have been another and be gone the next time
        self.log(f"capturing the {'game window' if hwnd else f'monitor {(monitor or 0) + 1}'}, picture area {self.area}")

    def _end_session(self) -> None:
        with self._lock:
            control, self._control = self._control, None
        self._let_go.set()
        if control is not None:
            try:
                control.stop()
            except Exception as error:  # noqa: BLE001
                self.log(f"capture stop: {error}")

    def _every(self, every: int) -> int:
        """What is read in every second of thirty pictures is read in each of fifteen: fewer pictures come, and as many of them
        as before carry it, until there are no more to be had."""
        return max(1, round(every * self.rate / FULL))

    def _hold(self) -> None:
        """An older Windows sends every picture the game draws, and each one is fetched from the graphics card before anybody
        knows whether it is wanted. There is room for one only: while it is held no other is made, and the next is a fresh one."""
        rest = self._last_frame + between(self.rate) / 1000 * 0.8 - time.monotonic()
        if rest > 0:
            self._let_go.wait(rest)                  # nobody has to wait for that when the capture ends

    def _frame(self, buffer: np.ndarray, hwnd: int | None, monitor: int | None) -> None:
        now = time.monotonic()
        # the library treats the interval as a hint; at 240 Hz it may still deliver more
        if now - self._last_frame < between(self.rate) / 1000 * 0.8 or self.area is None:
            return
        if hwnd is None and not self.whole_screen and self._other_in_front:
            self._last_frame = now
            return                                   # a video or a browser over the game is none of our business
        self._last_frame = now
        x, y, width, height = self.area
        if hwnd:
            # borderless: the frame is the picture. With a title bar the picture is the lower part.
            extra_w, extra_h = buffer.shape[1] - width, buffer.shape[0] - height
            area = (max(0, extra_w // 2), max(0, extra_h - max(0, extra_w // 2)), width, height)
        else:
            mx, my, _, _ = monitors()[monitor or 0]
            area = (x - mx, y - my, width, height)
        self._count += 1
        wanted = {name for name, every in self.paces().items() if every and (self._count - LATER.get(name, 0)) % self._every(every) == 0}
        if not wanted:
            self.frames += 1
            return
        shot = Shot(now, cut_regions(buffer, area, wanted))
        if any(int(r[::16, ::16].max()) > 24 for r in shot.regions.values()):
            self._last_bright = now
            if hwnd:
                self._good.add(hwnd)
        self.frames += 1
        self.on_shot(shot)
