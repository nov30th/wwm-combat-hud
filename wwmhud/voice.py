"""Short spoken calls and two tones. Every phrase is a ready WAV file, so nothing is synthesised in a fight."""

from __future__ import annotations

import subprocess
import threading
import time
import wave
import winsound
from collections import deque
from pathlib import Path
from typing import Callable

import numpy as np

# Lower number wins. Anything not listed is a boss call.
_RANK = {"#beep": 0, "点你了": 4, "进圈": 1, "钻镜子": 1, "跳": 1, "收伞": 2, "丢伞": 2, "气竭": 2, "全体点名": 3, "快气竭了": 5, "补伞": 6, "#low": 7}
# How long a call may wait for its turn. 点你了 lets a boss call finish first: that is the one saying where to go.
_PATIENCE = {"点你了": 1.8}
FIXED = ["点你了", "全体点名", "队友点名", "补伞", "收伞", "丢伞", "气竭", "快气竭了", *(f"{n}号点名" for n in range(1, 11)),
         "卸势", "治疗", "远离", "集合", "躲开", "打断", "快打", "跳", "转火"]


def file_name(phrase: str) -> str:
    return "tone_" + phrase[1:] + ".wav" if phrase.startswith("#") else "say_" + "".join(f"{ord(c):x}" for c in phrase) + ".wav"


def write_tone(path: Path, notes: list[tuple[float, float]], volume: float = 0.35) -> None:
    rate = 44100
    parts = []
    for frequency, seconds in notes:
        n = int(rate * seconds)
        envelope = np.minimum(1, np.minimum(np.arange(n), n - np.arange(n)) / (rate * 0.008))
        parts.append(np.sin(2 * np.pi * frequency * np.arange(n) / rate) * envelope)
    data = (np.concatenate(parts) * volume * 32767).astype("<i2")
    with wave.open(str(path), "wb") as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(rate)
        f.writeframes(data.tobytes())


def synthesise(phrases: list[str], folder: Path, rate: int = 3) -> int:
    """Create missing phrases with the Chinese voice that ships with Windows. Returns how many exist afterwards."""
    folder.mkdir(parents=True, exist_ok=True)
    if not (folder / file_name("#beep")).exists():
        write_tone(folder / file_name("#beep"), [(1320, 0.09)])
        write_tone(folder / file_name("#low"), [(620, 0.10), (440, 0.14)], 0.28)
    missing = [p for p in dict.fromkeys(phrases) if p and not p.startswith("#") and not (folder / file_name(p)).exists()]
    if missing:
        lines = [
            "[Console]::InputEncoding=[Text.Encoding]::UTF8",
            "Add-Type -AssemblyName System.Speech",
            "$s=New-Object System.Speech.Synthesis.SpeechSynthesizer",
            "$v=$s.GetInstalledVoices()|?{$_.VoiceInfo.Culture.Name -eq 'zh-CN'}|select -First 1",
            "if(-not $v){exit 3}",
            f"$s.SelectVoice($v.VoiceInfo.Name);$s.Rate={rate};$s.Volume=100",
        ]
        for p in missing:
            text = "".join(f"[char]0x{ord(c):x}+" for c in p).rstrip("+")
            lines.append(f"$s.SetOutputToWaveFile('{folder / file_name(p)}');$s.Speak([string]({text}))")
        lines.append("$s.Dispose()")
        subprocess.run(
            ["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", ";".join(lines)],
            creationflags=subprocess.CREATE_NO_WINDOW, timeout=120, check=False, capture_output=True,
        )
    return sum((folder / file_name(p)).exists() for p in phrases)


class Voice:
    """Plays one sound at a time. More important calls cut in; late ones are dropped."""

    def __init__(self, folders: list[Path], enabled: bool = True, log: Callable[[str], None] | None = None):
        self.folders = folders
        self.enabled = enabled
        self.log = log
        self._queue: deque[tuple[float, str]] = deque()
        self._wake = threading.Event()
        self._until, self._rank = 0.0, 99
        self._started, self._playing = 0.0, None
        threading.Thread(target=self._run, name="voice", daemon=True).start()

    def _find(self, phrase: str) -> Path | None:
        return next((f / file_name(phrase) for f in self.folders if (f / file_name(phrase)).exists()), None)

    def say(self, phrase: str) -> None:
        if self.enabled:
            self._queue.append((time.monotonic(), phrase))
            self._wake.set()

    def _run(self) -> None:
        while True:
            try:
                self._step()
            except Exception as error:  # noqa: BLE001 - one bad sound must not silence the rest of the evening
                if self.log is not None:
                    self.log(f"sound error: {type(error).__name__}: {error}")
                time.sleep(0.05)

    def _step(self) -> None:
        self._wake.wait(0.1)
        self._wake.clear()
        now = time.monotonic()
        waiting = list(self._queue)                  # the window thread may add to the queue at any moment
        for late in [q for q in waiting if now - q[0] > _PATIENCE.get(q[1], 0.8)]:
            self._queue.remove(late)
            waiting.remove(late)
        if not waiting:
            return
        best = min(waiting, key=lambda q: _RANK.get(q[1], 4))
        rank = _RANK.get(best[1], 4)
        if now < self._until and rank >= self._rank:
            self._wake.set()
            time.sleep(0.03)
            return
        if now < self._until and now - self._started < 0.3 and best[1].startswith("#") and self._playing is not None:
            self._queue.append(self._playing)        # a beep cut it off before it could be understood: again after it
        self._queue.remove(best)
        path = self._find(best[1])
        if path is None:
            return
        with wave.open(str(path)) as f:
            length = f.getnframes() / f.getframerate()
        self._until, self._rank, self._started, self._playing = now + length, rank, now, best
        winsound.PlaySound(str(path), winsound.SND_FILENAME | winsound.SND_ASYNC | winsound.SND_NODEFAULT)
