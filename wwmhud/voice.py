"""Short spoken calls, and tones that say how bad it is before the first word. Everything is a ready WAV file, so nothing is
made in a fight. Files of the player's own come first."""

from __future__ import annotations

import hashlib
import io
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
_RANK = {"#beep": 0, "点你了": 4, "进圈": 1, "钻镜子": 1, "跳": 1, "收伞": 2, "丢伞": 2, "放奶圈": 1, "再按一次": 1, "准备抬血": 1, "抬血": 1, "换扇子": 2, "气竭": 2, "全体点名": 3, "快气竭了": 5, "先留奶圈": 5, "补伞": 6, "#low": 7,
         "一": 0, "二": 3, "三": 3, "#tick": 3}
# How long a call may wait for its turn. 点你了 lets a boss call finish first: that is the one saying where to go.
# A number of the countdown that has to wait is wrong by then.
_PATIENCE = {"点你了": 1.8, "先留奶圈": 2.5, "二": 0.15, "三": 0.15, "#tick": 0.15}
FIXED = ["点你了", "全体点名", "队友点名", "补伞", "收伞", "丢伞", "气竭", "快气竭了", *(f"{n}号点名" for n in range(1, 11)),
         "卸势", "治疗", "远离", "分散", "集合", "躲开", "打断", "快打", "跳", "转火", "救队友",
         "一号地", "二号地", "三号地", "四号地", "五号地", "六号地", "原地再卸", "先留奶圈", "放奶圈", "再按一次", "准备抬血", "抬血", "换扇子", "去补灯", "灯快灭了", "弹琴破盾", "一", "二", "三"]
COUNT = ("一", "二", "三")

# How long each tone stands alone before the words begin; its end goes on under them.
TONES = {"notice": 0.12, "danger": 0.15, "mark": 0.20, "deadly": 0.30}
LEVELS = {"点你了": "mark", "全体点名": "mark", **dict.fromkeys(("卸势", "躲开", "跳", "放奶圈", "再按一次", "准备抬血", "抬血"), "danger"),
          **dict.fromkeys(("气竭", "丢伞", "收伞", "快气竭了", "先留奶圈", "换扇子", "远离", "集合", "打断", "快打", "转火", "治疗"), "notice")}
# What a file of the player's own has to be called to be played instead; for spoken calls it is the call itself.
OWN_NAMES = {"#deadly": "致命", "#danger": "危险", "#mark": "点名", "#notice": "提示", "#beep": "嘀", "#tick": "滴答", "#low": "残血"}
OWN_KINDS = (".wav", ".ogg", ".mp3", ".m4a", ".wma", ".flac")
OWN_HELP = """想换成自己的音效，把文件放进这个文件夹，重开程序就生效。wav、ogg、mp3、m4a、wma、flac 都行。
文件名照下面写（后缀不用管），没放的就用自带的。

警告音（放在口令前面的那一声）：
  致命　　躲不掉就团灭的
  危险　　要卸势、躲、跳的
  点名　　点到你了
  提示　　其他要做的事

倒数和短音：
  三、二、一　　已知招的最后三秒
  滴答、嘀　　　报「几号地」的招用短音倒数；没收录的招最后一秒嘀一声
  残血　　　　　多人残血

任何一句口令也能换，文件名就是那句话，例如 卸势、点你了、放奶圈。
"""


def file_name(phrase: str) -> str:
    return "tone_" + phrase[1:] + ".wav" if phrase.startswith("#") else "say_" + "".join(f"{ord(c):x}" for c in phrase) + ".wav"


def samples(path: Path, rate: int = 22050) -> np.ndarray:
    """Any sound file as one channel, -1..1."""
    try:
        with wave.open(str(path)) as f:
            width, channels, own_rate, raw = f.getsampwidth(), f.getnchannels(), f.getframerate(), f.readframes(f.getnframes())
    except (wave.Error, EOFError):
        width, (channels, own_rate, raw) = 2, _decode(path)
    if width == 3:
        raw = b"".join(b"\0" + raw[i : i + 3] for i in range(0, len(raw) - 2, 3))
    x = (np.frombuffer(raw, np.uint8).astype(np.float64) - 128) / 128 if width == 1 else np.frombuffer(raw, "<i2").astype(np.float64) / 2**15 if width == 2 else np.frombuffer(raw, "<i4").astype(np.float64) / 2**31
    x = x[: len(x) // channels * channels].reshape(-1, channels).mean(axis=1)
    return x if own_rate == rate else np.interp(np.arange(int(len(x) * rate / own_rate)) / rate, np.arange(len(x)) / own_rate, x)


def _decode(path: Path) -> tuple[int, int, bytes]:
    """Whatever Windows itself can play. From memory, because by name it does not find files with Chinese ones."""
    import cv2

    wanted = [cv2.CAP_PROP_AUDIO_STREAM, 0, cv2.CAP_PROP_VIDEO_STREAM, -1, cv2.CAP_PROP_AUDIO_DATA_DEPTH, cv2.CV_16S]
    sound, parts = cv2.VideoCapture(io.BytesIO(path.read_bytes()), cv2.CAP_MSMF, wanted), []
    channels, rate, first = (int(sound.get(p)) for p in (cv2.CAP_PROP_AUDIO_TOTAL_CHANNELS, cv2.CAP_PROP_AUDIO_SAMPLES_PER_SECOND, cv2.CAP_PROP_AUDIO_BASE_INDEX))
    while sound.grab():
        parts.append(np.vstack([sound.retrieve(None, first + c)[1] for c in range(channels)]))
    if not parts:
        raise ValueError("not a sound file")
    return channels, rate, np.hstack(parts).T.astype("<i2").tobytes()


def _write(out: Path, whole: np.ndarray, rate: int) -> None:
    whole = whole * min(1.0, 0.97 / (np.abs(whole).max(initial=0) + 1e-9))
    part = out.with_suffix(".part")
    with wave.open(str(part), "wb") as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(rate)
        f.writeframes((whole * 32767).round().astype("<i2").tobytes())
    for wait in (0.02, 0.05, 0.1, 0.2, 0.0):
        try:
            part.replace(out)
            return
        except PermissionError:                      # a virus scanner looks at every new file for a moment
            if not wait:
                raise
            time.sleep(wait)


def mix(tone: Path, words: Path, lead: float, out: Path, rate: int = 22050) -> None:
    """The tone, and the words into its end."""
    a, b = samples(tone, rate), samples(words, rate)
    a = a[: int((lead + 1.0) * rate)]
    start = min(int(lead * rate), len(a))
    whole = np.zeros(max(len(a), start + len(b)))
    fade = np.clip((np.arange(len(a)) - start) / (0.05 * rate), 0, 1)
    whole[: len(a)] = a * (1 - 0.72 * fade) * np.clip((len(a) - np.arange(len(a))) / (0.02 * rate), 0, 1)
    whole[start : start + len(b)] += b
    _write(out, whole, rate)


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

    def __init__(self, folders: list[Path], enabled: bool = True, log: Callable[[str], None] | None = None, own: Path | None = None):
        self.folders, self.own = folders, own
        self.tones = True                            # play the calls with their warning tone
        self._mixed: dict[str, Path] = {}            # calls with their tone
        self._mine: dict[str, Path] = {}             # sounds of the player's own, ready to play
        self._preparing = threading.Lock()
        self.enabled = enabled
        self.log = log
        self._queue: deque[tuple[float, str]] = deque()
        self._wake = threading.Event()
        self._until, self._rank = 0.0, 99
        self._started, self._playing = 0.0, None
        threading.Thread(target=self._run, name="voice", daemon=True).start()

    def _plain(self, phrase: str) -> Path | None:
        return self._mine.get(phrase) or next((f / file_name(phrase) for f in self.folders if (f / file_name(phrase)).exists()), None)

    def _find(self, phrase: str) -> Path | None:
        return self._mixed[phrase] if self.tones and phrase in self._mixed else self._plain(phrase)

    def prepare(self, levels: dict[str, str], store: Path) -> None:
        """Puts the tones and the calls together, at the start and when the server is changed. What was made before is used again."""
        with self._preparing:
            self._prepare(levels, store)

    def _prepare(self, levels: dict[str, str], store: Path) -> None:
        store.mkdir(parents=True, exist_ok=True)
        wanted = set()

        def keep(where: dict[str, Path], phrase: str, mark: bytes, make: Callable[[Path], None]) -> None:
            try:
                out = store / f"{hashlib.md5(mark).hexdigest()[:12]}.wav"
                if not out.exists():
                    make(out)
                wanted.add(out.name)
                where[phrase] = out
            except Exception as error:  # noqa: BLE001 - a file nobody can read must not cost the other sounds
                if self.log is not None:
                    self.log(f"sound {phrase}: {type(error).__name__}: {error}")

        if self.own is not None:
            self.own.mkdir(parents=True, exist_ok=True)
            (self.own / "说明.txt").write_text(OWN_HELP, encoding="utf-8")
            names = {v: k for k, v in OWN_NAMES.items()}
            for f in sorted(self.own.iterdir()):
                if f.suffix.lower() in OWN_KINDS:
                    keep(self._mine, names.get(f.stem, f.stem), f.read_bytes(), lambda out, f=f: _write(out, samples(f, 44100)[: 3 * 44100], 44100))
        for phrase, level in {**levels, **LEVELS}.items():
            tone, words, own = self._plain("#" + level), self._plain(phrase), "#" + level in self._mine
            if tone is not None and words is not None:
                lead, rate = 0.45 if own else TONES[level], 44100 if own or phrase in self._mine else 22050
                keep(self._mixed, phrase, tone.read_bytes() + words.read_bytes() + f"{lead} {rate}".encode(), lambda out, a=(tone, words, lead), r=rate: mix(*a, out, r))
        for old in store.glob("*.wav"):
            if old.name not in wanted:
                old.unlink(missing_ok=True)

    def listen(self, phrase: str) -> None:
        """Plays it at once, whatever else is going on and even while the calls are off: the player has asked to hear it."""
        path = self._plain(phrase)
        if path is not None:
            winsound.PlaySound(str(path), winsound.SND_FILENAME | winsound.SND_ASYNC | winsound.SND_NODEFAULT)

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
        if now < self._until and now - self._started < 0.3 and rank == 0 and self._playing is not None and self._playing[1] not in COUNT:
            self._queue.append(self._playing)        # a beep cut it off before it could be understood: again after it
        self._queue.remove(best)
        path = self._find(best[1])
        if path is None:
            return
        with wave.open(str(path)) as f:
            length = f.getnframes() / f.getframerate()
        self._until, self._rank, self._started, self._playing = now + length, rank, now, best
        winsound.PlaySound(str(path), winsound.SND_FILENAME | winsound.SND_ASYNC | winsound.SND_NODEFAULT)
