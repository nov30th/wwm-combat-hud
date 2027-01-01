"""Is there a newer version? The page on which the versions are put up is asked once after the start. Nothing is sent with the
question but the name of the program, and nothing is ever downloaded: the player opens the page himself."""

from __future__ import annotations

import re
import urllib.request

PAGE = "https://github.com/nov30th/wwm-combat-hud/releases/latest"


def numbers(version: str) -> tuple[int, ...]:
    """0.10.0 is newer than 0.9.1."""
    return tuple(int(n) for n in re.findall(r"\d+", version)[:3])


def newest(seconds: float = 8.0) -> str | None:
    """The version that page sends its visitors to, .../releases/tag/v0.4.0. None when it names none; without a network it
    raises an OSError."""
    request = urllib.request.Request(PAGE, method="HEAD", headers={"User-Agent": "wwm-hud"})
    with urllib.request.urlopen(request, timeout=seconds) as answer:
        found = re.search(r"/releases/tag/v?(\d+(?:\.\d+)+)$", answer.url)
    return found[1] if found else None
