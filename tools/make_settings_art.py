"""Developer tool: make the pictures and fonts of the settings window again, in assets/settings.

    python tools/make_settings_art.py pictures scroll with the program's own Python
    python tools/make_settings_art.py fonts           with any Python that has fontTools; after every change of a text

The pictures need a still of the game without the ID of the player (work/settings/build/source/stage.png, not in the repository).
The fonts need the full fonts, all under the SIL Open Font License: Noto Sans SC, Noto Serif SC, Ma Shan Zheng, Long Cang.
"""

from __future__ import annotations

import ast
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
TARGET = ROOT / "assets" / "settings"
STAGE = ROOT / "work" / "settings" / "build" / "source" / "stage.png"

# ---- pictures --------------------------------------------------------------------------------------

# what the game itself draws over the fight, on the picture of 1920x1080: the quiet ground has none of it
OWN = ((560, 0, 1320, 134), (1760, 10, 1920, 100), (10, 690, 430, 1060), (1360, 680, 1900, 1060), (780, 905, 1140, 1024), (1190, 930, 1290, 1050), (550, 995, 615, 1055),
       (1640, 150, 1920, 460), (1790, 505, 1920, 625), (0, 500, 480, 640))
WIDE, HIGH, SHOWN = 1240, 830, 697.5                    # the window, and how far down the picture of the game goes


def pictures() -> None:
    """For the dark look; the brush pictures are for both."""
    import os

    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    import cv2
    import numpy as np
    from PySide6.QtWidgets import QApplication

    sys.path.insert(0, str(ROOT / "tools"))
    import settings_ink

    from wwmhud.ui import ink

    def save(name: str, a: np.ndarray, quality: int = 0) -> None:
        data = cv2.imencode(Path(name).suffix, np.clip(a, 0, 255).astype(np.uint8), [cv2.IMWRITE_JPEG_QUALITY, quality] if quality else [cv2.IMWRITE_PNG_COMPRESSION, 9])[1]
        (TARGET / name).write_bytes(data.tobytes())
        print(f"{name}: {len(data) // 1024} KB")

    def clouds(w: int, h: int, cell: float, seed: int) -> np.ndarray:
        return sum(settings_ink.noise(w, h, cell / 2**i, seed + i) * 0.5**i for i in range(4)) / 1.875

    app = QApplication.instance() or QApplication([])  # noqa: F841 - painting needs it
    TARGET.mkdir(parents=True, exist_ok=True)
    # every brush picture, one cell each
    n, across = ink.CELL, ink.ACROSS
    sheet = np.zeros((n * -(-len(ink.PICTURES) // across), n * across), np.float32)
    for i, name in enumerate(ink.PICTURES):
        y, x = n * (i // across), n * (i % across)
        sheet[y : y + n, x : x + n] = cv2.resize(settings_ink.picture(name), (n, n), interpolation=cv2.INTER_AREA) * 255
    save("tiles.png", sheet)
    # the game as it is, for the moment in which an area is moved
    still = cv2.imdecode(np.frombuffer(STAGE.read_bytes(), np.uint8), cv2.IMREAD_COLOR)
    save("still.jpg", still, 84)
    # the same without the game's own signs, and drowned in ink towards the edges, where the settings stand
    mask = np.zeros(still.shape[:2], np.uint8)
    for x0, y0, x1, y1 in OWN:
        mask[y0:y1, x0:x1] = 255
    small = cv2.resize(mask, (480, 270), interpolation=cv2.INTER_NEAREST)
    plain = cv2.inpaint(cv2.resize(still, (480, 270), interpolation=cv2.INTER_AREA), cv2.dilate(small, np.ones((3, 3), np.uint8)), 5, cv2.INPAINT_TELEA)
    plain = cv2.GaussianBlur(cv2.resize(plain, (1920, 1080), interpolation=cv2.INTER_CUBIC), (0, 0), 5)
    share = cv2.GaussianBlur(mask.astype(np.float32) / 255, (0, 0), 7)[..., None]
    calm = still * (1 - share) + (plain + (settings_ink.noise(1920, 1080, 2.2, 5)[..., None] - 0.5) * 9) * share
    k = 1920 / WIDE
    w, h = 1920, round(HIGH * k)
    calm = np.concatenate([calm, cv2.GaussianBlur(calm[:: -1][: h - 1080], (0, 0), 40)]).astype(np.float32)
    y, x = np.mgrid[0:h, 0:w].astype(np.float32) / k
    u, v = np.abs(x - 620) / 408, np.abs(y - 345) / np.where(y < 345, 330, 326)
    far = (u**3.2 + v**3.2) ** (1 / 3.2)
    d = np.clip((far - 0.86 + (clouds(w, h, 230, 21) - 0.5) * 0.34 + (clouds(w, h, 26, 31) - 0.5) * 0.09) / 0.17, 0, 1)
    d = d * d * (3 - 2 * d)
    low = np.clip((y - SHOWN + 60) / 60, 0, 1)
    rim = np.exp(-(((d - 0.22) / 0.16) ** 2)) * 0.16    # the ink collects where the wash ended
    d = np.clip(d * (0.72 + 0.14 * clouds(w, h, 90, 41)) + rim + low * 0.5, 0, 0.9 + 0.06 * low)[..., None]
    save("ground.jpg", calm * 0.92 * (1 - d) + np.array(ink.NIGHT, np.float32) * d, 86)


# where the game stays in colour, on the picture of 1920x1080: from the boss's bar to under the skills, wide enough for all areas at
# 150 %, and clear of everything in the corners: the party list, the wheels of skills, the buttons at the top right
ALIVE = ((500, -60), (1410, -60), (1450, 120), (1560, 290), (1600, 450), (1575, 590), (1450, 668), (1372, 715), (1368, 870), (1318, 922), (1192, 938),
         (1180, 1010), (1120, 1058), (800, 1058), (672, 1012), (640, 972), (545, 930), (508, 850), (492, 740), (440, 672), (388, 610), (380, 500), (335, 430), (362, 290), (460, 120))


def scroll() -> None:
    """For the light look."""
    import cv2
    import numpy as np

    from wwmhud.ui.ink import noise, smooth
    from wwmhud.ui.scroll import GRAIN, SHEET

    def save(name: str, a: np.ndarray, quality: int) -> None:
        data = cv2.imencode(Path(name).suffix, np.clip(a, 0, 255).astype(np.uint8), [cv2.IMWRITE_JPEG_QUALITY, quality] if quality else [])[1]
        (TARGET / "scroll" / name).write_bytes(data.tobytes())
        print(f"{name}: {len(data) // 1024} KB")

    def blurred(a: np.ndarray, sigma: float) -> np.ndarray:
        """as if the picture went on with itself at every edge"""
        m = int(sigma * 4) + 1
        return cv2.GaussianBlur(np.pad(a, m, mode="wrap"), (0, 0), sigma)[m:-m, m:-m]

    def fibres(size: int, seed: int, count: int) -> np.ndarray:
        """the long hairs in handmade paper"""
        r, out = np.random.default_rng(seed), np.zeros((size, size), np.float32)
        for _ in range(count):
            x, y, a, n = r.uniform(0, size), r.uniform(0, size), r.uniform(0, np.pi), int(r.uniform(14, 60))
            bend, pts = r.normal(0, 0.05), []
            for _ in range(n):
                pts.append((x, y))
                x, y, a = x + 2.2 * np.cos(a), y + 2.2 * np.sin(a), a + bend + r.normal(0, 0.05)
            light = float(r.uniform(-1, 1))
            for dx in (-size, 0, size):
                for dy in (-size, 0, size):
                    cv2.polylines(out, [np.round((np.array(pts) + (dx, dy)) * 8).astype(np.int32)], False, light, 1, cv2.LINE_AA, 3)
        return blurred(out, 0.6) * 0.5

    def paper(size: int = 640, seed: int = 50) -> np.ndarray:
        r = np.random.default_rng(seed)
        fine, soft = blurred(r.standard_normal((size, size)).astype(np.float32), 0.8), blurred(r.standard_normal((size, size)).astype(np.float32), 3.0)
        return fine * 1.5 + soft / soft.std() * 0.8 + fibres(size, seed + 3, size * size // 5200) * 5

    def silk(tiles: tuple[int, int] = (4, 3), tile: tuple[int, int] = (112, 148), seed: int = 5, tone: float = 7.5) -> np.ndarray:
        """Damask: lozenges with a small four petalled flower, woven in the same colour and only shown by the way the threads lie."""
        (tw, th), w, h = tile, tile[0] * tiles[0], tile[1] * tiles[1]
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        u, v = np.abs((xx / tw) % 1 - 0.5) * 2, np.abs((yy / th) % 1 - 0.5) * 2
        d = np.minimum(u + v, 2 - u - v)                # 0 in the middle of every lozenge, 1 on the lines between
        flip = (u + v) > 1
        cu, cv = np.where(flip, 1 - u, u) * tw / 2, np.where(flip, 1 - v, v) * th / 2
        rad, ang = np.hypot(cu, cv), np.arctan2(cv, cu)
        petal = rad < 17 * (0.55 + 0.45 * np.abs(np.cos(2 * ang)))
        shape = blurred(((d > 0.93) | ((d > 0.76) & (d < 0.84)) | (petal & (rad > 4))).astype(np.float32), 0.9)
        r = np.random.default_rng(seed)
        warp, weft = r.standard_normal(w).astype(np.float32), r.standard_normal(h).astype(np.float32)
        turns = lambda n: 2 * np.pi * round(0.36 * n) / n  # noqa: E731 - whole waves, so that the tiles fit
        lie = (np.sin(xx * turns(w)) * (1 - shape) + np.sin(yy * turns(h)) * shape) * 2.2
        return (shape - 0.35) * tone + lie + warp[None, :] + weft[:, None] * 1.3

    def field(w: int, h: int) -> np.ndarray:
        """How far outside of the coloured part every spot is, in pixels of the 1920 picture; the edge runs like a wet brush."""
        big = np.zeros((1080 + 400, 1920 + 400), np.uint8)
        cv2.fillPoly(big, [np.array(ALIVE, np.int32) + 200], 255)
        big = (cv2.GaussianBlur(big, (0, 0), 22) > 127).astype(np.uint8)
        d = cv2.distanceTransform(1 - big, cv2.DIST_L2, 5) - cv2.distanceTransform(big, cv2.DIST_L2, 5)
        d = cv2.resize(d[200:-200, 200:-200], (w, h), interpolation=cv2.INTER_AREA).astype(np.float32)
        k = w / 1920
        return d + noise(h, w, 110 * k, 11, 2.2) * 13 + noise(h, w, 40 * k, 12, 3.5) * 11 + noise(h, w, 11 * k, 13, 5) * 8 + noise(h, w, 4 * k, 14, 3) * 4

    (TARGET / "scroll").mkdir(parents=True, exist_ok=True)
    w, h = 1920, 1080
    src = cv2.imdecode(np.frombuffer(STAGE.read_bytes(), np.uint8), cv2.IMREAD_COLOR).astype(np.float32)
    grey = src.mean(axis=2)
    # the game, a little lighter than it is so that it glows on the paper
    f = np.clip(((src / 255) ** 0.80 - 0.02) * 1.10, 0, 1)
    middle = f.mean(axis=2, keepdims=True)
    save("still.jpg", np.clip(middle + (f - middle) * 1.16, 0, 1) * 255, 84)
    # the same in ink: a line wherever something has an edge, a pale wash for the large dark shapes
    g = np.log1p(grey + 4)
    g = g - cv2.GaussianBlur(g, (0, 0), 34) * 0.75      # the dark corners get as much drawing as the lit middle
    g = cv2.bilateralFilter(g, 0, 0.22, 2.9)
    flow = cv2.GaussianBlur(g, (0, 0), 1.1) - cv2.GaussianBlur(g, (0, 0), 3.0)
    line = cv2.GaussianBlur(smooth(-flow, 0.018, 0.10), (0, 0), 0.75)
    line = np.clip(line * (1.0 + 0.45 * noise(h, w, 34, 14, 2)), 0, 1)              # the brush runs dry and is dipped again
    dark = cv2.GaussianBlur(grey, (0, 0), 9)
    dark = 1 - np.clip(dark / np.percentile(dark, 88), 0, 1) ** 0.6
    wash = np.clip(dark * (0.75 + 0.5 * noise(h, w, 120, 3, 1.6)), 0, 1)
    wash = np.floor(wash * 4 + 0.5 + 0.25 * noise(h, w, 12, 4, 2)) / 4 * 0.55 + wash * 0.45          # layers, as a brush leaves them
    wash = cv2.GaussianBlur(wash, (0, 0), 2.1)
    d = field(w, h)
    ink = wash * 0.72 * (1 - 0.60 * smooth(d, 20, 260)) + line * 0.82 * (1 - 0.38 * smooth(d, 60, 420))      # it pales towards the edge of the sheet
    ink = np.clip(ink * (1 + 0.10 * noise(h, w, 3, 9)), 0, 0.94)[..., None]
    save("ink.jpg", np.asarray(SHEET, np.float32) * (1 - ink) + np.array([62, 50, 40], np.float32) * ink, 80)           # a cool pine soot
    # 255 where the game is alive; and how late the colour gets to a place when it soaks in, from the fighters outwards
    d = field(960, 540)
    save("alive.png", (1 - smooth(d, -24, 20)) * 255, 0)
    yy, xx = np.mgrid[0:270, 0:480].astype(np.float32)
    away = np.hypot((xx - 240) / 240, (yy - 150) / 135 * 0.8)
    save("soak.png", np.clip(away / away.max() + noise(270, 480, 40, 21, 1.6) * 0.07 + noise(270, 480, 9, 22, 2) * 0.04, 0, 1) * 255, 0)
    save("paper.jpg", 128 + paper() * GRAIN, 82)
    save("silk.jpg", 128 + silk() * GRAIN, 86)


# ---- fonts -----------------------------------------------------------------------------------------

NOTO = Path("C:/Windows/Fonts")
MORE = ROOT / "work" / "concept" / "assets" / "fonts"
SOURCES = {"sans.ttf": (NOTO / "NotoSansSC-VF.ttf", 400), "sans-medium.ttf": (NOTO / "NotoSansSC-VF.ttf", 500), "sans-bold.ttf": (NOTO / "NotoSansSC-VF.ttf", 700),
           "serif.ttf": (NOTO / "NotoSerifSC-VF.ttf", 700), "brush.ttf": (MORE / "MaShanZheng-Regular.ttf", None), "written.ttf": (MORE / "LongCang-Regular.ttf", None)}
ALWAYS = "".join(map(chr, range(32, 127))) + "·×…—–“”‘’、，。；：！？（）「」《》【】％＋－／～°→←↑↓"


def texts(path: Path) -> set[str]:
    """Every string of a module that is not one of its explanations."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    notes = {id(n.body[0].value) for n in ast.walk(tree) if isinstance(n, (ast.Module, ast.ClassDef, ast.FunctionDef)) and n.body and isinstance(n.body[0], ast.Expr)}
    return {n.value for n in ast.walk(tree) if isinstance(n, ast.Constant) and isinstance(n.value, str) and id(n) not in notes}


def named(path: Path) -> dict[str, ast.expr]:
    """What a module calls by a name."""
    return {n.targets[0].id: n.value for n in ast.parse(path.read_text(encoding="utf-8")).body if isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Name)}


def headings(tell: ast.expr) -> set[str]:
    """Of all explanations, which are written with the brush."""
    return {ast.literal_eval(v)[0] for k, v in zip(tell.keys, tell.values) if k is not None}


def needed() -> dict[str, str]:
    """All signs each font has to have. The words of the status line and of the notes come from app.py."""
    folder, program = ROOT / "wwmhud" / "ui", ROOT / "wwmhud" / "app.py"
    own = texts(folder / "window.py") | texts(folder / "battlefield.py") | texts(folder / "scroll.py")
    all_ = own | texts(program) | texts(ROOT / "wwmhud" / "__init__.py")
    signs = lambda s: "".join(sorted({c for one in s for c in one if c.isprintable()} | set(ALWAYS)))  # noqa: E731
    window, light = named(folder / "window.py"), named(folder / "scroll.py")
    short = signs({s for s in own if len(s) <= 24})     # headings and labels; the long explanations are only ever set in the plain one
    return {"sans.ttf": signs(all_), "sans-medium.ttf": signs({s for s in all_ if len(s) <= 24} | texts(program)), "sans-bold.ttf": short, "serif.ttf": short, "brush.ttf": signs(headings(window["TELL"]) | {ast.literal_eval(window["NAME"]), ast.literal_eval(light["CUT"])}), "written.ttf": ast.literal_eval(light["BRUSHED"])}


def fonts() -> None:
    from fontTools import subset
    from fontTools.ttLib import TTFont
    from fontTools.varLib import instancer

    sys.path.insert(0, str(ROOT / "wwmhud" / "ui"))
    names = {n.targets[0].id: n.value for n in ast.parse((ROOT / "wwmhud" / "ui" / "ink.py").read_text(encoding="utf-8")).body if isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Name)}
    line = next(n for n in ast.parse((ROOT / "wwmhud" / "ui" / "ink.py").read_text(encoding="utf-8")).body if isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Tuple) and n.targets[0].elts[0].id == "SANS")
    family = dict(zip((t.id for t in line.targets[0].elts), ast.literal_eval(line.value)))
    called = {v.value: family[k.id] for k, v in zip(names["FONTS"].keys, names["FONTS"].values)}
    wanted, notices = needed(), []
    TARGET.mkdir(parents=True, exist_ok=True)
    for file, (source, weight) in SOURCES.items():
        full = TTFont(source)
        have = set(full.getBestCmap())
        missing = [c for c in wanted[file] if ord(c) not in have and c not in ALWAYS]
        assert not missing, f"{source.name} has no {''.join(missing)}"
        notices.append(f"{file}: from {full['name'].getDebugName(1)}. {full['name'].getDebugName(0)}")
        options = subset.Options(layout_features=["kern"], hinting=False, name_IDs=[0, 1, 2, 3, 4, 5, 6, 13, 14], notdef_outline=True, drop_tables=["DSIG", "vhea", "vmtx", "BASE", "STAT"] if weight is None else ["DSIG", "vhea", "vmtx", "BASE"])
        one = subset.Subsetter(options)
        one.populate(text=wanted[file])
        one.subset(full)
        if weight is not None:
            full = instancer.instantiateVariableFont(full, {"wght": weight})
        full["OS/2"].usWeightClass, full["OS/2"].fsSelection, full["head"].macStyle = 400, 0x40, 0      # every file is a family of its own
        for record in list(full["name"].names):
            new = {1: called[file], 2: "Regular", 3: f"{called[file]} subset", 4: called[file], 6: called[file].replace(" ", "")}.get(record.nameID)
            if record.nameID in (16, 17, 21, 22, 25) or (new and record.platformID != 3):
                full["name"].names.remove(record)
            elif new:
                record.string = new
        full.save(TARGET / file)
        print(f"{file}: {len(wanted[file])} signs, {(TARGET / file).stat().st_size // 1024} KB")
    licence = (TARGET / "OFL.txt").read_text(encoding="utf-8")
    licence = licence[licence.index("This Font Software is licensed") :]
    (TARGET / "OFL.txt").write_text("The fonts in this folder are subsets under other names of these:\n\n" + "\n".join(notices) + "\n\n" + licence, encoding="utf-8", newline="\n")


if __name__ == "__main__":
    for what in sys.argv[1:] or ["pictures"]:
        {"pictures": pictures, "scroll": scroll, "fonts": fonts}[what]()
