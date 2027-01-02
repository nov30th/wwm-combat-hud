"""Developer tool: the pictures on the tiles of the settings window. Painted with QPainter as an ink density (0..255) on a 120-unit
square whose centre is the tile's centre, then broken up by paper grain. make_settings_art.py puts them all into one file."""
from __future__ import annotations
import math
from functools import lru_cache
import cv2, numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QImage, QPainter, QPainterPath, QPen, QPolygonF

UNIT = 6                                 # pixels for one unit while painting
N = 120 * UNIT
NOPEN, NOBRUSH = Qt.PenStyle.NoPen, Qt.BrushStyle.NoBrush


@lru_cache(maxsize=32)
def noise(w: int, h: int, cell: float, seed: int) -> np.ndarray:
    r = np.random.default_rng(seed).random((max(2, int(h / cell) + 3), max(2, int(w / cell) + 3)), np.float32)
    a = cv2.resize(r, (w, h), interpolation=cv2.INTER_CUBIC)
    return (a - a.min()) / (a.max() - a.min())


def curve(points, steps=26):
    """Catmull-Rom through the points; a third value is the width there."""
    p = [points[0], *points, points[-1]]; out = []
    for a, b, c, d in zip(p, p[1:], p[2:], p[3:]):
        for i in range(steps):
            t = i / steps
            out.append([0.5 * (2 * b[k] + (c[k] - a[k]) * t + (2 * a[k] - 5 * b[k] + 4 * c[k] - d[k]) * t * t + (3 * b[k] - a[k] - 3 * c[k] + d[k]) * t ** 3) for k in range(3)])
    return out + [list(points[-1])]


class Ink:
    def __init__(self):
        self.q = QImage(N, N, QImage.Format.Format_Grayscale8); self.q.fill(0)
        self.p = QPainter(self.q); self.p.setRenderHint(QPainter.RenderHint.Antialiasing); self.p.scale(UNIT, UNIT)

    def stroke(self, *points, full=255, dry=1.0):
        """A stroke of changing width (x, y, width). It runs dry towards its end: `dry` is how much ink is left there."""
        line = curve(points); self.p.setPen(NOPEN)
        for i, (a, b) in enumerate(zip(line, line[1:])):
            v = int(full * (1 - (1 - dry) * max(0.0, i / len(line) - 0.25) / 0.75)); self.p.setBrush(QColor(v, v, v))
            dx, dy = b[0] - a[0], b[1] - a[1]; n = math.hypot(dx, dy) or 1; nx, ny = -dy / n, dx / n
            self.p.drawEllipse(QPointF(a[0], a[1]), max(.1, a[2] / 2), max(.1, a[2] / 2))
            self.p.drawPolygon(QPolygonF([QPointF(a[0] + nx * a[2] / 2, a[1] + ny * a[2] / 2), QPointF(b[0] + nx * b[2] / 2, b[1] + ny * b[2] / 2), QPointF(b[0] - nx * b[2] / 2, b[1] - ny * b[2] / 2), QPointF(a[0] - nx * a[2] / 2, a[1] - ny * a[2] / 2)]))
        return self

    def shape(self, *points, v=255, sharp=False):
        path = QPainterPath(QPointF(*points[0][:2]))
        if sharp:
            for q in points[1:]: path.lineTo(QPointF(*q))
        else:
            loop = [(x, y, 0) for x, y in points]; loop = [loop[-1], *loop, loop[0], loop[1]]
            line = []
            for a, b, c, d in zip(loop, loop[1:], loop[2:], loop[3:]): line += [[0.5 * (2 * b[k] + (c[k] - a[k]) * t + (2 * a[k] - 5 * b[k] + 4 * c[k] - d[k]) * t * t + (3 * b[k] - a[k] - 3 * c[k] + d[k]) * t ** 3) for k in (0, 1)] for t in (0, .2, .4, .6, .8)]
            path = QPainterPath(QPointF(*line[0]))
            for q in line[1:]: path.lineTo(QPointF(*q))
        path.closeSubpath(); self.p.setPen(NOPEN); self.p.setBrush(QColor(v, v, v)); self.p.drawPath(path); return self

    def dot(self, x, y, rx, ry=None, v=255):
        self.p.setPen(NOPEN); self.p.setBrush(QColor(v, v, v)); self.p.drawEllipse(QPointF(x, y), rx, ry or rx); return self

    def arc(self, cx, cy, rx, ry, a0, a1, w0, w1, dry=1.0, mid=None, full=255):
        """Part of an ellipse, degrees clockwise from the right, with a swelling width."""
        k = 9; pts = []
        for i in range(k):
            t = i / (k - 1); a = math.radians(a0 + (a1 - a0) * t); m = mid if mid is not None else max(w0, w1)
            w = (w0 + (m - w0) * t * 2) if t < .5 else (m + (w1 - m) * (t * 2 - 1))
            pts.append((cx + rx * math.cos(a), cy + ry * math.sin(a), w))
        return self.stroke(*pts, dry=dry, full=full)

    def done(self, seed=1) -> np.ndarray:
        """Opacity 0..1: the edge is eaten by the paper, thin ink falls apart into grain."""
        self.p.end(); a = np.frombuffer(self.q.constBits(), np.uint8).reshape(N, self.q.bytesPerLine())[:, :N].astype(np.float32) / 255
        wx, wy = (noise(N, N, 13, seed + 3) - .5) * 10, (noise(N, N, 13, seed + 4) - .5) * 10
        y, x = np.mgrid[0:N, 0:N].astype(np.float32); a = cv2.remap(a, x + wx, y + wy, cv2.INTER_LINEAR)
        a = cv2.GaussianBlur(a, (0, 0), 1.6)
        grain = .62 * noise(N, N, 4.2, seed) + .38 * noise(N, N, 15, seed + 1); grain = np.clip((grain - .2) / .6, 0, 1)
        return np.clip((a - (.16 + .62 * grain)) * 7 + .5, 0, 1)


def person(k: Ink, x, y, s, v=255, hem=1.0):
    """A swordsman in a robe, seen from behind: hair knot, shoulders, wide sleeves, a falling hem. (x, y) is his middle."""
    f = lambda *pts: [(x + a * s, y + b * s) for a, b in pts]
    k.shape(*f((-3.4, -13), (3.4, -13), (8.6, -9), (11.4, 4), (8.2, 5.4), (6.2, -1), (6.4, 8), (9.6 * hem, 21), (3, 19.4), (0, 21.6), (-4, 19.6), (-9 * hem, 21), (-6.2, 8), (-6.2, -1), (-8.2, 5.4), (-11.4, 4), (-8.6, -9)), v=v)
    k.dot(x, y - 18.6 * s, 4.5 * s, 5.2 * s, v); k.dot(x + .4 * s, y - 25.2 * s, 2.3 * s, 2.2 * s, v)
    if v > 200: k.stroke((x - 5.6 * s, y + 1.2 * s, 1.1 * s), (x, y + 2.2 * s, 1.5 * s), (x + 5.8 * s, y + 1 * s, 1 * s), full=0)


# ---- one function for one picture --------------------------------------------------------------------

def overlay(k):
    person(k, 60, 61, .98)
    k.stroke((45, 25, 3), (60, 24, 5.4), (76, 25, 2.2), dry=.75)                          # over the head: the call
    for i, w in enumerate((13, 11, 8)): k.stroke((24 + i * 1.5, 53 + i * 7.5, 3.4), (24 + i * 1.5 + w, 53 + i * 7.5, 2.2), dry=.7)
    for i, w in enumerate((15, 11, 7)): k.stroke((83, 53 + i * 7.5, 3.6), (83 + w, 52.6 + i * 7.5, 2), dry=.6)
    for x, r in ((46, 3.4), (55, 4.6), (65, 4.6), (74, 3.4)): k.shape((x, 93 - r), (x + r, 93), (x, 93 + r), (x - r, 93), sharp=True)

def call(k):
    k.shape((56, 31), (47, 26.5), (36, 29), (29, 39), (27, 54), (30, 70), (34, 84), (39, 78), (39.5, 66), (43, 60), (42, 52), (47, 45), (50, 37))      # hair, falling to the nape
    k.dot(33, 27, 6.2, 5.2); k.stroke((29, 34, .8), (36, 32.5, 1.8), (41, 28, .8), full=0); k.stroke((34, 44, .6), (31.5, 58, 1.5), (34.5, 74, .6), full=0)
    k.stroke((55, 31, 2.6), (59, 38, 2.4), (59.5, 43.5, 2), (63.5, 50, 2.6), (68, 55.5, 3.4), (64, 58, 2.6), (61.5, 58.6, 1.6), (64.5, 62.4, 3.4), (60, 64, 2.4), (53, 66, 1))   # brow, nose, upper lip
    k.stroke((53, 70, 1), (58, 74, 2.4), (62, 75.4, 3.4), (59, 79, 2), (60, 84, 3), (55, 89, 3.4), (47, 86.5, 2.4), (42, 80, .9))                               # lower lip, chin, jaw
    k.stroke((49.5, 44.5, 1), (54, 42, 2.8), (58, 43.4, 1)); k.stroke((51, 49.5, .8), (55.5, 50.5, 2), (58.5, 49, .8))
    k.stroke((46, 88, 2), (45.5, 94, 2.4), (47, 99, .9), dry=.5); k.stroke((34, 84, 2.4), (33, 90, 2), (30, 94, .8), dry=.5)
    k.stroke((71, 65, 2), (81, 56, 4.6), (91, 50, 1), dry=.5); k.stroke((72, 71, 2.6), (85, 70, 5.4), (101, 69, 1), dry=.45); k.stroke((70, 78, 2), (79, 84, 4.4), (87, 87, 1), dry=.5)

def bell(k):
    k.arc(60, 30, 6, 5.4, 150, 390, 2.4, 2.4)
    k.shape((52, 36), (60, 34), (68, 36), (73, 46), (75, 62), (81, 75), (60, 79), (39, 75), (45, 62), (47, 46))
    k.stroke((48, 47, 1), (60, 49, 1.7), (72, 47, 1), full=0); k.stroke((44.5, 64, 1), (60, 67, 1.9), (75.5, 64, 1), full=0)
    for x in (53, 60, 67): k.dot(x, 56.5, 1.5, 1.5, 0)
    k.dot(60, 85, 4.4, 4)
    k.arc(60, 58, 31, 31, 148, 214, 1, 1, .6, 4.2); k.arc(60, 58, 31, 31, -34, 32, 1, 1, .6, 4.2)

def falling(k):
    k.stroke((38, 34, 7.5), (39, 46, 6), (37.5, 62, 1), dry=.35); k.stroke((59, 24, 9.5), (60.5, 42, 8), (58.5, 68, 1.2), dry=.35); k.stroke((79, 36, 8), (79.5, 56, 7), (76.5, 82, 1.4), dry=.45)
    k.arc(62, 86, 25, 6.5, 200, 520, 1, 1.2, .55, 3.8)
    k.stroke((70, 78, 2), (66, 73, .8)); k.stroke((82, 79, 2), (86, 74.5, .8))

def veil(k):
    k.stroke((23, 60, 1.5), (42, 44, 5.4), (62, 41, 6.4), (82, 48, 4.6), (96, 59, 1.4))
    k.stroke((27, 62, 1.2), (44, 74, 2.6), (62, 77, 3), (82, 70, 2), (93, 61, 1), dry=.8)
    k.dot(59, 58.5, 11, 12); k.dot(63, 54, 2.8, 2.8, 0)
    k.stroke((41, 38, 2.4), (34, 31, .9)); k.stroke((57, 34, 2.6), (54, 26, .9)); k.stroke((74, 36, 2.4), (77, 28, .9))
    for i, x in enumerate((60, 69, 78)):                                              # gauze that hangs before it
        k.stroke((x + 5, 39 + abs(i - 1) * 2, 5), (x + 1, 62, 5.4), (x + 3, 88 - abs(i - 1) * 4, 3), full=0); k.stroke((x + 5, 38 + abs(i - 1) * 2, 1.2), (x + 1, 62, 2), (x + 3, 92 - abs(i - 1) * 5, .9), dry=.6)

def screen(k):
    for sx in (-1, 1):
        for sy in (-1, 1): k.stroke((60 + sx * 31, 60 + sy * 12, 1.2), (60 + sx * 31.5, 60 + sy * 22, 3.6), (60 + sx * 30, 60 + sy * 23.5, 3.8), (60 + sx * 18, 60 + sy * 24, 1.2), dry=.7)
    k.shape((34, 74), (45, 57), (50, 61), (60, 45), (69, 59), (74, 55), (87, 74), (60, 72), sharp=True)
    k.stroke((60, 46, .8), (57, 56, 2), (60, 66, 1.2), full=0); k.stroke((45, 59, .6), (44, 66, 1.4), full=0); k.stroke((74, 57, .6), (76, 66, 1.4), full=0)
    k.stroke((33, 78, 1.2), (58, 77, 2.4), (86, 78.5, 1), dry=.5); k.dot(77, 46, 3.8, 3.8)

def bird(k):
    k.shape((88, 41), (80, 38), (74, 40), (66, 48), (52, 55), (40, 65), (25, 72), (35, 73), (31, 81), (44, 73), (58, 69), (72, 60), (80, 47))
    k.shape((68, 49), (62, 36), (50, 27), (35, 24), (43, 31), (40, 33), (48, 39), (46, 41), (55, 53))
    k.shape((70, 57), (78, 66), (79, 82), (73, 76), (72, 79), (66, 72), (60, 66))
    k.stroke((62, 49, .6), (55, 39, 1.4), (47, 32, .6), full=0); k.dot(82, 41.5, 1.1, 1.1, 0)
    k.stroke((88, 42, 1), (92, 47, 1.2), (92, 51, 1)); k.shape((85, 52), (98, 50), (99.5, 60), (86.5, 62), sharp=True); k.stroke((86, 53, .6), (92.5, 57.5, 1.2), (98, 51.5, .6), full=0)

def auto(k):
    person(k, 60, 62, .86); k.arc(60, 60, 31, 31, -60, 118, 1.2, 1, .7, 4.6); k.arc(60, 60, 31, 31, 126, 288, 1.2, 1, .7, 4.6)
    k.shape((46, 86.5), (36, 85), (41, 94), sharp=True); k.shape((72, 33.5), (83, 34.5), (78, 25), sharp=True)

def everyone(k):
    for x, y, s in ((38, 58, .66), (82, 58, .66)): person(k, x, y, s, 170)
    person(k, 60, 64, 1.0); k.arc(60, 86, 34, 5, 20, 165, .8, .8, .6, 2.6)

def alone(k):
    person(k, 60, 60, 1.12); k.arc(60, 86, 19, 4.6, 15, 170, .8, .8, .6, 2.8)

def nobody(k):
    k.stroke((29, 54, 1.4), (44, 65, 5), (61, 68.5, 6), (78, 64, 4.6), (92, 53, 1.2))
    for x0, y0, x1, y1 in ((38, 65, 32, 73), (49, 70, 45, 80), (62, 72, 62, 83), (74, 69, 78, 78), (84, 62, 90, 69)): k.stroke((x0, y0, 2.8), (x1, y1, .9), dry=.6)

def tower(k):
    for y, w, h in ((40, 16, 9), (59, 23, 10)):                                          # two roofs with turned-up corners
        k.shape((60 - w * .42, y - h), (60 + w * .42, y - h), (60 + w * .75, y - 2.5), (60 + w * 1.3, y - 5), (60 + w, y + 2), (60, y + .6), (60 - w, y + 2), (60 - w * 1.3, y - 5), (60 - w * .75, y - 2.5))
    k.stroke((60, 31, 2.6), (60, 22.5, 1))
    for x in (51, 60, 69): k.stroke((x, 42, 2.6), (x, 49, 2.4))
    for x in (43, 54.5, 65.5, 77): k.stroke((x, 61, 3.4), (x, 79, 2.8), dry=.8)
    k.stroke((33, 81.5, 1.6), (60, 81, 4.4), (88, 81.8, 1.2), dry=.7)

def ship(k):
    k.shape((29, 69), (42, 73), (62, 74), (82, 71), (93, 64), (86, 80), (70, 84), (48, 84), (36, 80))
    k.stroke((55, 72, 2.2), (55.5, 22, 1.4)); k.stroke((77, 71, 1.8), (77.5, 42, 1.2))
    k.shape((58, 27), (73, 35), (76, 52), (74, 66), (58, 67), (60, 46)); k.shape((52, 36), (43, 46), (38, 62), (52, 65))
    for y in (37, 47, 57): k.stroke((57, y - 1, 1), (76, y + 1.5, 1.7), full=0)
    for y in (48, 56): k.stroke((39, y, 1.3), (53, y - 1, 1), full=0)
    k.shape((79, 46), (88, 53), (89, 62), (79, 66)); k.stroke((30, 88, 1), (46, 90, 2.6), (62, 87.5, 2.2), (76, 89.5, 1.6), (90, 86, .8), dry=.5)

def woman(k):
    """who speaks the calls: a head with two knots of hair"""
    k.dot(60, 60, 15, 17); k.dot(41, 42, 10, 9.5); k.dot(79, 42, 10, 9.5); k.shape((40, 56), (44, 42), (60, 36), (76, 42), (80, 56), (78, 72), (60, 50), (42, 72))
    k.shape((28, 96), (36, 85), (52, 80), (60, 88), (68, 80), (84, 85), (92, 96), (60, 100)); k.stroke((47, 84, 1), (60, 95, 2.4), (73, 84, 1), full=0)
    k.stroke((50, 61, 1), (54, 59.5, 2), (57, 61, 1), full=0); k.stroke((63, 61, 1), (66, 59.5, 2), (70, 61, 1), full=0); k.stroke((57, 70, 1), (60, 71.5, 2), (63, 70, 1), full=0)

def man(k):
    """the same with a wide hat"""
    k.dot(60, 62, 14, 17); k.shape((22, 57), (40, 44), (60, 24), (80, 44), (98, 57), (60, 60), sharp=True); k.stroke((30, 56, .8), (60, 56.5, 1.8), (90, 56, .8), full=0); k.stroke((60, 29, .6), (52, 42, 1.3), (44, 52, .6), full=0); k.stroke((60, 29, .6), (68, 42, 1.3), (76, 52, .6), full=0)
    k.shape((24, 97), (34, 85), (52, 80), (60, 88), (68, 80), (86, 85), (96, 97), (60, 101)); k.stroke((47, 84, 1), (60, 96, 2.4), (73, 84, 1), full=0)
    k.stroke((50, 65, 1), (54, 63.5, 2), (57, 65, 1), full=0); k.stroke((63, 65, 1), (66, 63.5, 2), (70, 65, 1), full=0); k.stroke((56, 71.5, 1), (60, 73.5, 2), (64, 71.5, 1), full=0)

def taiji(k):
    """light and dark in one"""
    k.dot(60, 60, 38, 38); k.shape((60, 25.5), *((60 + 34.5 * math.cos(math.radians(a)), 60 + 34.5 * math.sin(math.radians(a))) for a in range(-88, 90, 4)), (60, 94.5), v=0, sharp=True)
    k.dot(60, 77.2, 17.2, 17.2); k.dot(60, 42.8, 17.2, 17.2, 0); k.dot(60, 43, 5.6, 5.6); k.dot(60, 77, 5.6, 5.6, 0)

def slash(k):
    """across a tile that is off"""
    k.stroke((27, 33, 2), (42, 46, 7.5), (64, 63, 6.5), (82, 79, 4.4), (97, 90, 1.2), dry=.55)

# pictures for the round buttons: things that are done once
def note(k):
    k.stroke((30, 66, 3.6), (36, 84, 4), (60, 86, 4.2), (84, 84, 4), (90, 66, 3)); k.dot(50, 66, 7.5, 5.8); k.dot(73, 61, 7.5, 5.8)
    k.stroke((56, 65, 3), (56.5, 33, 3.2)); k.stroke((79, 60, 3), (79.5, 27, 3.2)); k.stroke((56, 35, 7), (68, 31.5, 7.5), (80, 29, 7))

def home(k):
    k.arc(60, 62, 28, 27, -62, 218, 1.6, 2.4, .8, 6.5); k.shape((25, 54), (50, 47), (32, 32), sharp=True); k.shape((60, 52), (70, 62), (60, 72), (50, 62), sharp=True)

def camera(k):
    k.shape((26, 42), (44, 41), (50, 32), (70, 32), (76, 41), (94, 42), (95, 84), (60, 86), (25, 84), sharp=True); k.dot(60, 62, 15.5, 15.5, 0); k.dot(60, 62, 10, 10); k.dot(84, 51, 2.8, 2.8, 0)

def folder(k):
    k.shape((25, 34), (48, 33), (55, 42), (91, 42), (91, 52), (25, 52), sharp=True); k.shape((22, 56), (98, 55), (90, 87), (30, 87), sharp=True)

def film(k):
    k.shape((43, 30), (92, 60), (43, 91), (45, 60), sharp=True)

def door(k):
    k.stroke((64, 30, 5), (34, 30, 5)); k.stroke((34, 29, 5.4), (34, 90, 5.4)); k.stroke((34, 90, 5), (64, 90, 5)); k.stroke((64, 30, 5), (64, 43, 3.6)); k.stroke((64, 90, 5), (64, 77, 3.6))
    k.stroke((50, 60, 5.4), (84, 60, 6)); k.shape((78, 45), (99, 60), (78, 75), sharp=True)

def cross(k):
    k.stroke((36, 35, 9), (60, 61, 7.5), (86, 87, 2.5), dry=.8); k.stroke((85, 34, 7.5), (60, 60, 7.5), (35, 86, 3), dry=.8)

# what the four tones sound like: how steep and how often
def deadly(k): k.stroke((22, 62, 4), (33, 60, 5), full=255); k.stroke((33, 62, 5), (42, 26, 6), (51, 92, 7), (61, 22, 7.5), (71, 94, 7), (80, 34, 6), (88, 62, 5), (99, 61, 3))
def danger(k): k.stroke((22, 62, 5), (40, 62, 5.5), (50, 32, 7), (64, 88, 7), (74, 62, 6), (98, 61, 3.5))
def mark(k): k.arc(60, 60, 30, 30, -80, 268, 4, 4, .9, 7); k.dot(60, 60, 11, 11)
def notice(k): k.stroke((22, 66, 4), (36, 50, 7), (50, 62, 7), (62, 72, 7), (76, 58, 7), (98, 54, 3.5))


@lru_cache(maxsize=None)
def picture(name: str) -> np.ndarray:
    k = Ink(); globals()[name](k); return k.done(sum(map(ord, name)) % 97)
