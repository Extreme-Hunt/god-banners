"""Sculpts the Ralos and Ranul cutouts; their game art is too low-poly to use.

Each comes in a detailed (`_sculpted`) and a plainer (`_simple`) version.
Runs on its own: uv run python archive/sculpt.py [output folder]
Coordinates follow the wiki images scaled to about 1048x1100, x measured from the middle.
"""

import sys
from pathlib import Path

import cv2
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.ndimage import distance_transform_edt as edt

from runescape_banners.ops import blur, noise, smoothstep

K = 2  # working scale
OUT = Path(sys.argv[1] if len(sys.argv) > 1 else Path(__file__).parents[1] / "assets/symbols")


class Canvas:
    def __init__(self, w, h, cx):
        self.w, self.h, self.cx = w * K, h * K, cx
        self.yy, self.xx = np.mgrid[: self.h, : self.w].astype(np.float32) / K
        self.xx -= cx

    def poly(self, pts):
        m = np.zeros((self.h, self.w), np.uint8)
        p = np.round((np.array(pts, float) + [self.cx, 0]) * K * 16).astype(np.int32)
        cv2.fillPoly(m, [p], 255, cv2.LINE_AA, 4)
        return m.astype(np.float32) / 255

    def stroke(self, pts, widths, both=True):
        """Rounded ridge (0-1) along a smooth curve; mirrored when `both`."""
        c = curve(pts, 160)
        ws = np.interp(np.linspace(0, 1, len(c)), np.linspace(0, 1, len(widths)), widths)
        out = np.zeros((self.h, self.w), np.float32)
        for side in (1, -1) if both else (1,):
            for (x, y), r in zip(c, ws):
                x = x * side
                y0, y1 = max(int((y - r) * K), 0), min(int((y + r) * K) + 1, self.h)
                x0, x1 = max(int((x - r + self.cx) * K), 0), min(int((x + r + self.cx) * K) + 1, self.w)
                b = np.s_[y0:y1, x0:x1]
                q = np.clip(1 - ((self.xx[b] - x) ** 2 + (self.yy[b] - y) ** 2) / r**2, 0, 1)
                out[b] = np.maximum(out[b], q)
        return out

    def ball(self, x, y, rx, ry, both=True):
        out = np.clip(1 - ((self.xx - x) / rx) ** 2 - ((self.yy - y) / ry) ** 2, 0, 1)
        if both:
            out = np.maximum(out, np.clip(1 - ((self.xx + x) / rx) ** 2 - ((self.yy - y) / ry) ** 2, 0, 1))
        return np.sqrt(out)


def curve(pts, n=200):
    p = np.array(pts, float)
    t = np.r_[0, np.cumsum(np.hypot(*np.diff(p, axis=0).T))]
    u = np.linspace(0, t[-1], n)
    return np.c_[CubicSpline(t, p[:, 0])(u), CubicSpline(t, p[:, 1])(u)]


def shade(height, gloss=0.25, power=24, ao=0.018, strength=1.0):
    """Light a height map (in output units) from the top left."""
    gy, gx = np.gradient(height * strength)
    n = np.dstack([-gx, -gy, np.ones_like(gx)])
    n /= np.linalg.norm(n, axis=2, keepdims=True)
    lamp = np.array([-0.42, -0.66, 0.80]); lamp /= np.linalg.norm(lamp)
    half = lamp + [0, 0, 1]; half /= np.linalg.norm(half)
    hollow = np.clip((blur(height, 14 * K) - height) * ao / K, -0.12, 0.42)
    return 0.16 + 0.88 * np.clip((n * lamp).sum(2), 0, 1) - hollow, gloss * np.clip((n * half).sum(2), 0, 1) ** power


def paint(luma, stops):
    keys = [k for k, _ in stops]
    return np.dstack([np.interp(luma, keys, [c[i] for _, c in stops]) for i in (2, 1, 0)]).astype(np.float32) / 255


def mirror(right):
    return right + [(-x, y) for x, y in right[::-1]]


def save(name, colour, alpha):
    ys, xs = np.where(alpha > 0.5)
    b = np.s_[ys.min() - 8 : ys.max() + 9, xs.min() - 8 : xs.max() + 9]
    img = np.dstack([np.clip(colour, 0, 1), np.clip(alpha, 0, 1)])[b]
    f = 1000 / max(img.shape[:2])
    img = cv2.resize(img, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
    cv2.imwrite(str(OUT / f"{name}.png"), (img * 255).round().clip(0, 255).astype(np.uint8))


STONE = [(0, (26, 21, 24)), (0.3, (84, 73, 74)), (0.6, (158, 145, 138)), (0.85, (214, 203, 190)), (1.1, (250, 244, 232))]
VIOLET = [(0, (34, 28, 104)), (0.35, (86, 84, 200)), (0.7, (150, 152, 246)), (1, (214, 216, 255)), (1.2, (250, 250, 255))]


def ralos(simple=False):
    c = Canvas(1110, 1160, 555)
    c.yy -= 30
    rng = np.random.default_rng(8)
    up = lambda pts: [(x, y + 30) for x, y in pts]  # noqa: E731
    outer = c.poly(up(mirror([(0, 0), (74, 241), (126, 259), (322, 122), (259, 357), (311, 467), (524, 542), (311, 617), (259, 721), (345, 956), (126, 818), (74, 852), (0, 1100)])))
    inner = c.poly(up(mirror([(0, 82), (63, 286), (111, 300), (275, 185), (213, 375), (265, 478), (444, 542), (265, 600), (213, 703), (293, 892), (111, 778), (63, 806), (0, 1013)])))
    outer = (blur(outer, 2.5 * K) > 0.5).astype(np.float32); inner = (blur(inner, 2.5 * K) > 0.5).astype(np.float32)
    di, do = edt(inner > 0.5) / K, edt(outer > 0.5) / K

    # Rays: ridged, with an engraved line that follows their outline.
    h = np.minimum(di, 60) * 1.15 - (0 if simple else 9) * np.exp(-(((di - 15) / 3.2) ** 2))
    # Face: a raised dome with a rolled edge, over the rays.
    r = np.hypot(c.xx / 222, (c.yy - 548) / 250)
    face = smoothstep((1 - r) / 0.10)
    h = h * (1 - 0.75 * face) + face * (58 + 62 * np.sqrt(np.clip(1 - (r * 0.93) ** 2, 0, 1)))
    if not simple:
        h += 9 * np.exp(-(((r - 0.97) / 0.045) ** 2)) - 7 * np.exp(-(((r - 0.88) / 0.03) ** 2))
    b, face_yy = c.ball, c.yy

    def st(pts, widths, both=True):
        c.yy = face_yy + 30  # strokes are placed on the unshifted canvas
        out = c.stroke(up(pts), widths, both)
        c.yy = face_yy
        return blur(out, 2.2 * K)

    if simple:
        h += 40 * st([(16, 488), (62, 470), (112, 440), (168, 408)], [24, 32, 30, 14])
        h -= 26 * blur(b(98, 520, 86, 46), 6 * K)
        h += 40 * st([(0, 486), (0, 540), (0, 600)], [13, 19, 31], False)
        h -= 26 * st([(0, 676), (34, 676), (70, 690)], [8, 8, 4])
        h += 15 * st([(0, 706), (30, 704)], [14, 10])
    else:
        # brow, frown lines, forehead
        h += 40 * st([(20, 486), (62, 470), (112, 440), (168, 404)], [27, 34, 32, 14])
        h -= 15 * st([(13, 474), (15, 445), (26, 418)], [7, 7, 4])
        h -= 8 * st([(0, 372), (52, 378), (104, 398)], [6, 6, 3]); h -= 7 * st([(0, 344), (40, 348), (80, 362)], [6, 5, 3])
        # eye sockets, cheekbones, cheeks
        h -= 34 * blur(b(98, 520, 86, 46), 5 * K)
        h += 26 * blur(b(136, 602, 62, 36), 7 * K)
        h -= 20 * blur(b(128, 684, 40, 52), 11 * K)
        # nose
        h += 44 * st([(0, 486), (0, 540), (0, 596)], [15, 19, 29], False)
        h += 22 * blur(b(0, 600, 32, 26, False), 3 * K); h += 24 * blur(b(31, 611, 20, 16), 3 * K)
        h -= 26 * blur(b(15, 627, 10, 6), 1.8 * K)
        # folds beside the mouth, lips, chin
        h -= 17 * st([(50, 606), (80, 640), (98, 690)], [7, 9, 4])
        h += 21 * st([(0, 659), (24, 652), (54, 663), (82, 678)], [9, 12, 10, 4])
        h += 27 * st([(0, 696), (36, 694), (62, 684)], [15, 14, 5])
        h -= 30 * st([(0, 673), (28, 671), (58, 677), (88, 692)], [5, 6, 5, 3])
        h -= 12 * blur(b(0, 726, 52, 11, False), 4 * K); h += 24 * blur(b(0, 760, 50, 30, False), 7 * K)
    # eyes
    lid = curve([(42, 534), (74, 503), (122, 479), (166, 470)], 40).tolist() + curve([(166, 470), (152, 520), (104, 551), (42, 534)], 40).tolist()
    eye = sum(c.poly([(x * g, y + 30) for x, y in lid]) for g in (1, -1))
    eye = np.clip(blur(eye, 1.2 * K), 0, 1); de = edt(eye > 0.5) / K
    if not simple:
        h += 15 * st([(40, 543), (102, 562), (158, 526)], [6, 9, 5])
    rough = 0.12 if simple else 1
    stone_h = blur(h, (3 if simple else 1.4) * K) * K + rough * (noise(rng, c.h, c.w, 26 * K) * 0.9 + noise(rng, c.h, c.w, 7 * K) * 0.45 + noise(rng, c.h, c.w, 3 * K) * 0.22) * K
    lu, sp = shade(stone_h, gloss=0.16, power=18)
    colour = paint(lu * 0.92 + sp + (0.03 if simple else 0.02) * noise(rng, c.h, c.w, (30 if simple else 90) * K), STONE)
    # crystal rim
    t = np.clip(do / np.maximum(do + edt(inner < 0.5) / K, 1), 0, 1)
    rim_h = np.sqrt(np.clip(1 - (2 * t - 1) ** 2, 0, 1)) * 15 * K
    lr, sr = shade(blur(rim_h, 1.2 * K), gloss=0.45, power=30)
    rim = paint(lr * 0.78 + 0.10 + sr + 0.05 * noise(rng, c.h, c.w, 22 * K), VIOLET)
    mi = np.clip(blur(inner, 0.8 * K), 0, 1)[..., None]
    colour = colour * (1 - 0.45 * np.exp(-di / 4) * inner)[..., None]
    out = rim * (1 - mi) + colour * mi
    # glowing eyes
    px, py = np.abs(c.xx) - 101, c.yy - 519
    core = np.exp(-((px / 17) ** 2 + (py / 19) ** 2)); glow = np.exp(-((px / 52) ** 2 + (py / 30) ** 2))
    iris = paint(np.clip(0.20 + 0.50 * glow + 0.95 * core + 0.04 * noise(rng, c.h, c.w, 9 * K), 0, 1.2) * smoothstep(de / 9 + 0.25), VIOLET)
    out = out * (1 - eye[..., None]) + iris * eye[..., None]
    spill = (blur(eye, 15 * K) * (1 - eye) * inner)[..., None]
    out = out + spill * np.float32([1.0, 0.50, 0.48]) * 0.55
    save("Ralos_simple" if simple else "Ralos_sculpted", out, blur(outer, 0.8 * K))


SILVER = [(0, (30, 30, 42)), (0.3, (92, 90, 106)), (0.6, (170, 166, 178)), (0.85, (226, 221, 224)), (1.1, (255, 253, 250))]
RUBY = [(0, (38, 2, 8)), (0.3, (112, 8, 18)), (0.6, (196, 26, 32)), (0.85, (242, 84, 70)), (1.1, (255, 214, 200))]


def ranul(simple=False):
    c = Canvas(1160, 800, 580)
    rng = np.random.default_rng(15)
    o = 30
    top = curve([(-550, 324), (-370, 480), (-190, 558), (0, 580), (190, 558), (370, 480), (550, 324)], 300)
    low = curve([(550, 324), (462, 512), (330, 640), (170, 712), (0, 734), (-170, 712), (-330, 640), (-462, 512), (-550, 324)], 400)
    moon = (c.poly([(x, y + o) for x, y in np.r_[top, low]]) > 0.5).astype(np.float32)
    dm = edt(moon > 0.5) / K
    h = 62 * np.sqrt(np.clip(1 - (1 - np.clip(dm / 74, 0, 1)) ** 2, 0, 1))
    if not simple:
        h -= 8 * np.exp(-(((dm - 13) / 3.0) ** 2))  # engraved border
    placed = []
    while len(placed) < 22 and not simple:
        a, rad = rng.uniform(-430, 430), float(rng.choice([34, 25, 17, 11], p=[0.22, 0.28, 0.28, 0.22]))
        y = rng.uniform(430, 725)
        iy, ix = int((y + o) * K), int((a + c.cx) * K)
        if dm[iy, ix] < rad + 19 or any(np.hypot(a - p, y - q) < (rad + s) * 1.25 for p, q, s in placed):
            if rng.random() < 0.002: break
            continue
        placed.append((a, y, rad))
        r = np.hypot(c.xx - a, (c.yy - y - o) * 1.12) / rad
        h += rad * (0.17 * np.exp(-(((r - 1.05) / 0.30) ** 2)) - 0.40 * smoothstep((1.05 - r) / 0.85))
    tex = (0.12 if simple else 1) * (noise(rng, c.h, c.w, 34 * K) * 1.0 + noise(rng, c.h, c.w, 10 * K) * 0.5 + noise(rng, c.h, c.w, 4 * K) * 0.25)
    lu, sp = shade(blur(h, 1.2 * K) * K + tex * K, gloss=0.18, power=20)
    seas = smoothstep(noise(rng, c.h, c.w, 95 * K, 60 * K) * 0.8 + 0.1)
    out = paint(lu * (0.98 - (0.06 if simple else 0.13) * seas) + sp + (0.02 * noise(rng, c.h, c.w, 30 * K) if simple else 0), SILVER)

    half = lambda p: np.r_[curve(p, 200), curve(p, 200)[::-1] * [-1, 1]]  # noqa: E731
    drop = c.poly(half([(0, 0), (34, 100), (76, 208), (117, 297), (132, 362), (112, 424), (62, 470), (0, 484)]) + [0, o])
    gem = c.poly(half([(0, 84), (24, 156), (56, 238), (88, 306), (101, 362), (86, 408), (48, 442), (0, 453)]) + [0, o])
    drop, gem = (drop > 0.5).astype(np.float32), (gem > 0.5).astype(np.float32)
    dd, dg, dn = edt(drop > 0.5) / K, edt(gem > 0.5) / K, edt(gem < 0.5) / K
    t = np.clip(dd / np.maximum(dd + dn, 1), 0, 1)
    bezel = np.sqrt(np.clip(1 - (2 * t - 1) ** 2, 0, 1)) * 13 - (0 if simple else 5) * np.exp(-(((t - 0.5) / 0.09) ** 2))
    lb, sb = shade(blur(bezel, 1.0 * K) * K + tex * 0.5 * K, gloss=0.4, power=26)
    setting = paint(lb * 0.72 + sb, SILVER)
    # polished ruby: dark at the lit edge, light gathering at the far side, sharp highlights
    dome = 50 * np.sqrt(np.clip(1 - (1 - np.clip(dg / 62, 0, 1)) ** 2, 0, 1))
    lg, sg = shade(blur(dome, 2 * K) * K, gloss=0.75, power=60, ao=0)
    y, x = c.yy - o, c.xx
    inside = np.exp(-(((x - 26) / 60) ** 2 + ((y - 392) / 62) ** 2))
    ruby = 0.10 + 0.34 * lg + 0.46 * inside
    # the pale diamond of the original, as a soft facet
    facet = np.abs(x) / 34 + np.abs(y - 385) / 44
    star = smoothstep((1 - facet) / 0.12) * (0.20 + 0.16 * (x < 0) + 0.12 * (y < 385))
    glint = c.stroke([(-44, 262 + o), (-64, 318 + o), (-66, 362 + o)], [4, 10, 4], False)
    ruby = paint(np.clip(ruby * smoothstep(dg / 7 + 0.35) + sg * 0.55 + 0.62 * star + (0.25 if simple else 0.55) * blur(glint, 2 * K), 0, 1.1), RUBY)
    g = np.clip(blur(gem, 0.8 * K), 0, 1)[..., None]
    piece = setting * (1 - g) + ruby * g
    m = np.clip(blur(drop, 0.8 * K), 0, 1)
    out = out * (1 - m[..., None]) + piece * m[..., None]
    save("Ranul_simple" if simple else "Ranul_sculpted", out, np.maximum(m, blur(moon, 0.8 * K)))


for plain in (False, True):
    ralos(plain)
    ranul(plain)
