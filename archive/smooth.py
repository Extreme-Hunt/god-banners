"""Smooths the OSRS wiki art of Ralos and Ranul without adding anything to it.

uv run python archive/smooth.py <folder with the wiki images> [output folder]
"""

import sys
from pathlib import Path

import cv2
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.ndimage import distance_transform_edt as edt

from runescape_banners.ops import blur, light, smoothstep

SRC = Path(sys.argv[1])
OUT = Path(sys.argv[2] if len(sys.argv) > 2 else Path(__file__).parents[1] / "assets/symbols")
PAD = 30


def load(name, width):
    art = cv2.imread(str(SRC / f"{name}_symbol.png"), cv2.IMREAD_UNCHANGED).astype(np.float32) / 255
    f = width / art.shape[1]
    art = cv2.resize(art, None, fx=f, fy=f, interpolation=cv2.INTER_AREA if f < 1 else cv2.INTER_CUBIC)
    return np.pad(np.clip(art, 0, 1), ((PAD, PAD), (PAD, PAD), (0, 0)))


def rounded(mask, sigma):
    """The same shape with its corners rounded off."""
    return smoothstep((blur((blur(mask, sigma) > 0.5).astype(np.float32), 1.6) - 0.5) * 1.8 + 0.5)


def fill(colour, mask, sigma):
    """Blend the colours inside `mask` together, ignoring everything outside it."""
    return blur(colour * mask[..., None], sigma) / np.maximum(blur(mask, sigma), 1e-3)[..., None]


def over(base, colour, mask):
    return base * (1 - mask[..., None]) + colour * mask[..., None]


def rim_light(mask, width=14, amount=0.30):
    return (1 + np.clip(light(blur(np.minimum(edt(mask > 0.5), width), 3.5)) * amount, -0.28, 0.32))[..., None]


def save(name, colour, alpha):
    ys, xs = np.where(alpha > 0.5)
    box = np.s_[ys.min() - 6 : ys.max() + 7, xs.min() - 6 : xs.max() + 7]
    img = np.dstack([np.clip(colour, 0, 1), np.clip(alpha, 0, 1)])[box]
    f = 1000 / max(img.shape[:2])
    img = cv2.resize(img, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
    cv2.imwrite(str(OUT / f"{name}.png"), (img * 255).round().clip(0, 255).astype(np.uint8))


def ralos():
    art = load("Ralos", 1428)
    rgb, solid = art[..., :3], (art[..., 3] > 0.5).astype(np.float32)
    violet_tone = rgb[..., 0] - rgb[..., 2]
    luma = rgb.mean(2)
    violet = ((violet_tone > 0.13) & (solid > 0)).astype(np.float32)
    pupil = ((luma > 0.76) & (solid > 0)).astype(np.float32)
    eye_area = np.zeros_like(luma)
    h, w = luma.shape
    eye_area[int(h * 0.35) : int(h * 0.56), int(w * 0.31) : int(w * 0.69)] = 1
    eyes = np.maximum(violet, pupil) * eye_area
    # clean 1-pixel seams between the model's triangles before measuring anything
    dark = cv2.morphologyEx(((luma < 0.345) & (solid > 0)).astype(np.float32), cv2.MORPH_OPEN, np.ones((3, 3)))
    stone = solid * (1 - np.maximum(violet, np.maximum(pupil, dark)))
    core = cv2.erode(stone, np.ones((5, 5)))

    body = fill(rgb, core, 12)
    body = np.clip((body - 0.47) * 1.45 + 0.55, 0, 1)
    face = np.clip(solid - violet * (1 - eye_area), 0, 1)
    face = cv2.morphologyEx(face, cv2.MORPH_CLOSE, np.ones((9, 9)))
    shape, inner = rounded(solid, 7), rounded(face, 7)
    rim = np.float32([0.96, 0.62, 0.60]) * rim_light(shape)
    out = over(rim, body * rim_light(inner, 10, 0.16), inner)
    out = over(out, np.float32([0.25, 0.24, 0.26]), rounded(dark, 2.5) * inner)
    out = over(out, np.float32([0.96, 0.60, 0.58]), rounded(eyes, 5))
    out = over(out, np.float32([0.99, 0.93, 0.92]), rounded(pupil * eye_area, 4))
    save("Ralos_smooth", out, shape)


def curve(points, n=200):
    p = np.array(points, float)
    t = np.r_[0, np.cumsum(np.hypot(*np.diff(p, axis=0).T))]
    u = np.linspace(0, t[-1], n)
    return np.c_[CubicSpline(t, p[:, 0])(u), CubicSpline(t, p[:, 1])(u)]


def ranul():
    """The model has too few corners to round off, so its corner points are joined with curves."""
    k = 1.4
    h, w = int((731 + 2 * PAD) * k), int((1100 + 2 * PAD) * k)

    def shape(points):
        m = np.zeros((h, w), np.uint8)
        p = np.round((np.array(points) + [550 + PAD, PAD]) * k * 16).astype(np.int32)
        cv2.fillPoly(m, [p], 255, cv2.LINE_AA, 4)
        return np.clip(blur(m.astype(np.float32) / 255, 1.2), 0, 1)

    def mirrored(points):
        c = curve(points)
        return np.r_[c, c[::-1] * [-1, 1]]

    top = curve([(-550, 324), (-352, 490), (-162, 558), (0, 578), (162, 558), (352, 490), (550, 324)])
    low = curve([(550, 324), (462, 512), (330, 640), (170, 710), (0, 731), (-170, 710), (-330, 640), (-462, 512), (-550, 324)])
    moon = shape(np.r_[top, low])
    drop = shape(mirrored([(0, 0), (34, 100), (76, 208), (117, 297), (132, 362), (112, 424), (62, 470), (0, 484)]))
    gem = shape(mirrored([(0, 80), (24, 154), (56, 236), (89, 304), (102, 361), (87, 410), (48, 445), (0, 456)]))
    glint = shape([(0, 342), (37, 389), (0, 437), (-37, 389)])
    fade = np.linspace(1.05, 0.93, h, dtype=np.float32)[:, None, None]
    out = np.float32([0.82, 0.82, 0.86]) * rim_light(moon, 26, 0.24) * fade
    out = over(out, np.float32([0.47, 0.46, 0.49]) * rim_light(drop), drop)
    out = over(out, np.float32([0.18, 0.19, 0.74]) * rim_light(gem, 22, 0.20), gem)
    out = over(out, np.float32([0.36, 0.38, 0.86]), rounded(glint, 2))
    save("Ranul_smooth", out, np.maximum(moon, drop))


ralos()
ranul()
