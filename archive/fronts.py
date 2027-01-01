"""Elder god symbols in the style of the Elder God Wars promo art.

The outlines come from the RuneScape Wiki's symbol images; colour and bevel are drawn here.
uv run python archive/fronts.py <folder with 'Bik symbol.png' etc.> [output folder]
"""

import sys
from pathlib import Path

import cv2
import numpy as np
from scipy.ndimage import distance_transform_edt as edt

from runescape_banners.ops import blur, noise, smoothstep

SRC = Path(sys.argv[1])
OUT = Path(sys.argv[2] if len(sys.argv) > 2 else Path(__file__).parents[1] / "assets/symbols")
SIZE, PAD = 2000, 20  # working size of the longest side

# colours from top to bottom, then the lit edge
COLOURS = {
    "Bik": [(222, 236, 170), (142, 194, 96), (54, 104, 46), (240, 255, 196)],
    "Ful": [(255, 200, 100), (222, 84, 36), (118, 20, 16), (255, 226, 150)],
    "Jas": [(226, 210, 180), (164, 145, 120), (92, 76, 66), (250, 238, 212)],
    "Wen": [(230, 250, 253), (118, 202, 220), (38, 100, 136), (250, 255, 255)],
}


def outline(name):
    """The symbol as straight-edged polygons, evened out left to right."""
    alpha = cv2.imread(str(SRC / f"{name} symbol.png"), cv2.IMREAD_UNCHANGED)[..., 3]
    f = SIZE / max(alpha.shape)
    alpha = cv2.resize(alpha, None, fx=f, fy=f, interpolation=cv2.INTER_CUBIC)
    alpha = np.pad(alpha, PAD)
    contours, tree = cv2.findContours((alpha > 127).astype(np.uint8), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    mask = np.zeros(alpha.shape, np.uint8)
    # largest first, so a hole does not wipe out what sits inside it
    for c, links in sorted(zip(contours, tree[0]), key=lambda item: -cv2.contourArea(item[0])):
        if cv2.contourArea(c) > 5000:
            cv2.fillPoly(mask, [cv2.approxPolyDP(c, 22, True)], 0 if links[3] >= 0 else 255)
    mask = mask.astype(np.float32) / 255
    return (blur((mask + mask[:, ::-1]) / 2, 2) > 0.5).astype(np.float32)


def draw(name):
    top, middle, bottom, edge = (np.float32(c[::-1]) / 255 for c in COLOURS[name])
    mask = outline(name)
    h, w = mask.shape
    rng = np.random.default_rng(5)
    d = edt(mask > 0.5).astype(np.float32)
    y = np.linspace(0, 1, h, dtype=np.float32)[:, None] + 0.02 * noise(rng, h, w, 200)
    y = y[..., None]
    colour = np.where(y < 0.5, top + (middle - top) * np.clip(y * 2, 0, 1), middle + (bottom - middle) * np.clip(y * 2 - 1, 0, 1))
    colour = colour * (1 + 0.012 * noise(rng, h, w, 45) + 0.012 * noise(rng, h, w, 6))[..., None]

    gy, gx = np.gradient(blur(d, 2))
    lit = gx * 0.5 + gy * 0.86  # facets facing the top left are positive
    if name == "Jas":  # each side of the ring is its own flat facet
        yy, xx = np.mgrid[:h, :w]
        side = np.floor((np.degrees(np.arctan2(yy - h / 2, xx - w / 2)) + 90) / 60) % 6
        ring = np.hypot(xx - w / 2, yy - h / 2) > 0.235 * h
        tone = np.float32([0.03, -0.05, -0.12, -0.09, 0.0, 0.09])[side.astype(int)]
        colour = colour * (1 + blur(tone, 2) * ring)[..., None]
    bevel = smoothstep((46 - d) / 5)[..., None]
    facet = np.where(lit[..., None] > 0, colour + (edge - colour) * 0.75 * lit[..., None], colour * (1 + 0.55 * lit[..., None]))
    colour = colour + (facet - colour) * bevel
    # a soft inner glow just inside the bevel
    colour = colour + (edge - colour) * (0.22 * np.exp(-np.clip(d - 46, 0, None) / 60) * (d > 46))[..., None]

    img = np.dstack([np.clip(colour, 0, 1), np.clip(blur(mask, 1.6), 0, 1)])
    ys, xs = np.where(mask > 0)
    img = img[ys.min() - 8 : ys.max() + 9, xs.min() - 8 : xs.max() + 9]
    f = 1000 / max(img.shape[:2])
    img = cv2.resize(img, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
    cv2.imwrite(str(OUT / f"{name}_front.png"), (img * 255).round().clip(0, 255).astype(np.uint8))


for god in COLOURS:
    draw(god)
