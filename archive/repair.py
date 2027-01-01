"""Removes upscaling flaws from the Armadyl and Saradomin cutouts.

uv run python archive/repair.py [output folder]
"""

import sys
from pathlib import Path

import cv2
import numpy as np

SYMBOLS = Path(__file__).parents[1] / "assets/symbols"
OUT = Path(sys.argv[1] if len(sys.argv) > 1 else SYMBOLS)


def load(name):
    img = cv2.imread(str(SYMBOLS / f"{name}.png"), cv2.IMREAD_UNCHANGED)
    return img[..., :3].copy(), img[..., 3].copy()


def remove_dark_marks(rgb, alpha, limit, where, size=21):
    """Fill thin marks that are much darker than what surrounds them, inside the `where` mask."""
    solid = (alpha > 250).astype(np.uint8)
    # spread the symbol's colours outwards, so its outline does not count as a mark
    spread = cv2.inpaint(rgb, 1 - solid, 3, cv2.INPAINT_TELEA)
    grey = cv2.cvtColor(spread, cv2.COLOR_BGR2GRAY)
    marks = cv2.morphologyEx(grey, cv2.MORPH_BLACKHAT, np.ones((size, size), np.uint8)) > limit
    marks = cv2.dilate((marks & (solid > 0) & where).astype(np.uint8), np.ones((7, 7), np.uint8))
    return np.where((alpha > 0)[..., None], cv2.inpaint(spread, marks, 5, cv2.INPAINT_TELEA), rgb)


def save(name, rgb, alpha):
    cv2.imwrite(str(OUT / f"{name}_fixed.png"), np.dstack([rgb, alpha]))


def armadyl():
    rgb, alpha = load("Armadyl")
    where = np.zeros(alpha.shape, bool)
    for x, y in ((876, 174), (850, 324), (716, 688)):  # two wing notches and a speck lower down
        where[y - 22 : y + 22, x - 22 : x + 22] = True
    rgb = remove_dark_marks(rgb, alpha, 16, where)
    # the top right tip was cut off flat: slant it so it ends in a point
    yy, xx = np.mgrid[: alpha.shape[0], : alpha.shape[1]]
    beyond = (xx - 988) * 59 + (yy - 14) * 17  # positive to the right of the slanted line
    keep = np.clip(0.5 - beyond / np.hypot(59, 17) / 2.5, 0, 1)
    tip = (xx > 960) & (yy < 90)
    alpha = np.where(tip, np.minimum(alpha, 255 * keep), alpha).astype(np.uint8)
    save("Armadyl", rgb, alpha)


def saradomin():
    rgb, alpha = load("Saradomin")
    where = np.ones(alpha.shape, bool)
    where[:, 411:427] = False  # the ridge down the middle belongs there
    where[:90, 419:427] = True  # but not the nick beside it at the top
    rgb = remove_dark_marks(rgb, alpha, 9, where, 25)
    # the pale line across the left point: blend from just above it to just below it
    y0, y1, x0, x1 = 490, 518, 120, 417
    t = np.linspace(0, 1, y1 - y0)[:, None, None]
    above = cv2.GaussianBlur(rgb[y0 - 12 : y0, x0:x1].astype(float), (0, 0), 3).mean(0)
    below = cv2.GaussianBlur(rgb[y1 : y1 + 12, x0:x1].astype(float), (0, 0), 3).mean(0)
    base = rgb[y0 - 28 : y0, x0:x1].astype(float)
    grain = base - cv2.GaussianBlur(base, (0, 0), 4)
    patch = above * (1 - t) + below * t + grain
    fade = np.minimum(np.linspace(0, 1, y1 - y0), np.linspace(1, 0, y1 - y0))[:, None] * 5
    fade = np.clip(fade, 0, 1) * np.clip((np.arange(x1 - x0) / 40), 0, 1)
    fade = fade[..., None]
    rgb[y0:y1, x0:x1] = np.clip(rgb[y0:y1, x0:x1] * (1 - fade) + patch * fade, 0, 255)
    save("Saradomin", rgb, alpha)


armadyl()
saradomin()
