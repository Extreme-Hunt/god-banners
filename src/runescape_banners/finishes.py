"""Turns a placed symbol into sewn thread or polished metal.

Both take the (opacity, colour) canvases from `render.place_symbol` and return new ones with the
shading already in the colour.
"""

import cv2
import numpy as np
from scipy.ndimage import distance_transform_edt as edt, label

from .ops import blur, noise, smoothstep

SCALE = 3  # stitches are drawn at three times the final size
THREAD = 4.2  # width of one thread, in banner pixels
STITCH = 30.0  # length of one filling stitch
BORDER = 13  # width of the raised border
THREAD_APART = 13  # shades closer together than this get the same thread colour
ANGLES = (20, 65, -25, 45, -60, 5, 85, -45)


def _shades(colour, mask, apart, most=8):
    """Split the symbol into a few flat thread colours: (number per pixel, colours)."""
    small = cv2.resize(colour, None, fx=1 / SCALE, fy=1 / SCALE, interpolation=cv2.INTER_AREA)
    lab = cv2.cvtColor(small.astype(np.float32), cv2.COLOR_BGR2Lab)
    for _ in range(2):  # even out texture but keep the edges between colours
        lab = cv2.bilateralFilter(lab, 21, 12, 7)
    lab = cv2.resize(lab, mask.shape[::-1], interpolation=cv2.INTER_LINEAR)
    cv2.setRNGSeed(1)
    _, near, centres = cv2.kmeans(lab[mask][::7].astype(np.float32), most, None, (3, 40, 0.2), 4, cv2.KMEANS_PP_CENTERS)
    weights = np.bincount(near.ravel(), minlength=most).astype(np.float32)
    # merge shades that are too close to tell apart in thread
    centres, weights = list(centres), list(weights)
    while len(centres) > 1:
        gaps = [(np.linalg.norm(centres[i] - centres[j]), i, j) for i in range(len(centres)) for j in range(i)]
        gap, i, j = min(gaps)
        if gap > apart:
            break
        total = weights[i] + weights[j]
        centres[j] = (centres[i] * weights[i] + centres[j] * weights[j]) / max(total, 1)
        weights[j] = total
        del centres[i], weights[i]
    centres = np.array(sorted(centres, key=lambda c: c[0]), np.float32)

    def nearest(allowed):
        far = [blur(np.sqrt(((lab - c) ** 2).sum(2)), 1.5 * SCALE) for c in centres]
        return np.argmin(np.stack(far) + (~allowed) * 1e3, 0)

    everywhere = np.ones((len(centres), *mask.shape), bool)
    shade = nearest(everywhere)
    # drop patches too small to sew; small details that stand out, such as eyes, may stay
    for i in range(len(centres)):
        others = [np.linalg.norm(centres[i] - c) for j, c in enumerate(centres) if j != i]
        smallest = 40 if min(others, default=0) > 24 else 260
        patches, count = label((shade == i) & mask)
        sizes = np.bincount(patches.ravel(), minlength=count + 1)
        sizes[0] = 1 << 30
        everywhere[i] &= sizes[patches] > smallest * SCALE**2
    everywhere |= ~everywhere.any(0)
    shade = nearest(everywhere)
    return shade, cv2.cvtColor(centres[None], cv2.COLOR_Lab2BGR)[0]


def _border(mask, rng):
    """Position along the outline (in threads) for every pixel, and the nearest outline pixel."""
    outlines, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    on_line, along, start = np.zeros(mask.shape, bool), np.zeros(mask.shape, np.float32), 0.0
    for points in outlines:
        points = points[:, 0]
        if len(points) < 60:  # too short to smooth, but it still needs its own colour
            on_line[points[:, 1], points[:, 0]] = True
            along[points[:, 1], points[:, 0]] = start + 0.5
            start += 1
            continue
        smooth = np.r_[points[-30:], points, points[:30]].astype(np.float32).reshape(-1, 1, 2)
        smooth = cv2.GaussianBlur(smooth, (1, 0), 0, sigmaY=4)[30:-30, 0]
        length = np.r_[0, np.cumsum(np.hypot(*np.diff(smooth, axis=0).T))] / SCALE / THREAD
        length *= max(round(length[-1]), 1) / length[-1]
        on_line[points[:, 1], points[:, 0]] = True
        along[points[:, 1], points[:, 0]] = length + start
        start += np.ceil(length[-1]) + 3
    near = edt(~on_line, return_indices=True)[1]
    return along[near[0], near[1]], near


def _round(x):
    """Cross-section of a thread: 0 at both sides, 1 in the middle, for x from 0 to 1."""
    return np.sqrt(np.clip(1 - (2 * x - 1) ** 2, 0, 1))


def embroider(alpha, colour, apart=THREAD_APART):
    """Sewn thread: rows of short stitches inside a raised satin border."""
    ys, xs = np.where(alpha > 0.02)
    box = np.s_[ys.min() - 12 : ys.max() + 13, xs.min() - 12 : xs.max() + 13]
    small_alpha = alpha[box]
    near = edt(small_alpha <= 0.9, return_indices=True)[1]  # carry colours out to the edge
    size = (small_alpha.shape[1] * SCALE, small_alpha.shape[0] * SCALE)
    a = cv2.resize(small_alpha, size, interpolation=cv2.INTER_CUBIC)
    c = np.clip(cv2.resize(colour[box][near[0], near[1]], size, interpolation=cv2.INTER_CUBIC), 0, 1)
    mask = blur(a, 1.5) > 0.5
    inwards = (edt(mask) / SCALE).astype(np.float32)
    h, w = mask.shape
    rng = np.random.default_rng(3)

    # Filling: rows of short stitches, in a different direction for every shade.
    shade, palette = _shades(c, mask, apart)
    yy, xx = np.mgrid[:h, :w].astype(np.float32) / SCALE
    sway = noise(rng, h, w, 30 * SCALE) * 0.8
    height, sheen, out = np.zeros((h, w), np.float32), np.zeros((h, w), np.float32), np.zeros((h, w, 3), np.float32)
    for i, thread_colour in enumerate(palette):
        t, here = np.radians(ANGLES[i % len(ANGLES)]), shade == i
        across = (-xx * np.sin(t) + yy * np.cos(t) + sway)[here] / THREAD
        row = np.floor(across).astype(int)
        along = (xx * np.cos(t) + yy * np.sin(t))[here] / STITCH + (row * 0.382) % 1
        stitch = np.floor(along).astype(int)
        body, along = _round(across - row), along - stitch
        ends = np.sqrt(np.clip(np.minimum(along, 1 - along) * STITCH / 2.2, 0, 1))
        height[here] = body * (0.55 + 0.45 * ends) * 1.5
        sheen[here] = np.sin(np.pi * along) ** 2 * body**3 * (0.5 + 0.5 * abs(np.cos(t - np.radians(35))))
        out[here] = thread_colour * (1 + rng.normal(0, 0.035, (4096, 64))[row % 4096, stitch % 64])[:, None]
    seam = np.zeros((h, w), bool)
    seam[:, 1:] |= shade[:, 1:] != shade[:, :-1]
    seam[1:] |= shade[1:] != shade[:-1]
    from_seam = edt(~seam) / SCALE if seam.any() else np.full((h, w), 99.0)
    height += 1.1 * smoothstep(from_seam / 3.5)
    dark = 1 - 0.22 * np.exp(-((from_seam / 1.3) ** 2))

    # Border: raised satin stitches across the outline.
    along, near = _border(mask, rng)
    thread = np.floor(along).astype(int) % 8192
    body = _round(along - np.floor(along))
    # narrow parts are too thin for a border on both sides, so there it fills the whole width
    reach = BORDER + rng.normal(0, 0.5, 8192)[thread]
    border = mask & (inwards < reach)
    t = np.clip(inwards / reach, 0, 1)
    edge = blur(cv2.erode(c, np.ones((3, 3)))[near[0], near[1]], 2 * SCALE)
    height[border] = (1.6 + _round(t) * 4.2 + body * 1.5)[border]
    sheen[border] = (body**3 * np.exp(-(((t - 0.42) / 0.22) ** 2)))[border]
    out[border] = (edge * (1 + rng.normal(0, 0.04, 8192)[thread])[..., None])[border]
    dark[border] = 1
    dark = dark * (1 - 0.35 * np.exp(-((np.clip(inwards - reach, 0, None) / 2.2) ** 2)) * ~border)

    # Light from the top left, and shade between the threads.
    gy, gx = np.gradient(blur(height.astype(np.float32), 0.55 * SCALE) * SCALE)
    lit = np.clip((gx * 0.42 + gy * 0.62 + 0.66) / np.sqrt(1 + gx**2 + gy**2), 0, 1.3)
    gaps = np.clip(blur(height, 1.8 * SCALE) - height, 0, 2)
    out = out * ((0.42 + 0.86 * lit) * (1 - 0.22 * gaps) * dark)[..., None] + sheen[..., None] * (0.10 + 0.22 * out)

    # The outline follows the ends of the threads.
    cover = np.where(inwards < 1.6, np.clip(0.35 + body * 1.1 + inwards * 0.35, 0, 1), 1) * mask
    cover = blur(cover.astype(np.float32), 0.5 * SCALE)
    size = small_alpha.shape[::-1]
    new_alpha, new_colour = np.zeros_like(alpha), np.zeros_like(colour)
    new_alpha[box] = cv2.resize(cover, size, interpolation=cv2.INTER_AREA)
    sewn = cv2.resize((np.clip(out, 0, 1.2) * cover[..., None]).astype(np.float32), size, interpolation=cv2.INTER_AREA)
    new_colour[box] = np.clip(sewn / np.maximum(new_alpha[box], 0.02)[..., None], 0, 1)
    return new_alpha, new_colour


def polish(alpha, colour, hammered):
    """Polished metal: a wide bevel, an engraved line and soft reflections."""
    inwards = edt(alpha > 0.5).astype(np.float32)
    groove = np.exp(-(((inwards - 16) / 1.7) ** 2))
    bevel = blur(np.minimum(inwards, 10), 1.6)
    height = bevel * 0.75 - groove * 1.6 + blur(hammered, 2.5) * 0.16
    gy, gx = np.gradient(height)
    lit = (gx * 0.5 + gy * 0.86) / np.sqrt(1 + gx**2 + gy**2)
    yy, xx = np.mgrid[: alpha.shape[0], : alpha.shape[1]].astype(np.float32)
    # a room reflected in the metal: soft light and dark bands, bent by the uneven surface
    bands = np.sin((xx * 0.55 + yy) / 62 + lit * 2.2 + 0.6)
    bands = np.sign(bands) * np.abs(bands) ** 0.7
    tone = np.clip(colour, 0, 1) ** 1.12
    shine = np.exp(-(((lit - 0.42) / 0.15) ** 2)) + 0.30 * np.clip(bands - 0.55, 0, 1)
    out = tone * (1.0 + 0.95 * lit + 0.17 * bands - 0.28 * groove)[..., None]
    out = out + shine[..., None] * (0.16 + 0.42 * tone)
    return alpha, np.clip(out, 0, 1).astype(np.float32)
