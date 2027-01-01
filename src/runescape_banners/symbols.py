"""Turns a symbol image with a transparent background into a cutout."""

import cv2
import numpy as np
from scipy.ndimage import distance_transform_edt

from .files import Problem
from .ops import blur, grade, light, noise, smoothstep

SIZE = 1000  # longest side of a cutout


def _metal_stops(colour):
    c, white = np.array(colour, float), np.array([255, 250, 240.0])
    return [(0, c * 0.16), (0.35, c * 0.62), (0.65, c + (white - c) * 0.12), (1, c + (white - c) * 0.72)]


def _relief(alpha, colour):
    """Bevelled metal or stone in one colour, lit from the top left."""
    rng = np.random.default_rng(4)
    h, w = alpha.shape
    height = blur(np.minimum(distance_transform_edt(alpha > 0.5), 52) * 1.25, 2.6)
    gy, gx = np.gradient(height)
    normal = np.dstack([-gx, -gy, np.full_like(gx, 0.9)])
    normal /= np.linalg.norm(normal, axis=2, keepdims=True)
    lamp = np.array([-0.45, -0.75, 0.55])
    shade = np.clip((normal * (lamp / np.linalg.norm(lamp))).sum(2), 0, 1)
    luma = 0.14 + 0.66 * shade + 0.04 * noise(rng, h, w, 30) + 0.03 * noise(rng, h, w, 8)
    return grade(np.clip(luma * np.linspace(1.08, 0.88, h)[:, None], 0, 1), _metal_stops(colour))


def _artwork(image, solid):
    """The image's own colours, with a light bevel; edge colours are pulled outwards."""
    core = cv2.erode(solid, np.ones((9, 9)))
    near = blur(core, 8)[..., None]
    spread = blur(image * core[..., None], 8) / np.maximum(near, 1e-3)
    # thin parts have no inside to take colours from, so they keep their own
    colour = np.where((core[..., None] > 0.5) | (near < 0.01), image, spread)
    bevel = blur(np.minimum(distance_transform_edt(solid > 0.5), 16), 2.5)
    return np.clip(colour * (1 + np.clip(light(bevel) * 0.38, -0.35, 0.4))[..., None], 0, 1)


def cut_symbol(image, colour=None):
    """Turn a BGRA image (0 to 1) into an 8-bit cutout. With an RGB `colour` it becomes relief."""
    visible = image[..., 3] > 0.5
    if not visible.any() or visible.all():
        raise Problem("The image needs a symbol on a transparent background.")
    ys, xs = np.where(visible)
    image = image[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]
    f = (SIZE - 12) / max(image.shape[:2])
    image = np.dstack([image[..., :3] * image[..., 3:], image[..., 3]])
    image = cv2.resize(image, None, fx=f, fy=f, interpolation=cv2.INTER_CUBIC if f > 1 else cv2.INTER_AREA)
    image = np.pad(np.clip(image, 0, 1), ((6, 6), (6, 6), (0, 0)))
    solid = (blur(image[..., 3], max(3, f * 0.5)) > 0.5).astype(np.float32)
    if solid.sum() < 0.6 * (image[..., 3] > 0.5).sum():
        raise Problem("The lines of this symbol are too thin. Make them thicker in an image editor first.")
    alpha = smoothstep((blur(solid, 2) - 0.5) * 2 + 0.5)
    if colour is None:
        body = _artwork(image[..., :3] / np.maximum(image[..., 3:], 0.02), solid)
    else:
        body = _relief(alpha, colour)
    return (np.dstack([body, alpha]) * 255).round().clip(0, 255).astype(np.uint8)
