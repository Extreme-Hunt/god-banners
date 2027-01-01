"""Small image helpers shared by the renderer and the symbol cutter."""

import cv2
import numpy as np


def blur(image, sigma):
    """Gaussian blur; wide blurs run on a shrunken copy to stay fast."""
    image = np.asarray(image, np.float32)
    if sigma <= 12:
        return cv2.GaussianBlur(image, (0, 0), sigma)
    k = int(sigma // 5)
    h, w = image.shape[:2]
    small = cv2.resize(image, (max(w // k, 1), max(h // k, 1)), interpolation=cv2.INTER_AREA)
    return cv2.resize(cv2.GaussianBlur(small, (0, 0), sigma / k), (w, h), interpolation=cv2.INTER_CUBIC)


def smoothstep(v):
    v = np.clip(v, 0, 1)
    return v * v * (3 - 2 * v)


def noise(rng, h, w, size, size_y=None):
    """Smooth noise with unit deviation and features about `size` pixels wide."""
    size_y = size_y or size
    grid = rng.standard_normal((int(h / size_y) + 4, int(w / size) + 4)).astype(np.float32)
    scaled = (int(grid.shape[1] * size), int(grid.shape[0] * size_y))
    n = cv2.resize(grid, scaled, interpolation=cv2.INTER_CUBIC)[:h, :w]
    return n / n.std()


def light(height):
    """Brightness change of a height map lit from the top left."""
    gy, gx = np.gradient(height)
    return gx * 0.5 + gy * 0.85


def grade(luma, stops):
    """Map brightness to colour. Stops are (position, RGB 0-255); the result is BGR 0-1."""
    keys = [k for k, _ in stops]
    out = np.zeros(luma.shape + (3,), np.float32)
    for c in range(3):
        out[..., 2 - c] = np.interp(luma, keys, [v[c] / 255 for _, v in stops])
    return out
