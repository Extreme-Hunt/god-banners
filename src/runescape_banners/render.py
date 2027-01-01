"""Puts one banner's colours and symbol into the shared scene."""

import cv2
import numpy as np
from scipy.ndimage import distance_transform_edt

from .files import Problem, read_symbol
from .finishes import THREAD_APART, embroider, polish
from .layout import HEIGHT as H, SYMBOL_SIZE, SYMBOL_X, SYMBOL_Y, WIDTH as W
from .ops import blur, grade, light, smoothstep


def _cloth_stops(colour):
    c, white = np.array(colour, float), np.array([255, 252, 240.0])
    return [(0, c * 0), (0.13, c * 0.30), (0.25, c * 0.56), (0.45, c), (0.7, c + (white - c) * 0.48), (1, white)]


def _wall_stops(colour):
    c = np.array(colour, float)
    return [(0, c * 0), (0.06, c * 0.19), (0.12, c * 0.39), (0.4, c), (1, c * 0 + 255)]


def _continue_behind_cloth(wall, known):
    """Smooth the wall colour, and carry it on to where it is not `known`."""
    known = known[..., None]
    near, far = blur(known[..., 0], 5), blur(known[..., 0], 45)
    q = np.clip(near * 2, 0, 1)[..., None]
    close = blur(wall * known, 5) / np.maximum(near, 1e-3)[..., None]
    return close * q + blur(wall * known, 45) / np.maximum(far, 1e-3)[..., None] * (1 - q)


def tones(scene, cloth, wall, cloth_low=None):
    """Smooth cloth and wall colour. The cloth can change to `cloth_low` towards the bottom."""
    tone = grade(scene.cloth_light, _cloth_stops(cloth))
    if cloth_low:
        t = smoothstep((scene.yy - 400) / 750)[..., None]
        tone = tone * (1 - t) + grade(scene.cloth_light, _cloth_stops(cloth_low)) * t
    grey = tone.mean(2, keepdims=True)
    fade = np.interp(scene.yy, [500, 1578], [0.95, 0.74]).astype(np.float32)[..., None]
    wall_tone = grade(scene.wall_light, _wall_stops(wall))
    if hasattr(scene, "wall_only"):
        wall_tone = _continue_behind_cloth(wall_tone, scene.wall_only)
    return (grey + (tone - grey) * 0.85) * fade, wall_tone


def place_symbol(path):
    """Return (opacity, colour) canvases with the symbol at its fixed spot and size."""
    cutout = read_symbol(path)
    h, w = cutout.shape[:2]
    f = SYMBOL_SIZE / max(h, w)
    w, h = max(round(w * f), 1), max(round(h * f), 1)
    cutout[..., :3] *= cutout[..., 3:]
    cutout = cv2.resize(cutout, (w, h), interpolation=cv2.INTER_AREA)
    alpha, colour = np.zeros((H, W), np.float32), np.zeros((H, W, 3), np.float32)
    box = np.s_[SYMBOL_Y - h // 2 : SYMBOL_Y - h // 2 + h, SYMBOL_X - w // 2 : SYMBOL_X - w // 2 + w]
    alpha[box] = np.clip(cutout[..., 3], 0, 1)
    if not (alpha > 0.9).any():
        raise Problem(f"{path} is empty or too thin to use.")
    colour[box] = cutout[..., :3] / np.maximum(alpha[box], 0.02)[..., None]
    return alpha, np.clip(colour, 0, 1)


def _clean_shade(scene, alpha):
    bevel = blur(np.minimum(distance_transform_edt(alpha > 0.5).astype(np.float32), 9), 1.3)
    return 1 + np.clip(light(scene.hammered) * 0.07, -0.1, 0.1) + np.clip(light(bevel) * 0.22, -0.25, 0.3)


def _finish(scene, symbol, style, thread_apart):
    alpha, colour = symbol
    if style == "embroidered":
        return embroider(alpha, colour, thread_apart)
    if style == "metallic":
        return polish(alpha, colour, scene.hammered)
    return alpha, colour * _clean_shade(scene, alpha)[..., None]


def render(scene, colours, symbol, wall, style, thread_apart=THREAD_APART):
    """Render one banner as an 8-bit BGR image. Without a symbol (None) the cloth stays empty.

    The "basic" wall is the smooth one behind plain cloth. The others have rich, folded cloth.
    """
    cloth_tone, wall_tone = colours
    if symbol:
        alpha, colour = _finish(scene, symbol, style, thread_apart)
    else:
        alpha, colour = np.zeros((H, W), np.float32), np.zeros((H, W, 3), np.float32)
    detailed = wall != "basic"
    fabric = "detailed" if detailed else "clean"

    if detailed:
        plain_near_symbol = smoothstep(blur(alpha, 16) * 3)
        cloth = cloth_tone * (scene.cloth_shade[fabric] - scene.diamonds * plain_near_symbol)[..., None]
        cord = scene.cord[..., None] * 0.9
        cloth = cloth * (1 - cord) + cord * cloth_tone * (0.55 + scene.cord_twist)[..., None]
        braid = np.clip(scene.braid * 1.3, 0, 1)[..., None] * 0.8
        cloth = cloth * (1 - braid) + braid * cloth_tone * (0.75 + 0.85 * scene.braid)[..., None]
    else:
        cloth = cloth_tone * scene.cloth_shade[fabric][..., None]
        cloth = cloth * (1 + 0.35 * np.exp(-(((scene.edge - 3) / 2.2) ** 2)))[..., None]
    cloth = cloth * (1 - 0.45 * scene.stitch_shadow)[..., None]
    thread = np.clip(scene.stitch * 1.6, 0, 1)[..., None]
    thread_tone = cloth_tone * 0.8 + cloth_tone.mean(2, keepdims=True) * 0.9 + 0.012
    cloth = cloth * (1 - thread) + thread_tone * (0.55 + 0.65 * scene.stitch + 0.25 * scene.stitch_height)[..., None] * thread

    bricks = wall_tone * scene.wall_shade[wall if detailed else "smooth"][..., None]
    bricks = bricks * (1 - (0.62 if detailed else 0.45) * scene.cloth_shadow)[..., None]
    out = bricks * (1 - scene.cloth[..., None]) + cloth * scene.cloth[..., None]

    # Soft glow in the symbol's own colour, then its shadow, then the symbol.
    glow = (colour * alpha[..., None]).sum((0, 1)) / max(alpha.sum(), 1e-6)
    glow = (glow / max(glow.max(), 1e-6) * 0.55 + 0.45).astype(np.float32)
    halo = blur(alpha, 26) * 0.6 + blur(alpha, 9) * 0.4
    halo = halo * 0.20 * (1 + scene.weave * (1.4 if detailed else 0.5)) * scene.cloth
    out = out + halo[..., None] * glow * (0.35 + 1.4 * cloth_tone.mean(2, keepdims=True))
    out = out * (1 - 0.65 * np.roll(blur(alpha, 8), (10, 6), (0, 1)) * (1 - alpha))[..., None]
    out = out * (1 - alpha[..., None]) + colour * alpha[..., None]

    # Everything sinks into black at the top and bottom, like the originals.
    brightest = np.where(scene.cloth > 0.5, cloth_tone.max(2), wall_tone.max(2))
    visible = np.clip((brightest - 0.003) / 0.025, 0, 1)[..., None]
    out = out * np.maximum(visible, alpha[..., None])
    return (np.clip(out + scene.grain * visible, 0, 1) * 255 + 0.5).astype(np.uint8)
