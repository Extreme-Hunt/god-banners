"""The light and the fine texture behind everything: how bright the cloth and wall are where."""

from types import SimpleNamespace

import numpy as np
from scipy.interpolate import PchipInterpolator

from .layout import CENTRE, HALF, HEIGHT as H, WIDTH as W
from .ops import blur, noise, smoothstep

SEED = 34

# Brightness down the middle of the cloth: black, a quick rise, then slowly darker to the point.
CLOTH_LIGHT = [(0, 0), (70, 0.035), (120, 0.23), (175, 0.415), (250, 0.45), (400, 0.436), (574, 0.39), (738, 0.345),
               (900, 0.285), (1060, 0.235), (1230, 0.195), (1394, 0.143), (1558, 0.10), (1660, 0.055), (H, 0)]  # fmt: skip


def _cloth_light(rng, xx, yy):
    u = np.clip(np.abs(xx - CENTRE) / HALF, 0, 1)
    y, light = zip(*CLOTH_LIGHT, strict=True)
    fall = PchipInterpolator(y, light)(np.arange(H)).astype(np.float32)
    # the light starts lower towards the sides, which gives an arched top
    row = np.clip(yy - 75 * u**2.6 * smoothstep((700 - yy) / 500), 0, H - 1)
    sides = 1 - 0.13 * u**2 - 0.24 * u**3 * smoothstep((720 - yy) / 520)
    return np.interp(row, np.arange(H), fall).astype(np.float32) * sides * (1 + 0.03 * noise(rng, H, W, 210))


def _wall_light(rng, xx, yy):
    """A soft, uneven pool of light that fades out on all sides."""

    def wavy(size, amount):
        return noise(rng, H, W, size) * amount

    top = smoothstep((yy - 10 - 90 * smoothstep((xx - 1500) / 900) + wavy(520, 60) + wavy(170, 22)) / 420)
    floor = 1720 + 190 * smoothstep((xx - 1700) / 1700) - 140 * np.exp(-(((xx - 1420) / 380) ** 2))
    bottom = smoothstep((floor + wavy(480, 70) + wavy(150, 26) - yy) / 480)
    right = smoothstep((3660 + wavy(480, 90) + wavy(160, 28) - xx) / 900)
    left = 0.52 + 0.48 * smoothstep((xx - 60) / 700)  # the narrow strip beside the cloth is dimmer
    patches = 1 + wavy(300, 0.10) + wavy(120, 0.08) + wavy(48, 0.05)
    return np.clip(0.079 * top * bottom * right * left * patches, 0, 1).astype(np.float32)


def _cloth_texture(rng):
    """Fine fibres and the odd thicker thread, around 1."""
    fibres = 0.021 * noise(rng, H, W, 7, 2.2) + 0.021 * noise(rng, H, W, 2.2, 7) + 0.022 * noise(rng, H, W, 2.5)
    return 1 + fibres + 0.010 * noise(rng, H, W, 220, 5) + 0.010 * noise(rng, H, W, 5, 220)


def _wall_texture(rng):
    """Rough plaster with some smoother areas and small chips, around 1."""
    rough = smoothstep(0.5 + 0.35 * noise(rng, H, W, 170))
    grain = 0.045 * noise(rng, H, W, 30) + 0.034 * noise(rng, H, W, 12) + 0.030 * noise(rng, H, W, 4.5)
    chips = smoothstep((noise(rng, H, W, 17, 11) - 2.0) / 0.6)
    return 1 + grain * (0.45 + 0.75 * rough) - 0.28 * blur(chips, 1) * rough


def draw():
    rng = np.random.default_rng(SEED)
    yy, xx = np.mgrid[:H, :W].astype(np.float32)
    # the order matters: every part takes its random numbers from the same generator
    return SimpleNamespace(
        cloth_texture=_cloth_texture(rng),
        wall_texture=_wall_texture(rng),
        cloth_light=_cloth_light(rng, xx, yy),
        wall_light=_wall_light(rng, xx, yy),
        cloth_in_wall=False,
    )
