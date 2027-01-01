"""The other backdrop: light and fine texture taken from the original Zaros banner."""

from types import SimpleNamespace

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter

from .layout import HEIGHT as H, WIDTH as W
from .ops import blur, smoothstep
from .settings import ROOT

PICTURE = ROOT / "assets" / "template" / "Zaros_banner.png"

# Measured in the picture itself, which is half the size of a banner.
CLOTH = [[107, 0], [401, 0], [401, 789], [254, 826], [107, 789]]
CENTRE = 254


def _blank_banner():
    """Return (brightness without the symbol, full brightness) at the size of the picture."""
    source = cv2.imdecode(np.frombuffer(PICTURE.read_bytes(), np.uint8), cv2.IMREAD_COLOR).astype(np.float32) / 255
    h, w = source.shape[:2]
    yy, xx = np.mgrid[:h, :w].astype(np.float32)
    cloth = np.zeros((h, w), np.uint8)
    cv2.fillPoly(cloth, [np.array(CLOTH, np.int32)], 255)
    cloth = cv2.GaussianBlur(cloth, (3, 3), 0).astype(np.float32) / 255

    luma = source.mean(2)
    off_centre = np.abs(xx - CENTRE)
    hole = (off_centre < 122) & (yy > 285) & (yy < 553)
    known = ((cloth > 0.99) & ~hole & (off_centre < 128)).astype(np.float32)
    tone = gaussian_filter(luma * known, (14, 10)) / np.maximum(gaussian_filter(known, (14, 10)), 1e-4)

    # Tone behind the symbol: blend from the cloth above it to the cloth below it.
    top, bottom = 265, 573
    t = smoothstep((yy - top) / (bottom - top))
    above = gaussian_filter(tone[top - 12 : top].mean(0), 8)
    below = gaussian_filter(tone[bottom : bottom + 12].mean(0), 8)
    filled = np.where((yy > top) & (yy < bottom), above[None] * (1 - t) + below[None] * t, tone)

    # Texture behind the symbol: borrowed from the cloth above and below.
    texture = luma / np.maximum(tone, 0.02)
    s = np.clip((yy - 400) / 38, 0, 1)
    patch = (np.roll(texture, 155, 0) * (1 - s) + np.roll(texture, -155, 0) * s) * filled
    mask = smoothstep((126 - off_centre) / 14) * smoothstep((yy - 275) / 18) * smoothstep((563 - yy) / 18)
    return (luma * (1 - mask) + patch * mask).astype(np.float32), luma.astype(np.float32)


def _upscale(image):
    return cv2.resize(image, (W, H), interpolation=cv2.INTER_CUBIC)


def read():
    blank, luma = _blank_banner()
    return SimpleNamespace(
        cloth_texture=_upscale(np.clip(blank / np.maximum(blur(blank, 6), 0.02), 0.75, 1.3)),
        wall_texture=_upscale(np.clip(blur(luma, 0.7) / np.maximum(blur(luma, 14), 0.012), 0.55, 1.5)),
        cloth_light=np.clip(blur(_upscale(blank), 5), 0, 1),
        wall_light=np.clip(blur(_upscale(luma), 5), 0, 1),
        cloth_in_wall=True,  # the picture has a cloth in front of its wall
    )
