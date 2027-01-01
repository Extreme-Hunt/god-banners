"""Draws the symbol of the Entity: a black stone hand of seven loose slabs."""

import cv2
import numpy as np

from runescape_banners.files import write_image
from runescape_banners.settings import SYMBOLS
from runescape_banners.symbols import cut_symbol

SIZE, COLOUR = 2, [66, 68, 84]
PALM = [(365, 650), (635, 650), (610, 830), (500, 985), (390, 830)]
LEFT_HALF = [
    [(412, 605), (484, 605), (484, 20), (425, 110)],  # inner finger
    [(316, 605), (384, 605), (392, 130), (322, 230)],  # outer finger
    [(355, 850), (325, 665), (190, 440), (165, 610)],  # thumb
]

shape = np.zeros((1000 * SIZE, 1000 * SIZE), np.uint8)
for slab in [PALM, *LEFT_HALF, *([(1000 - x, y) for x, y in slab] for slab in LEFT_HALF)]:
    cv2.fillPoly(shape, [(np.array(slab) * SIZE * 16).astype(np.int32)], 255, cv2.LINE_AA, 4)
write_image(SYMBOLS / "Entity.png", cut_symbol(np.dstack([shape.astype(np.float32) / 255] * 4), COLOUR))
