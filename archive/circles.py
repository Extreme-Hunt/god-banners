"""Draws the round symbols of Mah, the Menaphite Pantheon and Void.

The Menaphite Pantheon has the sign inside the orb of Jagex's small Armies of Gielinor icon, without its frame.
Mah follows a fan design: https://www.reddit.com/r/runescape/comments/lj5hsd/
"""

import cv2
import numpy as np

from runescape_banners.files import write_image
from runescape_banners.settings import SYMBOLS
from runescape_banners.symbols import cut_symbol

SIZE = 2000
MIDDLE = (SIZE // 2, SIZE // 2)


def disc(shape, radius, value):
    cv2.circle(shape, MIDDLE, radius * 2, value, -1, cv2.LINE_AA)


def save(name, shape, colour):
    write_image(SYMBOLS / f"{name}.png", cut_symbol(np.dstack([shape.astype(np.float32) / 255] * 4), colour))


# Menaphite Pantheon: a ring with a dot
shape = np.zeros((SIZE, SIZE), np.uint8)
for radius, value in ((492, 255), (402, 0), (148, 255)):
    disc(shape, radius, value)
save("Menaphite_Pantheon", shape, [232, 158, 92])

# Void: a disc split by a jagged hole
HOLE = [(520, -10), (455, 190), (515, 300), (375, 500), (470, 680), (405, 820), (470, 1010)]
HOLE += [(520, 1010), (478, 825), (560, 690), (640, 500), (585, 330), (530, 195), (585, -10)]
shape = np.zeros((SIZE, SIZE), np.uint8)
disc(shape, 490, 255)
cv2.fillPoly(shape, [np.array(HOLE) * 2 * 16], 0, cv2.LINE_AA, 4)
save("Void", shape, [216, 218, 232])

# Mah: two halves. Each is a round lobe that touches the edge and flows into an arc around the other lobe
RADIUS, GAP, TILT = 492, 104, np.radians(29)
lobe = (2 * RADIUS - GAP) / 4
ax, ay = -np.sin(TILT) * (RADIUS - lobe), -np.cos(TILT) * (RADIUS - lobe)
y, x = np.mgrid[0 : SIZE * 2, 0 : SIZE * 2].astype(np.float32) / 4 - 500 + 0.125
side = (x**2 + y**2 < RADIUS**2) & (x * ay - y * ax > 0) & ((x + ax) ** 2 + (y + ay) ** 2 > (lobe + GAP) ** 2)
half = side | ((x - ax) ** 2 + (y - ay) ** 2 < lobe**2)
both = (half | half[::-1, ::-1]).astype(np.uint8) * 255
shape = cv2.resize(both, (SIZE, SIZE), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
down = np.linspace(0, 1, SIZE, dtype=np.float32)[:, None]
colour = (np.array([232, 176, 206]) * (1 - down) + np.array([170, 58, 112]) * down).astype(np.float32) / 255  # BGR
write_image(SYMBOLS / "Mah.png", cut_symbol(np.dstack([np.repeat(colour[:, None], SIZE, 1), shape]), None))
