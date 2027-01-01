"""The two stone walls, as shading around 1 that the wall colour is multiplied with.

Like in `scene.py`, the ORDER of the random draws decides how they look.
"""

import cv2
import numpy as np
from scipy import ndimage

from .layout import HEIGHT as H, RIGHT, WIDTH as W
from .ops import blur, light, noise, smoothstep

BLOCK_W, BLOCK_H, ROW_START = 560, 300, -110  # the even rows of `stone_blocks`
CELL, MARGIN = 8, 25  # the coarse map that the stones of `painted_rough` are fitted on


def _fracture(rng, start, angle, length):
    """A jagged line: every stretch is bent in the middle, over and over, so it is rough at every size."""
    points = np.array([start, (start[0] + np.cos(angle) * length, start[1] + np.sin(angle) * length)])
    while (step := np.hypot(*(points[1] - points[0]))) > 9:
        along = np.diff(points, axis=0)
        bend = rng.normal(0, 0.09 if step > 60 else 0.12, (len(along), 1))
        middle = points[:-1] + along * rng.uniform(0.4, 0.6, (len(along), 1)) + along[:, ::-1] * [-1, 1] * bend
        points = np.insert(points, np.arange(1, len(points)), middle, axis=0)
    return points


def _ragged(rng, n, step):
    """Uneven values around 1 along a line of `n` points."""
    return np.interp(np.arange(n), np.arange(0, n + step, step), rng.uniform(0.35, 1.5, len(np.arange(0, n + step, step))))


def _cracks(seed):
    """Two bigger cracks and a few hairlines. They fade in and out. From 0 to 1."""
    rng = np.random.default_rng(seed)
    scale = 4
    opening = np.zeros((H, W), np.float32)

    def crack(start, angle, length, width, forks):
        points = _fracture(rng, start, angle, length)
        n = len(points)
        t = np.linspace(0, 1, n)
        widths = width * np.minimum(smoothstep(t * 6), (1 - t) ** 0.6) * _ragged(rng, n, 4) + 0.35
        corner = np.maximum(points.min(0).astype(int) - 8, 0)
        size = np.minimum(points.max(0).astype(int) + 8, (W, H)) - corner
        if min(size) < 1:
            return
        line = np.zeros((size[1] * scale, size[0] * scale), np.uint8)
        for a, b, w in zip(points[:-1] - corner, points[1:] - corner, widths[1:], strict=True):
            ends = [tuple(np.round(p * scale * 16).astype(int).tolist()) for p in (a, b)]
            cv2.line(line, *ends, 255, max(round(w * scale), 1), cv2.LINE_AA, 4)
        box = np.s_[corner[1] : corner[1] + size[1], corner[0] : corner[0] + size[0]]
        line = cv2.resize(line, tuple(size.tolist()), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
        opening[box] = np.maximum(opening[box], line)
        for at in rng.uniform(0.25, 0.7, forks):
            turn = rng.choice([-1, 1]) * rng.uniform(0.5, 0.9)
            crack(points[int(at * n)], angle + turn, length * rng.uniform(0.2, 0.4), width * 0.5, 0)

    sizes = [(rng.uniform(420, 620), rng.uniform(3.2, 4.4), 1)] * 2
    sizes += [(rng.uniform(180, 420), rng.uniform(1.0, 2.0), rng.integers(0, 2)) for _ in range(5)]
    places = np.linspace(RIGHT + 200, W * 0.85, 7)[[1, 4, 0, 2, 3, 5, 6]]  # the bigger ones well apart
    for x, (length, width, forks) in zip(places, sizes, strict=True):
        y = ROW_START + BLOCK_H * rng.integers(2, 6)
        down = 1 if y < H * 0.45 else -1
        crack((x + rng.uniform(-110, 110), y), down * np.pi / 2 + rng.normal(0, 0.5), length, width, forks)
    return opening * smoothstep(0.72 + 0.34 * noise(rng, H, W, 55))


def stone_blocks(rng, xx, yy, jitter):
    """Even rows of rough stone. Also returns the height of plain plaster, which the smooth wall uses."""
    layers = ((420, 9), (170, 6), (70, 3.2), (28, 1.5), (11, 0.75), (4.5, 0.38), (2, 0.16))
    plaster = sum(noise(rng, H, W, size) * a for size, a in layers)
    jx = noise(rng, H, W, 160) * 7 + noise(rng, H, W, 35) * 2.5
    jy = noise(rng, H, W, 160) * 7 + noise(rng, H, W, 35) * 2.5
    row = np.floor((yy + jy - ROW_START) / BLOCK_H)
    shift = (row * 37 % 3) * BLOCK_W * 0.33 + (row % 2) * BLOCK_W * 0.5
    fx, fy = (xx + jx + shift) % BLOCK_W, (yy + jy - ROW_START) % BLOCK_H
    joint = np.minimum(np.minimum(fx, BLOCK_W - fx), np.minimum(fy, BLOCK_H - fy))
    noise(rng, H, W, 330)  # not used any more, but it keeps what follows the same
    col = np.floor((xx + jx + shift) / BLOCK_W)
    pits = -np.clip(noise(rng, H, W, 13) - 1.75, 0, 1.2) * 3.2 - np.clip(noise(rng, H, W, 34) - 2.0, 0, 1) * 5
    rng.bit_generator.advance(6589)  # an older kind of crack used these numbers; skipping them keeps the rest the same
    stain, grit = noise(rng, H, W, 90), noise(rng, H, W, 1.6)
    own = np.random.default_rng(7)  # only for the stone, so that the smooth wall stays the same
    cracks = _cracks(seed=3)

    # Stones with chipped edges, and sandy mortar lying deeper between them.
    chipped = joint + noise(own, H, W, 26) * 2.6 + noise(own, H, W, 9) * 1.5 + noise(own, H, W, 3.5) * 0.6
    stone = smoothstep((chipped - 3) / 7)
    rounded = smoothstep((chipped - 3) / 34)
    face = sum(a * (0.8 - np.abs(noise(own, H, W, size))) for size, a in ((120, 4.5), (48, 2.4), (20, 1.3), (9, 0.7)))
    face = face + sum(a * noise(own, H, W, size) for size, a in ((260, 5), (5, 0.38), (2.4, 0.26)))
    pores = np.clip(noise(own, H, W, 6) + 0.6 * noise(own, H, W, 30) - 2.1, 0, 1) * 2.6
    sand = noise(own, H, W, 3.2) * 0.45 + noise(own, H, W, 14) * 0.5
    height = (face - pores) * stone + sand * (1 - stone) + 5 * stone + 5 * rounded - blur(cracks, 0.9) * 3.5
    row_col = (row * 31 + col * 7).astype(int)
    tone = jitter[(row_col + 900) % 4096] * 0.075 + 0.05 * stain
    speckle = 0.035 * noise(own, H, W, 4) + 0.05 * grit + 0.045 * noise(own, H, W, 24)
    shade = 1 + np.clip(light(height) * 0.40, -0.55, 0.75) + (tone + speckle) * stone - 0.10 * pores
    shade = shade - 0.26 * (1 - stone) - 0.16 * (1 - rounded) - 0.62 * blur(cracks, 0.6)
    return np.clip(shade, 0.1, 2.2) * 1.06, plaster + pits * 0.5


def _grow(rng, grid, stones, seeds, widths, heights):
    """Let rectangles grow from single cells, side by side, until they have their size or touch another."""
    new = []
    for x, y in seeds:
        if not grid[y, x]:
            stones.append([x, y, x + 1, y + 1, rng.uniform(*widths) / CELL, rng.uniform(*heights) / CELL])
            new.append(len(stones))
            grid[y, x] = len(stones)
    growing = True
    while growing:
        growing = False
        for number in rng.permutation(new):
            x0, y0, x1, y1, width, height = stones[number - 1]
            for side in rng.permutation(4):
                if (x1 - x0 >= width) if side < 2 else (y1 - y0 >= height):
                    continue
                strip = [np.s_[y0:y1, x0 - 1], np.s_[y0:y1, x1], np.s_[y0 - 1, x0:x1], np.s_[y1, x0:x1]][side]
                at_border = [x0 == 0, x1 == grid.shape[1], y0 == 0, y1 == grid.shape[0]][side]
                if at_border or grid[strip].any():
                    continue
                grid[strip] = number
                x0, x1, y0, y1 = x0 - (side == 0), x1 + (side == 1), y0 - (side == 2), y1 + (side == 3)
                growing = True
            stones[number - 1][:4] = x0, y0, x1, y1


def _fit_stones(rng):
    """A coarse map with a stone number in every cell: big stones first, then smaller ones fitted around them.

    There is no grid behind it, so no joint runs through the whole wall.
    """
    rows, columns = H // CELL + 2 * MARGIN, W // CELL + 2 * MARGIN
    grid, stones = np.zeros((rows, columns), np.int32), []
    for widths, heights, apart, tries in (((520, 860), (220, 330), 1.5, 900), ((280, 560), (125, 220), 0.72, 5000)):
        seeds, rx, ry = [], np.mean(widths) / CELL * apart, np.mean(heights) / CELL * apart
        for _ in range(tries):
            x, y = rng.integers(0, columns), rng.integers(0, rows)
            if grid[max(y - 7, 0) : y + 8, max(x - 9, 0) : x + 10].any():
                continue
            if all(((x - sx) / rx) ** 2 + ((y - sy) / ry) ** 2 > 1 for sx, sy in seeds):
                seeds.append((x, y))
        _grow(rng, grid, stones, seeds, widths, heights)
    while True:  # small stones in the holes, the biggest hole first
        room = cv2.distanceTransform(np.pad((grid == 0).astype(np.uint8), 1), cv2.DIST_C, 3)[1:-1, 1:-1]
        if room.max() < 4.5:
            break
        y, x = np.unravel_index(room.argmax(), room.shape)
        _grow(rng, grid, stones, [(x, y)], (90, 420), (90, 260))
    for number, (x0, y0, x1, y1, *_) in enumerate(stones, 1):
        if min(x1 - x0, y1 - y0) < 12:
            grid[grid == number] = 0  # a sliver: its neighbours get the room
    nearest = ndimage.distance_transform_edt(grid == 0, sampling=(1.3, 1), return_distances=False, return_indices=True)
    return grid[tuple(nearest)]


def _place_stones(rng, xx, yy):
    """For every point: how far it lies inside its stone, which stone that is, and how low in it (0 to 1)."""
    stone_rng = np.random.default_rng(5)
    grid = _fit_stones(stone_rng)
    px = xx + noise(rng, H, W, 420) * 13 + noise(rng, H, W, 110) * 4
    py = yy + noise(rng, H, W, 420) * 13 + noise(rng, H, W, 110) * 4
    row = np.clip((py / CELL + MARGIN).astype(int), 0, grid.shape[0] - 1)
    column = np.clip((px / CELL + MARGIN).astype(int), 0, grid.shape[1] - 1)
    number = cv2.medianBlur(grid[row, column].astype(np.uint16), 5).astype(np.int32)
    inside, low = np.full((H, W), -60, np.float32), np.full((H, W), 0.5, np.float32)
    for k, found in enumerate(ndimage.find_objects(number), 1):
        if found is None:
            continue
        top, bottom = max(found[0].start - 3, 0), min(found[0].stop + 3, H)
        left, right = max(found[1].start - 3, 0), min(found[1].stop + 3, W)
        box = np.s_[top:bottom, left:right]
        own = number[box] == k
        h, w = own.shape
        y, x = np.mgrid[0:h, 0:w].astype(np.float32)

        # Every side gets its own small tilt and moves in a little, so that no stone is a perfect rectangle.
        kept, tilt = own, stone_rng.normal(0, 0.015)
        sides = ((0, h / 2, 1, 0, left == 0), (w, h / 2, -1, 0, right == W), (w / 2, 0, 0, 1, top == 0), (w / 2, h, 0, -1, bottom == H))
        for cx, cy, nx, ny, outside in sides:
            angle, moved = tilt + stone_rng.normal(0, 0.03), stone_rng.uniform(-4, 9)
            if not outside:
                cos, sin = np.cos(angle), np.sin(angle)
                kept = kept & ((x - cx) * (nx * cos - ny * sin) + (y - cy) * (nx * sin + ny * cos) > moved)

        depth = cv2.distanceTransform(np.pad(kept.astype(np.uint8), 1, mode="edge"), cv2.DIST_L2, 5) - stone_rng.uniform(4, 8)
        radius = min(stone_rng.uniform(12, 34), depth.max() * 0.6)
        if radius < 5:
            continue
        core = (depth >= radius).astype(np.uint8)  # measured from here, the corners come out round
        rounded = np.where(core, depth, radius - cv2.distanceTransform(1 - core, cv2.DIST_L2, 5))[1:-1, 1:-1]
        inside[box] = np.where(own, rounded, inside[box])
        low[box] = np.where(own, y / h, low[box])
    return inside, number, low


def _within_one_stone(cracks, number):
    """Keep each crack only in the stone that has most of it."""
    parts, _ = ndimage.label(cv2.dilate((cracks > 0.05).astype(np.uint8), np.ones((15, 15))))
    for k, box in enumerate(ndimage.find_objects(parts), 1):
        part = parts[box] == k
        most = np.bincount(number[box][part], cracks[box][part]).argmax()
        cracks[box] *= np.where(part, number[box] == most, 1)
    return cracks


def _strokes(values, softness):
    """Soft steps instead of a smooth change, like strokes of a broad brush."""
    return np.floor(values) + smoothstep((values - np.floor(values) - 0.5) / softness + 0.5)


def painted_rough(xx, yy, rough=1.2):
    """Imperfect blocks in the style of painted game art, with a surface that is more like rock when `rough` is higher."""
    rng, rock_rng = np.random.default_rng(2), np.random.default_rng(77)

    def n(*size):
        return noise(rng, H, W, *size)

    def rock(size):
        return noise(rock_rng, H, W, size)

    inside, number, low = _place_stones(rng, xx, yy)
    bitten = inside - np.clip(n(90) - 0.9, 0, 1.2) * 13 - np.clip(n(34) - 1.1, 0, 1.2) * 7  # pieces broken off the edge
    edge = blur(bitten + n(20) * 1.6 + (rock(9) * 1.3 + rock(4) * 0.6) * rough, 1.0)
    stone = smoothstep(edge / 6)
    bevel = np.clip(17 + (n(80) * 0.8 + n(28) * 0.6) * 9 + n(11) * 1.5, 6, 46)  # how wide the sloping edge is
    flat = smoothstep((edge - bevel) / 5)
    gy, gx = np.gradient(blur(bitten, 7))
    facing = np.clip(gy * 0.9 + gx * 0.45, -1, 1)  # 1 where the edge faces the light

    brush = _strokes(n(170, 110) * 1.5 + n(50, 34) * 0.45, 0.45) * 0.065 + _strokes(n(70, 46) * 1.3, 0.5) * 0.032
    brush = brush + 0.018 * n(7, 4)
    face = 1.02 + rng.uniform(-0.17, 0.16, 2000)[number] + brush + (0.5 - low) * 0.17
    slope = face * (1 + np.where(facing > 0, facing * 0.26, facing * 0.42)) + _strokes(n(40) * 1.2, 0.5) * 0.04
    shade = slope * (1 - flat) + face * flat

    # Light caught by both rims of the sloping edge, broken up as if painted by hand.
    shade = shade + np.exp(-(((edge - bevel - 1) / 3.2) ** 2)) * np.clip(facing - 0.15, 0, 1) * 0.42 * smoothstep(0.55 + 0.6 * n(50))
    shade = shade + np.exp(-(((edge - 5) / 3.5) ** 2)) * np.clip(facing - 0.2, 0, 1) * 0.26 * smoothstep(0.5 + 0.6 * n(36))
    shade = shade - np.exp(-(((edge - bevel) / 7) ** 2)) * np.clip(-facing, 0, 1) * 0.10

    surface = sum(a * (0.8 - np.abs(rock(size))) for size, a in ((95, 5.5), (42, 3.0), (19, 1.5), (9, 0.75)))
    surface = surface + 0.34 * rock(4.5) + 0.2 * rock(2.2)
    pits = np.clip(rock(7) + 0.7 * rock(34) - 2.0, 0, 1) * 2.6
    grain = 0.022 * rock(1.7) + 0.028 * rock(4) + 0.03 * rock(22)
    shade = shade + rough * (np.clip(light(surface - pits) * 0.30, -0.34, 0.40) + grain - 0.09 * pits)

    cracks = blur(_within_one_stone(_cracks(seed=29), number), 0.9) * 1.5 * stone
    shade = shade * (1 - 0.6 * np.clip(cracks, 0, 1)) + 0.20 * np.clip(np.roll(cracks, (3, 2), (0, 1)) - cracks, 0, 1)
    shade = (0.27 + 0.03 * n(40)) * (1 - stone) + shade * stone  # dark gaps between the stones
    shade = shade * (1 - 0.25 * (1 - smoothstep((edge + 2) / 26)))
    return (np.clip(shade, 0.08, 2.2) * 1.04).astype(np.float32)
