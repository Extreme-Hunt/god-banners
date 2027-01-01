"""Everything that is the same on every banner: cloth, stitching and wall.

All randomness comes from one seeded generator, so the folds, stitches and
cracks are identical on every banner. The ORDER of the random draws decides how
they look: adding, removing or moving one changes the whole set.
"""

from types import SimpleNamespace

import numpy as np

from .layout import CENTRE, HALF, HEIGHT as H, LEFT, RIGHT, SIDE_END, TIP, WIDTH as W
from .ops import blur, light, noise, smoothstep
from .walls import painted_rough, stone_blocks

SEED = 21


def _folds(rng, xx, yy):
    u = (xx - CENTRE) / HALF
    drift = noise(rng, H, W, 900, 700) * 0.10
    fold = np.zeros_like(u)
    for k, a in ((2.3, 1.0), (4.1, 0.55), (7.3, 0.28)):
        fold += a * np.sin(np.pi * k * (u + drift * (1 + 0.3 * k / 4)) + rng.uniform(0, 6.28))
    return u, fold / 1.2 * smoothstep(0.45 + yy / H) + 0.25 * noise(rng, H, W, 260, 520)


def _weave(rng, xx, yy, u, fold, thread=8.0):
    """Over-under threads, plus the occasional thicker one (slub)."""
    bx = xx + fold * 3 + noise(rng, H, W, 120) * 1.3
    by = yy + 4 * np.sin(u * 2.2) + noise(rng, H, W, 120) * 1.3 + fold * 2
    ix, iy = np.floor(bx / thread), np.floor(by / thread)
    fx, fy = bx / thread - ix - 0.5, by / thread - iy - 0.5
    jitter = rng.standard_normal(4096).astype(np.float32)
    vx, vy = jitter[ix.astype(int) % 4096], jitter[(iy.astype(int) + 1777) % 4096]
    over = (ix + iy) % 2 == 0
    warp = np.sqrt(np.clip(1 - (fx * 2) ** 2, 0, 1)) * (0.62 + 0.38 * np.cos(np.pi * fy))
    weft = np.sqrt(np.clip(1 - (fy * 2) ** 2, 0, 1)) * (0.62 + 0.38 * np.cos(np.pi * fx))
    fibre = np.where(over, noise(rng, H, W, 1.5, 7), noise(rng, H, W, 7, 1.5))
    weave = (np.where(over, warp, weft) - 0.62) * 0.62 + 0.07 * fibre + np.where(over, vx, vy) * 0.055
    slub = np.clip(noise(rng, H, W, 60, 3) - 2.1, 0, 2) * 0.10 + np.clip(noise(rng, H, W, 3, 60) - 2.1, 0, 2) * 0.10
    return weave, slub, jitter


def _diamonds(rng, xx, yy, hem):
    """The tone-on-tone diamond pattern of the detailed cloth."""
    p = HALF * 2 / 5
    du, dv = (xx - CENTRE) / p, (yy - SIDE_END) / p * 0.72
    a1, a2 = (du + dv) % 1 - 0.5, (du - dv) % 1 - 0.5
    edge = np.minimum(0.5 - np.abs(a1), 0.5 - np.abs(a2))
    line = smoothstep((0.055 - edge) / 0.02) + smoothstep(1 - np.abs(edge - 0.10) / 0.012) * 0.7
    r, angle = np.hypot(a1, a2), np.arctan2(a2, a1)
    petal = smoothstep((0.20 * np.abs(np.cos(2 * angle)) + 0.045 - r) / 0.02) - smoothstep((0.05 - r) / 0.015) * 0.8
    pattern = np.clip(line + petal, 0, 1) * smoothstep((hem - 66) / 8)
    pattern *= 0.55 + 0.45 * smoothstep(0.62 + 0.30 * noise(rng, H, W, 150))
    return blur(pattern, 1.6)


def _stitches(rng, xx, yy, step=26.4):
    """Cross stitches along the hem: (thread shading, height)."""
    shade, height = np.zeros((H, W), np.float32), np.zeros((H, W), np.float32)
    points = []
    y = SIDE_END - 28
    while y > -20:
        points += [(LEFT + 27, y), (RIGHT - 27, y)]
        y -= step
    n = int(HALF / step)
    for i in range(1, 2 * n):
        x = LEFT + 27 + (2 * HALF - 54) * i / (2 * n)
        points.append((x, SIDE_END + (TIP - SIDE_END) * (1 - abs(x - CENTRE) / HALF) - 29))
    for px, py in points:
        a = rng.normal(0, 0.07)
        radius = 9.5 + rng.normal(0, 0.5)
        y0, y1, x0, x1 = int(max(py - 18, 0)), int(max(py + 18, 0)), int(px - 18), int(px + 18)
        if y1 <= y0:
            continue
        box = np.s_[y0:y1, x0:x1]
        dx, dy = xx[box] - px, yy[box] - py
        rx, ry = dx * np.cos(a) + dy * np.sin(a), -dx * np.sin(a) + dy * np.cos(a)
        for layer, (along, across) in enumerate(((rx, ry), (ry, rx))):
            taper = 1 - 0.35 * (np.abs(along) / radius) ** 2
            body = np.sqrt(np.clip(1 - (across / (3.5 * taper)) ** 2, 0, 1)) * (np.abs(along) < radius)
            strand = 0.75 + 0.25 * np.sin((along + across * 1.4) * 2 * np.pi / 4.2)
            top = body * (1 + 0.35 * layer) * taper
            higher = top > height[box]
            height[box] = np.where(higher, top, height[box])
            shade[box] = np.where(higher, smoothstep(body * 3) * strand, shade[box])
    return shade, height


def build_scene(back):
    """Compute the shared layers on top of a backdrop, from `backdrop.draw` or `zaros.read`."""
    rng = np.random.default_rng(SEED)
    yy, xx = np.mgrid[:H, :W].astype(np.float32)

    # Distance inwards from the cloth's edge: `edge` is slightly frayed, `hem` exact.
    wobble = noise(rng, H, W, 60) * 1.2 + noise(rng, H, W, 9) * 0.5
    bottom = SIDE_END + (TIP - SIDE_END) * (1 - np.abs(xx - CENTRE) / HALF)
    edge = np.minimum(np.minimum(xx - LEFT, RIGHT - xx), (bottom - yy) * 0.97) + wobble
    hem = np.minimum(np.minimum(xx - LEFT, RIGHT - xx), bottom - yy)
    cloth = np.clip(edge + 0.5, 0, 1)

    u, fold = _folds(rng, xx, yy)
    weave, slub, jitter = _weave(rng, xx, yy, u, fold)
    diamonds = _diamonds(rng, xx, yy, hem)

    cord = np.sqrt(np.clip(1 - ((edge - 7) / 7) ** 2, 0, 1))
    twist = 0.5 + 0.5 * np.sin((xx + yy + np.where(xx > CENTRE, -2 * xx, 0)) * 2 * np.pi / 15)
    braid = np.clip(1 - (np.abs(hem - 54) / 6) ** 2, 0, 1)
    braid = braid * (0.45 + 0.55 * np.abs(np.sin(np.where(yy > SIDE_END - 54, xx, yy) * np.pi / 13 + np.sign(hem - 54) * 0.8)))
    stitch, stitch_height = _stitches(rng, xx, yy)

    mottling = noise(rng, H, W, 45)
    diamond_light = light(diamonds * 3.2) * 0.12
    relief = light(fold * 26) * 0.52 + diamond_light + light(cord * 7) * 0.20 + light(blur(braid, 1) * 3) * 0.25
    cloth_detailed = 1 + weave * (1 - 0.7 * smoothstep(cord * 2)) + slub + np.clip(relief, -0.45, 0.5)
    cloth_detailed = cloth_detailed + 0.24 * diamonds + 0.05 * mottling
    cloth_clean = 1 + weave * 0.42 + slub * 0.6 + (back.cloth_texture - 1) * 0.9 * smoothstep((hem - 40) / 8)
    cloth_clean = cloth_clean + 0.12 * light(fold * 26) + 0.03 * mottling

    wall_blocks, plaster = stone_blocks(rng, xx, yy, jitter)
    wall_smooth = 1 + (back.wall_texture - 1) * 0.75 + np.clip(light(plaster) * 0.17, -0.3, 0.4)
    wall_smooth = np.clip(wall_smooth + 0.02 * noise(rng, H, W, 1.6), 0.2, 2)

    hammered = blur(noise(rng, H, W, 22), 2) * 1.1 + noise(rng, H, W, 8) * 0.35 + noise(rng, H, W, 3) * 0.12
    grain = rng.normal(0, 0.0022, (H, W, 1)).astype(np.float32)

    scene = SimpleNamespace(
        yy=yy, edge=edge, cloth=cloth, weave=weave,
        cloth_shade={"clean": cloth_clean, "detailed": cloth_detailed},
        wall_shade={"smooth": wall_smooth, "stone_blocks": wall_blocks, "painted_rough": painted_rough(xx, yy)},
        diamonds=0.24 * diamonds + diamond_light,
        cord=cord, cord_twist=cord * (0.55 + 0.45 * twist), braid=braid,
        stitch=stitch, stitch_height=stitch_height,
        stitch_shadow=np.roll(blur((stitch_height > 0.1).astype(np.float32), 2.5), (3, 2), (0, 1)),
        cloth_shadow=np.roll(blur(cloth, 16), (14, 16), (0, 1)),
        hammered=hammered, grain=grain,
        cloth_light=back.cloth_light,
        wall_light=back.wall_light,
    )
    if back.cloth_in_wall:
        scene.wall_only = (hem < -14).astype(np.float32)  # where the wall is not hidden by that cloth
    return scene
