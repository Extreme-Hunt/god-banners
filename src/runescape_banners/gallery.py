"""The gallery: a page for each group, small previews of every banner, and overviews with all of them in one picture."""

import cv2
import numpy as np

from .settings import GROUPS, ROOT, STYLES, WALLS, in_group

PAGES = ROOT / "docs" / "gallery"
PREVIEWS = ROOT / "docs" / "previews"
ONLINE = "https://github.com/Extreme-Hunt/runescape-banners/blob/banners"

TITLES = {  # of the page, and of the column with the names
    "gods": ("Gods and other powers", "Name"),
    "houses": ("Vampyre houses", "House"),
    "clans": ("Elven clans", "Clan"),
    "tribes": ("Goblin tribes", "Tribe"),
}
LOOKS = {
    "basic": "Plain cloth on a smooth wall, close to the original banners.",
    "smooth": "A soft, plain wall behind rich, folded cloth.",
    "stone_blocks": "Rough stone in even rows, with a few thin cracks, behind rich, folded cloth.",
    "painted_rough": "Imperfect long and square blocks without a grid, in the style of painted game art,\n"
    "with a rocky surface, behind rich, folded cloth.",
}
ACROSS = 7  # banners next to each other in an overview


def preview(banner):
    """The whole cloth and some of the wall, so that the symbol is not tiny."""
    return cv2.resize(banner[:1700, :2400], (480, 340), interpolation=cv2.INTER_AREA)


def tile(banner):
    """The part around the symbol, for an overview."""
    return cv2.resize(banner[440:1240, 160:1360], (360, 240), interpolation=cv2.INTER_AREA)


def overview(symbols, tiles):
    """Put the tiles (by name) in rows. Every group starts on a new row."""
    rows = []
    for group in GROUPS:
        row = [tiles[name] for name in in_group(symbols, group)]
        row += [np.zeros((240, 360, 3), np.uint8)] * (-len(row) % ACROSS)
        rows += [np.hstack(row[i : i + ACROSS]) for i in range(0, len(row), ACROSS)]
    return np.vstack(rows)


def _row(*cells):
    return f"| {' | '.join(cells)} |"


def _table(symbols, group, wall):
    def cell(name, style):
        look = wall.replace("_", " ") + ("" if wall == "basic" else f", {style}")
        picture = f"../previews/{wall}/{style}/{name}.webp"
        return f"[![{symbols[name]['label']}, {look}]({picture})]({ONLINE}/{wall}/{style}/{name}_banner.webp)"

    headings = ["Basic"] if wall == "basic" else [style.capitalize() for style in STYLES]
    lines = [_row(TITLES[group][1], *headings), "|---" * (len(headings) + 1) + "|"]
    return lines + [_row(symbols[name]["label"], *(cell(name, style) for style in WALLS[wall])) for name in in_group(symbols, group)]


def page(symbols, group):
    others = " · ".join(title if g == group else f"[{title}]({g}.md)" for g, (title, _) in TITLES.items())
    walls = [(wall, wall.replace("_", " ").capitalize()) for wall in WALLS]
    jumps = " · ".join(f"[{title}](#{wall.replace('_', '-')})" for wall, title in walls)
    lines = [f"# {TITLES[group][0]}", "", f"[Back to the start](../../README.md) · {others}", ""]
    lines += ["Click a preview to see the whole banner at full size.", "", f"Walls: {jumps}"]
    for wall, title in walls:
        lines += ["", f"## {title}", "", LOOKS[wall], "", *_table(symbols, group, wall)]
    return "\n".join(lines) + "\n"
