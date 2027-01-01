"""Command line: list the banners, render them, update everything made from a full set, or add a symbol."""

import argparse
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2

from . import gallery
from .branch import BRANCH, save_branch
from .files import Problem, read_picture, read_symbol, replacing, write_image
from .settings import GROUPS, ROOT, STYLES, SYMBOLS, THREAD, WALLS, check_name, load_symbols, symbol_path

TEMPLATES = {"own": ROOT / ".cache" / "template.npz", "zaros": ROOT / ".cache" / "template_zaros.npz"}

BLANK_CLOTH, BLANK_WALL = (120, 118, 114), (96, 94, 90)  # neutral grey for the blank template


def output_path(folder, name, wall, style, kind="png"):
    return Path(folder) / wall / style / f"{name}_banner.{kind}"


def colour(text):
    parts = text.split(",")
    if len(parts) != 3 or not all(p.strip().isdecimal() and int(p) <= 255 for p in parts):
        raise argparse.ArgumentTypeError("use three numbers from 0 to 255, such as 226,186,72")
    return [int(p) for p in parts]


def cmd_list(_args):
    print("\n".join(sorted(load_symbols())))


def _outdated(path, template):
    """Whether a picture of the blank template is missing or older than the template itself."""
    return not (path.exists() and template.exists() and path.stat().st_mtime >= template.stat().st_mtime)


def save_blank(scene, folder, walls, replace, template="own", kind="png"):
    """Save pictures of the empty template, one for each wall."""
    from . import render as r

    for wall in walls:
        path = folder / f"blank_template_{'' if template == 'own' else template + '_'}{wall}.{kind}"
        if replace or _outdated(path, TEMPLATES[template]):
            write_image(path, r.render(scene, r.tones(scene, BLANK_CLOTH, BLANK_WALL), None, wall, "clean"))
            print(path, flush=True)


def _choose_names(args, symbols):
    if args.all == bool(args.names):
        raise Problem("Name at least one banner, or use --all (not both).")
    names = sorted(symbols) if args.all else list(dict.fromkeys(args.names))
    if unknown := [n for n in names if n not in symbols]:
        raise Problem(f"Not in symbols.toml: {', '.join(unknown)}. Run 'runescape-banners list' to see the names.")
    return names


def _check_files(args, names, kinds):
    """Find problems before the slow work starts."""
    if missing := [n for n in names if not (SYMBOLS / f"{n}.png").exists()]:
        raise Problem(f"No symbol in {SYMBOLS} for: {', '.join(missing)}. Make one with 'runescape-banners add-symbol'.")
    taken = [p for n in names for w, s in kinds if (p := output_path(args.out, n, w, s, args.format)).exists()]
    if taken and not args.force:
        shown = ", ".join(str(p.relative_to(args.out)) for p in taken[:5])
        more = f" and {len(taken) - 5} more" if len(taken) > 5 else ""
        raise Problem(f"Already in {args.out}: {shown}{more}. Use --force to replace them, or another --out folder.")


def cmd_render(args):
    symbols = load_symbols()
    names = _choose_names(args, symbols)
    styles = STYLES if args.style == "all" else (args.style,)
    kinds = [(w, s) for w in WALLS if args.wall in (w, "all") for s in WALLS[w] if s in styles]
    if not kinds:
        raise Problem(f"The {args.wall} banner only comes in: {', '.join(WALLS[args.wall])}.")
    _check_files(args, names, kinds)

    # imported here so that mistakes are reported without waiting for them to load
    from . import render as r
    from .template import get_scene

    scene = get_scene(TEMPLATES[args.template], args.template, args.new_template)
    save_blank(scene, args.out, dict(kinds), args.force, args.template, args.format)
    for name in names:
        symbol = symbols[name]
        colours = r.tones(scene, symbol["cloth"], symbol["wall"], symbol.get("cloth_low"))
        for style in styles:
            placed = r.place_symbol(symbol_path(name, style))
            for wall in [w for w, s in kinds if s == style]:
                path = output_path(args.out, name, wall, style, args.format)
                write_image(path, r.render(scene, colours, placed, wall, style, symbol.get("thread_apart", r.THREAD_APART)))
                print(path, flush=True)


def _full_set(folder, symbols):
    """Every banner as (name, wall, style), with its file."""
    banners = {(n, w, s): output_path(folder, n, w, s) for n in symbols for w in WALLS for s in WALLS[w]}
    if missing := [str(p.relative_to(folder)) for p in banners.values() if not p.is_file()]:
        raise Problem(f"{folder} is not a full set: {len(missing)} missing, such as {missing[0]}. Use 'render --all' first.")
    return banners


def cmd_update(args):
    """Everything made from the finished banners, so that it always fits together."""
    symbols = load_symbols()
    banners = _full_set(args.folder, symbols)
    with tempfile.TemporaryDirectory() as scratch, ThreadPoolExecutor(8) as pool:

        def save_copy(png, picture):
            """The branch gets WebP copies: as PNG the full set is too large to put online."""
            file = png.relative_to(args.folder).with_suffix(".webp")
            write_image(Path(scratch) / file, picture)
            return file

        def save_banner(item):
            (name, wall, style), path = item
            banner = read_picture(path)
            write_image(gallery.PREVIEWS / wall / style / f"{name}.webp", gallery.preview(banner))
            return save_copy(path, banner), gallery.tile(banner)

        made = dict(zip(banners, pool.map(save_banner, banners.items()), strict=True))
        files = [file for file, _ in made.values()]
        files += pool.map(lambda png: save_copy(png, read_picture(png)), args.folder.glob("blank_template_*.png"))
        for wall in WALLS:
            for style in WALLS[wall]:
                path = args.folder / f"overview_{wall}_{style}.png"
                picture = gallery.overview(symbols, {name: made[name, wall, style][1] for name in symbols})
                write_image(path, picture)
                files.append(save_copy(path, picture))
        for group in GROUPS:
            with replacing(gallery.PAGES / f"{group}.md") as file:
                file.write(gallery.page(symbols, group).encode())
        changed = save_branch(ROOT, scratch, files)
    print(f"Updated the overviews in {args.folder}, and the gallery and its previews in {gallery.PAGES.parent}")
    if changed:
        print(f"The {BRANCH} branch now has one commit with these {len(files)} pictures.")
    else:
        print(f"The {BRANCH} branch already has exactly these {len(files)} pictures.")


def cmd_add_symbol(args):
    from .symbols import cut_symbol

    check_name(args.name)
    path = SYMBOLS / f"{args.name}.png"
    if path.exists() and not args.force:
        raise Problem(f"{path} already exists. Use --force to replace it, or another name.")
    try:
        cutout = cut_symbol(read_symbol(args.image), args.colour)
    except cv2.error as error:  # such as an image that is far too large, or a single line of pixels
        raise Problem(f"{args.image} has a size or shape this tool cannot use.") from error
    write_image(path, cutout)
    print(f"Saved {path}")
    if (sewn := THREAD / path.name).exists():
        print(f"The embroidered style still uses {sewn}. Replace or delete that one too if it no longer fits.")
    if args.name not in load_symbols():
        label = args.name.replace("_", " ")
        print(f'Now add it to symbols.toml, with colours you like:\n\n[{args.name}]\nlabel = "{label}"\ngroup = "gods"')
        print("cloth = [120, 90, 70]\nwall = [110, 95, 75]")


def build_parser():
    parser = argparse.ArgumentParser(prog="runescape-banners", description="Renders matching RuneScape banners.")
    sub = parser.add_subparsers(required=True)

    p = sub.add_parser("list", help="show every banner in symbols.toml")
    p.set_defaults(run=cmd_list)

    p = sub.add_parser("render", help="render banners")
    p.add_argument("names", nargs="*", help="names from symbols.toml")
    p.add_argument("--all", action="store_true", help="render every banner")
    p.add_argument("--wall", choices=(*WALLS, "all"), default="all", help="the wall; basic has plain cloth too (default: all)")
    p.add_argument("--style", choices=(*STYLES, "all"), default="all", help="how the symbol is made (default: all)")
    p.add_argument("--out", type=Path, default=Path("out"), help="folder to write to (default: out)")
    p.add_argument("--format", choices=("png", "webp"), default="png", help="png is exact, webp is much smaller (default: png)")
    p.add_argument("--force", action="store_true", help="replace banners that already exist")
    template_help = "own: drawn by this tool (default); zaros: light and texture from the original Zaros banner"
    p.add_argument("--template", choices=TEMPLATES, default="own", help=template_help)
    p.add_argument("--new-template", action="store_true", help="make the blank template again instead of using the saved one")
    p.set_defaults(run=cmd_render)

    update_help = f"make the gallery, previews and overviews from a full set, and put the set on the {BRANCH} branch"
    p = sub.add_parser("update", help=update_help)
    p.add_argument("folder", type=Path, help="folder with PNG files made with 'render --all'")
    p.set_defaults(run=cmd_update)

    p = sub.add_parser("add-symbol", help="turn an image with a transparent background into a symbol")
    p.add_argument("name")
    p.add_argument("image", type=Path)
    p.add_argument("--colour", type=colour, help="make bevelled relief in this colour (R,G,B); leave out to keep the artwork")
    p.add_argument("--force", action="store_true", help="replace a symbol that already exists")
    p.set_defaults(run=cmd_add_symbol)
    return parser


def main(argv=None):
    sys.stdout.reconfigure(errors="backslashreplace")  # a folder name the console cannot show is no reason to stop
    args = build_parser().parse_args(argv)
    try:
        args.run(args)
    except (Problem, OSError) as error:
        sys.exit(f"Error: {error}")
