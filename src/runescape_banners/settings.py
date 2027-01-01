"""The list of banners: their names and colours in symbols.toml and their symbols in assets."""

import re
import tomllib
from pathlib import Path

from .files import Problem

ROOT = Path(__file__).resolve().parents[2]
SETTINGS = ROOT / "symbols.toml"
SYMBOLS = ROOT / "assets" / "symbols"
THREAD = ROOT / "assets" / "thread"  # simpler artwork for symbols that do not sew well

STYLES = ("clean", "embroidered", "metallic")  # how the symbol is made
WALLS = {"basic": ("clean",), "smooth": STYLES, "stone_blocks": STYLES, "painted_rough": STYLES}  # and the styles each one has
GROUPS = ("gods", "houses", "clans", "tribes")
COLOURS = {"cloth", "wall", "cloth_low"}


def check_name(name):
    """Names become file names and symbols.toml headings, so only plain characters are allowed."""
    if not re.fullmatch(r"[A-Za-z0-9_-]+", name):
        raise Problem(f"'{name}' cannot be used as a name. Use only letters A-Z, numbers, - and _.")


def _is_number(value, low, high):
    return type(value) in (int, float) and low <= value <= high


def _check(name, symbol):
    check_name(name)
    if not isinstance(symbol, dict):
        raise Problem(f"symbols.toml: '{name}' needs to be a [{name}] section.")
    if missing := {"label", "group", "cloth", "wall"} - set(symbol):
        raise Problem(f"symbols.toml: [{name}] has no {' or '.join(sorted(missing))}.")
    if unknown := set(symbol) - COLOURS - {"label", "group", "thread_apart"}:
        raise Problem(f"symbols.toml: [{name}] has an unknown setting: {', '.join(sorted(unknown))}.")
    if not (isinstance(symbol["label"], str) and re.fullmatch(r"[^\s|\[\]<>]([^\n|\[\]<>]*[^\s|\[\]<>])?", symbol["label"])):
        raise Problem(f'symbols.toml: label of [{name}] needs to be a plain name, such as "{name.replace("_", " ")}".')
    if symbol["group"] not in GROUPS:
        raise Problem(f"symbols.toml: group of [{name}] needs to be one of: {', '.join(GROUPS)}.")
    for key in COLOURS & set(symbol):
        value = symbol[key]
        if not (isinstance(value, list) and len(value) == 3 and all(_is_number(c, 0, 255) for c in value)):
            raise Problem(f"symbols.toml: {key} of [{name}] needs three numbers from 0 to 255, such as [226, 186, 72].")
    if not _is_number(symbol.get("thread_apart", 0), 0, 1000):
        raise Problem(f"symbols.toml: thread_apart of [{name}] needs to be a number, 0 or higher.")


def load_symbols():
    try:
        symbols = tomllib.loads(SETTINGS.read_text("utf-8-sig"))
    except (tomllib.TOMLDecodeError, UnicodeDecodeError) as error:
        raise Problem(f"symbols.toml has a mistake in it: {error}") from error
    for name, symbol in symbols.items():
        _check(name, symbol)
    if len({name.lower() for name in symbols}) < len(symbols):  # Windows would save them to the same file
        raise Problem("symbols.toml: two names only differ in capital letters. Rename one of them.")
    return symbols


def in_group(symbols, group):
    """The names in one group, in the order people see them."""
    return sorted((n for n in symbols if symbols[n]["group"] == group), key=lambda n: (symbols[n]["label"].lower(), n))


def symbol_path(name, style):
    sewn = THREAD / f"{name}.png"
    return sewn if style == "embroidered" and sewn.exists() else SYMBOLS / f"{name}.png"
