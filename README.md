# RuneScape banners

Renders a matching set of RuneScape banners: the gods and a few other powers, the vampyre houses,
the elven clans and the goblin tribes. Every banner is 3840x1968 pixels,
with the cloth, stitching and symbol in exactly the same place.

| Clean | Embroidered | Metallic |
|---|---|---|
| [![Guthix, painted rough, clean](docs/previews/painted_rough/clean/Guthix.webp)](https://github.com/Extreme-Hunt/runescape-banners/blob/banners/painted_rough/clean/Guthix_banner.webp) | [![Saradomin, stone blocks, embroidered](docs/previews/stone_blocks/embroidered/Saradomin.webp)](https://github.com/Extreme-Hunt/runescape-banners/blob/banners/stone_blocks/embroidered/Saradomin_banner.webp) | [![Zamorak, painted rough, metallic](docs/previews/painted_rough/metallic/Zamorak.webp)](https://github.com/Extreme-Hunt/runescape-banners/blob/banners/painted_rough/metallic/Zamorak_banner.webp) |
| [![Trahaearn, smooth, clean](docs/previews/smooth/clean/Clan_Trahaearn.webp)](https://github.com/Extreme-Hunt/runescape-banners/blob/banners/smooth/clean/Clan_Trahaearn_banner.webp) | [![Ekeleshuun, painted rough, embroidered](docs/previews/painted_rough/embroidered/Tribe_Ekeleshuun.webp)](https://github.com/Extreme-Hunt/runescape-banners/blob/banners/painted_rough/embroidered/Tribe_Ekeleshuun_banner.webp) | [![Drakan, stone blocks, metallic](docs/previews/stone_blocks/metallic/House_Drakan.webp)](https://github.com/Extreme-Hunt/runescape-banners/blob/banners/stone_blocks/metallic/House_Drakan_banner.webp) |

## Gallery

Every banner, with a preview:

- [Gods and other powers](docs/gallery/gods.md)
- [Vampyre houses](docs/gallery/houses.md)
- [Elven clans](docs/gallery/clans.md)
- [Goblin tribes](docs/gallery/tribes.md)

There are ten banners for every symbol. The symbol is made in three ways:

- `clean`: smooth and simple
- `embroidered`: sewn in thread
- `metallic`: polished metal

Each of those comes on three walls: `smooth`, `stone_blocks` and `painted_rough`. There is also
a `basic` banner, with plain cloth and a clean symbol.

All symbols in one picture:

| Wall | Overviews |
|---|---|
| Basic | [clean](https://github.com/Extreme-Hunt/runescape-banners/blob/banners/overview_basic_clean.webp) |
| Smooth | [clean](https://github.com/Extreme-Hunt/runescape-banners/blob/banners/overview_smooth_clean.webp) · [embroidered](https://github.com/Extreme-Hunt/runescape-banners/blob/banners/overview_smooth_embroidered.webp) · [metallic](https://github.com/Extreme-Hunt/runescape-banners/blob/banners/overview_smooth_metallic.webp) |
| Stone blocks | [clean](https://github.com/Extreme-Hunt/runescape-banners/blob/banners/overview_stone_blocks_clean.webp) · [embroidered](https://github.com/Extreme-Hunt/runescape-banners/blob/banners/overview_stone_blocks_embroidered.webp) · [metallic](https://github.com/Extreme-Hunt/runescape-banners/blob/banners/overview_stone_blocks_metallic.webp) |
| Painted rough | [clean](https://github.com/Extreme-Hunt/runescape-banners/blob/banners/overview_painted_rough_clean.webp) · [embroidered](https://github.com/Extreme-Hunt/runescape-banners/blob/banners/overview_painted_rough_embroidered.webp) · [metallic](https://github.com/Extreme-Hunt/runescape-banners/blob/banners/overview_painted_rough_metallic.webp) |

The finished pictures are on the [`banners` branch](https://github.com/Extreme-Hunt/runescape-banners/tree/banners).
They are WebP files, which are much smaller than PNG. The tool can make both.
OSRS and RS3 show which game a symbol is from, for those that have both.

## Render banners

You need [uv](https://docs.astral.sh/uv/). Run these in this folder:

```
uv run runescape-banners list
uv run runescape-banners render Guthix Seren
uv run runescape-banners render --all --out D:\banners
```

Banners go to `out`, in a folder for each wall and style such as `out/stone_blocks/metallic`, unless you
give another folder with `--out`. Names are case-sensitive. Existing banners are never replaced unless you
add `--force`. Add for example `--wall smooth` or `--style embroidered` to make only those.
`--wall basic` only has the clean symbol.

Banners are PNG files, which are exact. Add `--format webp` for files that are about ten times smaller,
with no difference you can see.

There are two blank templates to choose from. The normal one is drawn by this tool.
The other takes its light and fine texture from the original Zaros banner:

```
uv run runescape-banners render Guthix --template zaros --out D:\banners-zaros
```

Use a separate folder for each, so that the two looks do not get mixed.

## Update the gallery

After rendering a full set, one command updates everything that is made from it:

```
uv run runescape-banners update D:\banners
```

- the gallery pages in `docs/gallery`, and the small pictures in `docs/previews`
- the `overview_*.png` pictures in that folder, with all symbols together
- the `banners` branch, which holds only the finished pictures, always as a single commit

The branch gets WebP copies of every banner, blank template and overview. Your own PNG banners are
only read. The folder needs to hold PNG files, which is what `render` makes by default.

## Add a banner

1. Find a symbol with a transparent background, as large as possible. Check both
   the RuneScape Wiki and the Old School RuneScape Wiki: one of them often has a
   better version.
2. Turn it into a cutout. Give a colour for bevelled metal, or leave it out to
   keep the image's own artwork:

   ```
   uv run runescape-banners add-symbol MyGod mygod.png --colour 134,186,92
   ```

   Names can have letters, numbers, `-` and `_`.

3. Add the name to `symbols.toml` with its label, its group (`gods`, `houses`, `clans` or `tribes`), and
   a cloth and a wall colour.
4. Render it, and compare the symbol with the original image. Then [update the gallery](#update-the-gallery).
5. If the embroidered one looks patchy, raise `thread_apart` in `symbols.toml`, or use
   simpler artwork for that style: run `add-symbol` on it under another name, then
   move the result to `assets/thread` and give it the banner's name.

`add-symbol` uses the outline of the image. A symbol that sits inside something
else, or that has a black border or a glow, needs cleaning up in an image editor
first.

## How it works

- `backdrop.py` draws the light on the cloth and the wall, and their fine texture.
- `zaros.py` takes those from `assets/template/Zaros_banner.png` instead, without its symbol.
- `scene.py` draws everything the banners share: weave, folds, stitches and the walls.
  It is seeded, so it comes out the same every time.
- `walls.py` draws the two stone walls and their cracks.
- `render.py` adds the colours and symbol of one banner.
- `finishes.py` sews the symbol in thread or turns it into metal.
- `layout.py` holds the measurements, and `symbols.toml` the names, groups and colours.
- `gallery.py` makes the gallery pages, the previews and the overviews.
- `branch.py` puts the finished pictures on the `banners` branch.
- `symbols.py` turns an image into a symbol.
- `settings.py` reads and checks `symbols.toml`, and `files.py` reads and writes images.

Each run also saves a picture of the blank template for every wall next to the folders, such as
`blank_template_smooth.png`. With `--template zaros` they are called `blank_template_zaros_...`.
They are only for viewing, and are replaced when the template changes.

Each template is made once and saved in `.cache` (about 600 MB each, safe to delete). Later runs use the saved
one. It is made again by itself when the code or measurements behind it change,
or when you add `--new-template`.

## Tests

```
uv run pytest
uv run ruff check
```

One test compares Guthix with small pictures in `tests/reference`. If you change the
look on purpose, delete those pictures and run the tests: they are made again, and
that one time the test reports them as missing.

## Artwork

The cloth, wall and light are drawn by this tool, in the style of the game's own
banners. The Zaros banner in `assets/template` is Jagex's. Most symbols are Jagex's
artwork, or drawn after it, taken from the game's wikis and banners.

The symbol of Mah is based on [this fan design on Reddit](https://www.reddit.com/r/runescape/comments/lj5hsd/just_for_fun_i_added_what_would_be_mahs_symbol_to/).

This is a fan project and is not made or endorsed by Jagex.
