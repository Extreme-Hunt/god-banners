import os
import re
import subprocess
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from runescape_banners import cli, files, gallery, render, settings, template
from runescape_banners.files import Problem, read_symbol
from runescape_banners.finishes import embroider, polish
from runescape_banners.layout import HEIGHT, SYMBOL_SIZE, SYMBOL_X, SYMBOL_Y, WIDTH
from runescape_banners.render import place_symbol
from runescape_banners.symbols import SIZE, cut_symbol

ALL = settings.load_symbols()
KINDS = [(wall, style) for wall in cli.WALLS for style in cli.WALLS[wall]]


def ring():
    image = np.zeros((90, 120, 4), np.uint8)
    cv2.ellipse(image, (60, 45), (50, 30), 0, 0, 360, (40, 80, 200, 255), 10)
    return image


def test_every_symbol_has_an_entry_and_the_other_way_round():
    assert set(ALL) == {p.stem for p in cli.SYMBOLS.glob("*.png")}


ARTWORK = [*cli.SYMBOLS.glob("*.png"), *cli.THREAD.glob("*.png")]


@pytest.mark.parametrize("path", ARTWORK, ids=lambda p: f"{p.parent.name}-{p.stem}")
def test_symbol_is_centred_and_fills_the_same_box(path):
    alpha, _ = place_symbol(path)
    assert alpha.shape == (HEIGHT, WIDTH)
    ys, xs = np.where(alpha > 0.5)
    assert abs((xs.min() + xs.max()) / 2 - SYMBOL_X) <= 2
    assert abs((ys.min() + ys.max()) / 2 - SYMBOL_Y) <= 2
    # thin, pointed tips fade out just inside the box
    longest = max(np.ptp(xs), np.ptp(ys)) + 1
    assert SYMBOL_SIZE - 15 <= longest <= SYMBOL_SIZE


@pytest.mark.parametrize("colour", [None, [226, 186, 72]])
def test_cut_symbol_keeps_the_shape(colour):
    cutout = cut_symbol(ring() / np.float32(255), colour)
    assert max(cutout.shape[:2]) == pytest.approx(SIZE, abs=1)
    h, w = cutout.shape[:2]
    assert cutout[h // 2, w // 2, 3] == 0  # the hole stays open
    assert cutout[h // 2, 40, 3] == 255


@pytest.mark.parametrize("alpha", [0, 1])
def test_cut_symbol_needs_a_transparent_background(alpha):
    with pytest.raises(Problem, match="transparent"):
        cut_symbol(np.full((10, 10, 4), alpha, np.float32))


def test_render_does_not_replace_existing_banners(tmp_path):
    path = cli.output_path(tmp_path, "Guthix", "smooth", "clean")
    path.parent.mkdir(parents=True)
    path.write_bytes(b"keep")
    with pytest.raises(SystemExit, match="--force"):
        cli.main(["render", "Guthix", "--out", str(tmp_path)])
    assert path.read_bytes() == b"keep"


def test_basic_banners_only_come_with_the_clean_symbol(tmp_path):
    with pytest.raises(SystemExit, match="only comes in: clean"):
        cli.main(["render", "Guthix", "--wall", "basic", "--style", "metallic", "--out", str(tmp_path)])


def test_render_rejects_unknown_names(tmp_path):
    with pytest.raises(SystemExit, match="Nobody"):
        cli.main(["render", "Nobody", "--out", str(tmp_path)])


def test_gallery_is_up_to_date():
    """If this fails, run the update command on a full set."""
    pages = {group: gallery.page(ALL, group) for group in settings.GROUPS}
    assert {p.stem: p.read_text("utf-8") for p in gallery.PAGES.glob("*.md")} == pages
    everything = sorted((w, s, name) for w, s in KINDS for name in ALL)
    text = "".join(pages.values())
    assert sorted(re.findall(r"/blob/banners/(\w+)/(\w+)/([\w-]+)_banner\.webp", text)) == everything
    assert sorted(re.findall(r"\(\.\./previews/(\w+)/(\w+)/([\w-]+)\.webp\)", text)) == everything
    assert sorted((p.parent.parent.name, p.parent.name, p.stem) for p in gallery.PREVIEWS.rglob("*.webp")) == everything


def test_readme_only_links_to_things_that_exist():
    text = (cli.ROOT / "README.md").read_text("utf-8")
    here = re.findall(r"\((docs/[^)]+)\)", text)
    assert {f"docs/gallery/{group}.md" for group in settings.GROUPS} <= set(here)
    assert all((cli.ROOT / path).is_file() for path in here)
    online = {path.removeprefix(gallery.ONLINE + "/") for path in re.findall(rf"\(({gallery.ONLINE}/[^)]+)\)", text)}
    overviews = {f"overview_{w}_{s}.webp" for w, s in KINDS}
    assert overviews <= online
    assert online - overviews <= {f"{w}/{s}/{name}_banner.webp" for w, s in KINDS for name in ALL}


def test_overview_starts_a_new_row_for_every_group():
    symbols = {f"{group}{i}": {"label": f"{9 - i}", "group": group} for group, n in (("gods", 8), ("clans", 1)) for i in range(n)}
    tiles = {name: np.full((240, 360, 3), i + 1, np.uint8) for i, name in enumerate(symbols)}
    shown = gallery.overview(symbols, tiles)[::240, ::360, 0]
    assert shown.tolist() == [[8, 7, 6, 5, 4, 3, 2], [1, 0, 0, 0, 0, 0, 0], [9, 0, 0, 0, 0, 0, 0]]  # by label


@pytest.mark.parametrize("options, kind, start", [([], "png", b"\x89PNG"), (["--format", "webp"], "webp", b"RIFF")])
def test_render_makes_the_chosen_format(tmp_path, monkeypatch, options, kind, start):
    monkeypatch.setattr(template, "get_scene", lambda *_: None)
    monkeypatch.setattr(render, "tones", lambda *_: None)
    monkeypatch.setattr(render, "render", lambda *_: np.zeros((20, 20, 3), np.uint8))
    cli.main(["render", "Guthix", "--wall", "smooth", "--style", "clean", "--out", str(tmp_path), *options])
    made = [p for p in tmp_path.rglob("*") if p.is_file()]
    assert sorted(p.name for p in made) == [f"Guthix_banner.{kind}", f"blank_template_smooth.{kind}"]
    assert all(p.read_bytes().startswith(start) for p in made)


def test_thread_artwork_belongs_to_a_banner():
    assert {p.stem for p in cli.THREAD.glob("*.png")} <= set(ALL)


@pytest.mark.parametrize("name", ["Guthix", "Tumeken"])
@pytest.mark.parametrize("finish", [embroider, lambda a, c: polish(a, c, np.zeros_like(a))])
def test_finishes_keep_size_and_place(name, finish):
    alpha, colour = place_symbol(cli.SYMBOLS / f"{name}.png")
    new_alpha, new_colour = finish(alpha, colour)
    assert new_alpha.shape == alpha.shape and new_colour.shape == colour.shape
    assert np.isfinite(new_colour).all() and new_colour.min() >= 0 and new_colour.max() <= 1
    for before, after in zip(np.where(alpha > 0.5), np.where(new_alpha > 0.5), strict=True):
        assert abs(before.min() - after.min()) <= 4 and abs(before.max() - after.max()) <= 4


def test_small_loose_parts_keep_their_own_thread_colour():
    alpha, colour = np.zeros((HEIGHT, WIDTH), np.float32), np.zeros((HEIGHT, WIDTH, 3), np.float32)
    dots = [(x, y, 2 if x < 500 else 0) for x in range(400, 620, 30) for y in range(700, 900, 30)]  # red left, blue right
    for x, y, channel in dots:
        cv2.circle(alpha, (x, y), 3, 1, -1)
        colour[y - 6 : y + 7, x - 6 : x + 7, channel] = 0.8
    _, sewn = embroider(alpha, colour)
    for x, y, channel in dots:
        assert sewn[y, x].argmax() == channel


def test_template_is_only_drawn_when_needed(tmp_path, monkeypatch):
    drawn = []

    def draw():
        drawn.append(1)
        return SimpleNamespace(hem=np.arange(6.0).reshape(2, 3), shade={"clean": np.ones(2), "detailed": np.zeros(2)})

    monkeypatch.setattr(template, "build_scene", lambda _: draw())
    monkeypatch.setattr(template, "BACKDROPS", {"own": lambda: None})
    path = tmp_path / "cache" / "template.npz"
    first = template.get_scene(path)
    again = template.get_scene(path)
    assert len(drawn) == 1
    assert (again.hem == first.hem).all() and (again.shade["clean"] == 1).all() and (again.shade["detailed"] == 0).all()

    template.get_scene(path, new=True)
    assert len(drawn) == 2
    monkeypatch.setattr(template, "fingerprint", lambda: "changed")
    template.get_scene(path)
    assert len(drawn) == 3
    path.write_bytes(path.read_bytes()[:50])  # damaged file
    template.get_scene(path)
    assert len(drawn) == 4
    assert [p.name for p in path.parent.iterdir()] == ["template.npz"]


@pytest.mark.parametrize("walls", [["smooth"], ["painted_rough", "stone_blocks"]])
def test_blank_template_is_saved_once(tmp_path, monkeypatch, walls):
    monkeypatch.setattr(render, "tones", lambda *_: None)
    monkeypatch.setattr(render, "render", lambda *_: np.zeros((2, 2, 3), np.uint8))
    saved = tmp_path / "cache" / "template.npz"
    monkeypatch.setattr(cli, "TEMPLATES", {"own": saved})
    saved.parent.mkdir()
    saved.touch()  # only its date matters
    cli.save_blank(None, tmp_path, walls, False)
    assert sorted(p.name for p in tmp_path.glob("*.png")) == [f"blank_template_{w}.png" for w in walls]
    kept = tmp_path / f"blank_template_{walls[0]}.png"
    kept.write_bytes(b"keep")
    cli.save_blank(None, tmp_path, walls, False)
    assert kept.read_bytes() == b"keep"
    os.utime(kept, (0, 0))  # older than the template
    cli.save_blank(None, tmp_path, walls, False)
    assert kept.read_bytes() != b"keep"


ENTRY = """[Guthix]
label = "Guthix"
group = "gods"
cloth = [1, 2, 3]
wall = [1, 2, 3]
"""


@pytest.fixture
def project(tmp_path, monkeypatch):
    """An empty project, in a folder with a name that is hard to handle on Windows."""
    root = tmp_path / "神 é"
    monkeypatch.setattr(settings, "SETTINGS", root / "symbols.toml")
    for module in (cli, settings):
        monkeypatch.setattr(module, "SYMBOLS", root / "symbols")
        monkeypatch.setattr(module, "THREAD", root / "thread")
    monkeypatch.setattr(gallery, "PAGES", root / "docs" / "gallery")
    monkeypatch.setattr(gallery, "PREVIEWS", root / "docs" / "previews")
    root.mkdir()
    settings.SETTINGS.write_text(ENTRY, "utf-8")
    files.write_image(root / "ring.png", ring())
    return root


@pytest.mark.parametrize(
    "text, message",
    [
        ("[Guthix", "mistake"),
        ("Guthix = 1", "section"),
        (ENTRY.replace("wall = [1, 2, 3]", ""), "no wall"),
        (ENTRY.replace('label = "Guthix"', ""), "no label"),
        (ENTRY.replace('"Guthix"', '"a | b"'), "label"),
        (ENTRY.replace('"Guthix"', '""'), "label"),
        (ENTRY.replace('"gods"', '"cats"'), "gods, houses, clans, tribes"),
        (ENTRY.replace("3]", "300]"), "0 to 255"),
        (ENTRY.replace("cloth = [1, 2, 3]", "cloth = [1, 2]"), "three numbers"),
        (ENTRY + "thread_appart = 5", "thread_appart"),
        (ENTRY + "thread_apart = 'x'", "thread_apart"),
        (ENTRY + ENTRY.replace("[Guthix]", "[guthix]"), "capital"),
        (ENTRY.replace("[Guthix]", "['a/b']"), "name"),
    ],
)
def test_mistakes_in_symbols_toml_are_explained(project, text, message):
    settings.SETTINGS.write_text(text, "utf-8")
    with pytest.raises(SystemExit, match=message):
        cli.main(["list"])


def test_symbols_toml_may_start_with_a_byte_order_mark(project):
    settings.SETTINGS.write_text(settings.SETTINGS.read_text("utf-8"), "utf-8-sig")  # Notepad can add one
    assert list(settings.load_symbols()) == ["Guthix"]


def test_render_reports_a_missing_symbol_before_drawing(project):
    with pytest.raises(SystemExit, match="No symbol"):
        cli.main(["render", "Guthix", "--out", str(project / "out")])
    assert not (project / "out").exists()


def test_add_symbol(project, capsys):
    image = str(project / "ring.png")
    cli.main(["add-symbol", "New", image])
    assert "[New]" in capsys.readouterr().out
    before = (settings.SYMBOLS / "New.png").read_bytes()
    with pytest.raises(SystemExit, match="--force"):
        cli.main(["add-symbol", "New", image, "--colour", "1,2,3"])
    assert (settings.SYMBOLS / "New.png").read_bytes() == before
    cli.main(["add-symbol", "New", image, "--colour", "1,2,3", "--force"])
    assert (settings.SYMBOLS / "New.png").read_bytes() != before


@pytest.mark.parametrize("name", ["../evil", "a/b", "My God", "a.b", ""])
def test_add_symbol_refuses_unusable_names(project, name):
    with pytest.raises(SystemExit, match="cannot be used"):
        cli.main(["add-symbol", name, str(project / "ring.png")])


def test_add_symbol_explains_unusable_images(project):
    (project / "text.png").write_text("not an image")
    files.write_image(project / "solid.png", np.zeros((9, 9, 3), np.uint8))
    thin = np.zeros((400, 400, 4), np.uint8)
    cv2.circle(thin, (200, 200), 190, (40, 80, 200, 255), 1)
    files.write_image(project / "thin.png", thin)
    files.write_image(project / "line.png", np.pad(np.full((1, 3000, 4), 255, np.uint8), ((1, 1), (0, 0), (0, 0))))
    messages = {"line": "size or shape", "gone": "gone.png", "text": "not an image", "solid": "transparent", "thin": "too thin"}
    for image, message in messages.items():
        with pytest.raises(SystemExit, match=message):
            cli.main(["add-symbol", "New", str(project / f"{image}.png")])
    assert not (settings.SYMBOLS / "New.png").exists()


@pytest.mark.parametrize("text", ["red", "1,2", "1,2,256", "-1,2,3"])
def test_colour_mistakes_are_explained(text, capsys):
    with pytest.raises(SystemExit):
        cli.main(["add-symbol", "New", "x.png", f"--colour={text}"])
    assert "three numbers" in capsys.readouterr().err


def test_16_bit_images_look_the_same(tmp_path):
    files.write_image(tmp_path / "8.png", ring())
    files.write_image(tmp_path / "16.png", ring().astype(np.uint16) * 257)
    assert np.allclose(read_symbol(tmp_path / "8.png"), read_symbol(tmp_path / "16.png"))


def test_interrupted_write_keeps_the_old_file(tmp_path):
    path = tmp_path / "banner.png"
    path.write_bytes(b"old")
    with pytest.raises(KeyboardInterrupt), files.replacing(path) as file:
        file.write(b"half")
        raise KeyboardInterrupt
    assert [(p.name, p.read_bytes()) for p in tmp_path.iterdir()] == [("banner.png", b"old")]


def compare_with_reference(name, banner):
    """Small stored pictures show it when a change or a newer library alters the look."""
    path = Path(__file__).parent / "reference" / f"{name}.png"
    small = cv2.resize(banner, (WIDTH // 8, HEIGHT // 8), interpolation=cv2.INTER_AREA)
    if path.exists():
        assert np.abs(cv2.imread(str(path)).astype(int) - small).max() <= 3
        return []
    files.write_image(path, small)
    return [name]


def test_zaros_template_end_to_end(tmp_path):
    cli.main(["render", "Guthix", "--wall", "basic", "--template", "zaros", "--out", str(tmp_path)])
    assert (tmp_path / "blank_template_zaros_basic.png").exists()
    missing = compare_with_reference("zaros_basic", cv2.imread(str(cli.output_path(tmp_path, "Guthix", "basic", "clean"))))
    assert not missing, "the reference picture was missing and is now made: look at it, then run the test again"


def test_render_end_to_end(tmp_path):
    """Real banners: the symbol only changes the area around it, and the rest is the shared template."""
    cli.main(["render", "Guthix", "Guthix", "--out", str(tmp_path)])
    assert len(list(tmp_path.rglob("*.png"))) == 14
    scene = template.get_scene(cli.TEMPLATES["own"])
    colours = render.tones(scene, ALL["Guthix"]["cloth"], ALL["Guthix"]["wall"])
    around = np.s_[SYMBOL_Y - 320 : SYMBOL_Y + 320, SYMBOL_X - 320 : SYMBOL_X + 320]
    missing = []
    for wall, style in KINDS:
        banner = cv2.imread(str(cli.output_path(tmp_path, "Guthix", wall, style)))
        assert banner.shape == (HEIGHT, WIDTH, 3)
        changed = (banner != render.render(scene, colours, None, wall, style)).any(2)
        assert changed[around].mean() > 0.2
        changed[around] = False
        assert not changed.any()

        missing += compare_with_reference(f"{wall}_{style}", banner)
    assert not missing, "reference pictures were missing and are now made: look at them, then run the test again"


def test_update_makes_the_gallery_and_one_commit(project, monkeypatch):
    def git(*args):
        return subprocess.run(["git", "-C", str(project), *args], check=True, capture_output=True, encoding="utf-8").stdout.split()

    for who in ("AUTHOR", "COMMITTER"):
        monkeypatch.setenv(f"GIT_{who}_NAME", "Test")
        monkeypatch.setenv(f"GIT_{who}_EMAIL", "test@example.com")
    git("init", "-b", "main")
    monkeypatch.setattr(cli, "ROOT", project)
    out = project / "out"
    save = ["update", str(out)]
    names = [f"{w}/{s}/Guthix_banner.png" for w, s in KINDS] + ["blank_template_smooth.png"]
    banner = np.zeros((HEIGHT, WIDTH, 3), np.uint8)
    for name in names[1:]:
        files.write_image(out / name, banner)
    with pytest.raises(SystemExit, match="1 missing"):
        cli.main(save)
    assert not (project / "docs").exists()
    files.write_image(out / names[0], banner)
    (out / "notes.txt").write_text("not a picture")

    cli.main(save)
    first = git("rev-parse", "banners")
    names += [f"overview_{w}_{s}.png" for w, s in KINDS]
    assert all((out / name).is_file() for name in names)
    assert sorted(p.stem for p in gallery.PAGES.glob("*")) == sorted(settings.GROUPS)
    assert len(list(gallery.PREVIEWS.rglob("*.webp"))) == 10
    assert files.read_picture(gallery.PREVIEWS / "smooth" / "clean" / "Guthix.webp").shape == (340, 480, 3)
    assert git("ls-tree", "-r", "--name-only", "banners") == sorted(n.replace(".png", ".webp") for n in names)
    cli.main(save)
    assert git("rev-parse", "banners") == first  # nothing changed

    files.write_image(out / names[0], banner + 9)
    cli.main(save)
    assert git("rev-parse", "banners") != first
    assert git("rev-list", "--count", "banners") == ["1"]
    assert git("diff", "--cached", "--name-only") == []  # the user's own index is untouched

    git("symbolic-ref", "HEAD", "refs/heads/banners")
    with pytest.raises(SystemExit, match="checked out"):
        cli.main(save)
