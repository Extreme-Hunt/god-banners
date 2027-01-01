"""Keeps the blank template on disk, so it is only drawn when it has to be."""

import hashlib
import zipfile
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import scipy

from . import backdrop, zaros
from .files import replacing
from .scene import build_scene

SOURCES = ("scene.py", "backdrop.py", "layout.py", "ops.py", "template.py", "walls.py", "zaros.py")
BACKDROPS = {"own": backdrop.draw, "zaros": zaros.read}


def fingerprint():
    """Changes whenever the template would come out differently."""
    digest = hashlib.sha256(f"{np.__version__} {cv2.__version__} {scipy.__version__}".encode())
    for name in SOURCES:
        digest.update((Path(__file__).parent / name).read_bytes().replace(b"\r\n", b"\n"))
    digest.update(zaros.PICTURE.read_bytes())
    return digest.hexdigest()


def _load(path):
    try:
        with np.load(path) as saved:
            if str(saved["fingerprint"]) != fingerprint():
                return None
            scene = SimpleNamespace()
            for key in saved.files:
                name, _, part = key.partition("/")
                if part:
                    vars(scene).setdefault(name, {})[part] = saved[key]
                elif name != "fingerprint":
                    setattr(scene, name, saved[key])
            return scene
    except (OSError, ValueError, KeyError, EOFError, zipfile.BadZipFile):  # missing or damaged
        return None


def _save(path, scene):
    layers = {"fingerprint": fingerprint()}
    for name, layer in vars(scene).items():
        if isinstance(layer, dict):
            layers |= {f"{name}/{part}": value for part, value in layer.items()}
        else:
            layers[name] = layer
    try:
        with replacing(path) as file:
            np.savez(file, **layers)
    except OSError as error:  # the banners can be made without it
        print(f"Could not save the template: {error}", flush=True)


def get_scene(path, kind="own", new=False):
    """Return the saved template, or draw and save it if it is missing, outdated or `new` is set."""
    scene = None if new else _load(path)
    if scene is None:
        print("Making the blank template...", flush=True)
        scene = build_scene(BACKDROPS[kind]())
        _save(path, scene)
    return scene
