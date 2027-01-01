"""Reading and writing files: any folder name works, and a stopped run leaves no half-written file."""

import os
import time
from contextlib import contextmanager
from pathlib import Path

import cv2
import numpy as np

ENCODING = {
    ".png": [cv2.IMWRITE_PNG_COMPRESSION, 6, cv2.IMWRITE_PNG_FILTER, cv2.IMWRITE_PNG_ALL_FILTERS],  # smaller files, same picture
    ".webp": [cv2.IMWRITE_WEBP_QUALITY, 95],  # a tenth of the size, with no difference you can see
}


class Problem(Exception):
    """Something the user can fix. The command line shows the message without a traceback."""


def _swap(unfinished, path):
    for _ in range(20):
        try:
            return os.replace(unfinished, path)
        except PermissionError:  # Windows refuses while another program has the file open for a moment
            time.sleep(0.05)
    os.replace(unfinished, path)


@contextmanager
def replacing(path):
    """Open a file that only takes the place of `path` once it is completely written."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    unfinished = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    try:
        with open(unfinished, "wb") as file:
            yield file
        _swap(unfinished, path)
    finally:
        unfinished.unlink(missing_ok=True)


def write_image(path, image):
    # not cv2.imwrite: on Windows it cannot handle every folder name
    _, data = cv2.imencode(Path(path).suffix, image, ENCODING.get(Path(path).suffix, []))
    with replacing(path) as file:
        file.write(data)


def read_picture(path):
    """Read a finished picture as 8-bit BGR."""
    data = np.frombuffer(Path(path).read_bytes(), np.uint8)
    image = cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None
    if image is None:
        raise Problem(f"{path} is not an image this tool can read.")
    return image


def read_symbol(path):
    """Read an image with a transparent background as BGRA, 0 to 1."""
    data = np.frombuffer(Path(path).read_bytes(), np.uint8)
    image = cv2.imdecode(data, cv2.IMREAD_UNCHANGED) if data.size else None
    if image is None:
        raise Problem(f"{path} is not an image this tool can read.")
    if image.ndim != 3 or image.shape[2] != 4 or image.dtype not in (np.uint8, np.uint16):
        raise Problem(f"{path} needs to have a transparent background.")
    return image.astype(np.float32) / np.iinfo(image.dtype).max
