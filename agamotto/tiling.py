"""Run tile-sized inference at the scene's scale and return probabilities on the input grid."""

from collections.abc import Callable
from operator import index
from typing import Literal

import numpy as np
from PIL import Image, ImageChops, ImageStat

from .data.catalog import TILE_SIZE


DEFAULT_OVERLAP = 64
ImageScale = Literal["auto", "single", "native"]


def _single_tile_size(height: int, width: int) -> tuple[int, int]:
    ratio = TILE_SIZE / max(height, width)
    return max(1, round(width * ratio)), max(1, round(height * ratio))


def resolve_image_scale(image: np.ndarray, scale: ImageScale = "auto") -> ImageScale:
    """Recognize likely enlargements by checking how much detail survives a 512 px round trip."""
    if scale not in ("auto", "single", "native"):
        raise ValueError("Choose auto, single or native image scale.")
    height, width = image.shape[:2]
    if max(height, width) <= TILE_SIZE:
        return "native"
    if scale != "auto":
        return scale
    if min(height, width) <= TILE_SIZE:
        return "native"

    gray = Image.fromarray(image).convert("L")
    small = gray.resize(_single_tile_size(height, width), Image.Resampling.LANCZOS)
    pixels = np.asarray(small, dtype=np.int16)
    contrast = (np.abs(np.diff(pixels, axis=0)).mean() + np.abs(np.diff(pixels, axis=1)).mean()) / 2
    if contrast < 1:
        return "native"

    # Smooth interpolation and repeated pixel blocks leave different signatures.
    # Compare the lost detail to neighboring-pixel contrast so exposure matters less.
    restored = small.resize(gray.size, Image.Resampling.BICUBIC)
    error = ImageStat.Stat(ImageChops.difference(gray, restored)).mean[0]
    if error < 0.30 * contrast:
        return "single"
    blocks = gray.resize(small.size, Image.Resampling.NEAREST).resize(gray.size, Image.Resampling.NEAREST)
    block_error = ImageStat.Stat(ImageChops.difference(gray, blocks)).mean[0]
    return "single" if block_error < 0.20 * contrast else "native"


def _tile_starts(length: int, stride: int) -> tuple[int, ...]:
    last = max(0, length - TILE_SIZE)
    # Flush the final tile to the edge so it has as much real context as possible.
    return (*range(0, last, stride), last)


def _tile_probabilities(image: np.ndarray, predict_tile: Callable[[np.ndarray], np.ndarray]) -> np.ndarray:
    height, width = image.shape[:2]
    if (height, width) != (TILE_SIZE, TILE_SIZE):
        padding = ((0, TILE_SIZE - height), (0, TILE_SIZE - width), (0, 0))
        image = np.pad(image, padding, mode="edge")
    scores = np.asarray(predict_tile(image), dtype=np.float32)
    if scores.shape != (TILE_SIZE, TILE_SIZE):
        raise ValueError(f"Expected a {TILE_SIZE} x {TILE_SIZE} probability map for each tile.")
    if not 0 <= scores.min() <= scores.max() <= 1:
        raise ValueError("Tile probabilities must be finite and between 0 and 1.")
    return scores[:height, :width]


def stitch_probabilities(
    image: np.ndarray, predict_tile_probabilities: Callable[[np.ndarray], np.ndarray],
    *, overlap: int = DEFAULT_OVERLAP, scale: ImageScale = "native",
) -> np.ndarray:
    """Return full-size probabilities from overlapping tiles or one enlarged scene.

    Each model call receives a 512 x 512 RGB tile. Fit a single scene without
    stretching, crop any padding, then restore probabilities before thresholding.
    """
    if (not isinstance(image, np.ndarray) or image.ndim != 3 or image.shape[2] != 3
            or not image.size or image.dtype != np.uint8):
        raise ValueError("Expected a non-empty RGB image with uint8 pixels.")
    try:
        overlap = index(overlap)
    except TypeError as exc:
        raise ValueError("The tile overlap must be an integer number of pixels.") from exc
    if not 1 <= overlap < TILE_SIZE:
        raise ValueError(f"The tile overlap must be between 1 and {TILE_SIZE - 1} pixels.")

    height, width = image.shape[:2]
    if resolve_image_scale(image, scale) == "single":
        size = _single_tile_size(height, width)
        # Box averaging exactly recovers integer pixel repetitions.
        method = Image.Resampling.BOX if width % size[0] == height % size[1] == 0 else Image.Resampling.LANCZOS
        reduced = np.asarray(Image.fromarray(image).resize(size, method))
        scores = _tile_probabilities(reduced, predict_tile_probabilities)
        return np.asarray(Image.fromarray(scores).resize((width, height), Image.Resampling.NEAREST))
    if height <= TILE_SIZE and width <= TILE_SIZE:
        return _tile_probabilities(image, predict_tile_probabilities)

    stride = TILE_SIZE - overlap
    # Stream model outputs. Only the sum and visit count stay on the full image grid.
    total = np.zeros((height, width), dtype=np.float32)
    visits = np.zeros((height, width), dtype=np.uint32)
    for top in _tile_starts(height, stride):
        for left in _tile_starts(width, stride):
            window = (slice(top, top + TILE_SIZE), slice(left, left + TILE_SIZE))
            total[window] += _tile_probabilities(image[window], predict_tile_probabilities)
            visits[window] += 1

    np.divide(total, visits, out=total)
    return total
