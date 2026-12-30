"""Apply explicit, tile-specific review decisions to proposed gap repairs."""

import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from .repair import Pixel, RepairResult

JoinKey = tuple[Pixel, Pixel]


def _join_key(start: Pixel, end: Pixel) -> JoinKey:
    return (start, end) if start <= end else (end, start)


def _pixel(value) -> Pixel:
    if not isinstance(value, list) or len(value) != 2 or any(type(axis) is not int or axis < 0 for axis in value):
        raise ValueError("Reviewed join endpoints must be non-negative [row, column] pairs.")
    return value[0], value[1]


def load_rejections(path: Path | None, manifest_hash: str) -> dict[str, set[JoinKey]]:
    """Bind reviewed endpoint pairs to the dataset manifest they came from."""
    if path is None:
        return {}
    document = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(document, dict) or document.get("manifest_sha256") != manifest_hash:
        raise ValueError("The reviewed join file does not match this dataset manifest.")
    entries = document.get("rejections")
    if not isinstance(entries, list):
        raise ValueError("The reviewed join file must contain a rejections list.")
    rejected = defaultdict(set)
    for entry in entries:
        if not isinstance(entry, dict) or not isinstance(entry.get("tile_id"), str) or not entry["tile_id"]:
            raise ValueError("Each reviewed rejection must identify a tile_id.")
        key = _join_key(_pixel(entry.get("start_rc")), _pixel(entry.get("end_rc")))
        if key[0] == key[1]:
            raise ValueError("A reviewed rejection must identify two distinct endpoints.")
        rejected[entry["tile_id"]].add(key)
    return dict(rejected)


def apply_rejections(result: RepairResult, rejected: set[JoinKey]) -> RepairResult:
    """Remove selected joins after proposal selection, leaving other bridges intact."""
    if not rejected:
        return result
    kept = tuple(bridge for bridge in result.bridges if _join_key(bridge.start, bridge.end) not in rejected)
    if len(kept) == len(result.bridges):
        return result
    added = np.zeros_like(result.added)
    for bridge in kept:
        rows, columns = zip(*bridge.pixels)
        added[rows, columns] = True
    return RepairResult(added, kept)
