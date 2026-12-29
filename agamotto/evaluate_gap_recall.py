"""Find ground-truth road breaks, review them, then score gap repair."""

import argparse
import csv
import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage
from skimage.graph import route_through_array
from skimage.morphology import skeletonize

from .data import RoadTileDataset
from .data.catalog import read_pair
from .evaluate_holdout import file_hash
from .inference import load_predictor
from .repair_experimental import VARIANTS, repair_variant
from .repair_review import apply_rejections, load_rejections

NEIGHBORS = np.ones((3, 3), dtype=bool)
ANCHOR_TOLERANCE = 2.0
CORRIDOR_RADIUS = 4
LABELS = {"valid", "ambiguous", "excluded"}
DISTANCE_BANDS = ((4, 8), (8, 12), (12, 24), (24, 64))


def band(distance: float) -> str | None:
    """Group cases by distance between the two predicted anchors."""
    if distance < DISTANCE_BANDS[0][0]:
        return None
    for low, high in DISTANCE_BANDS:
        if distance <= high:
            return f"{low}-{high}"
    return None


def _crop(points, shape, padding):
    rows, columns = np.asarray(points).T
    top = max(0, int(rows.min()) - padding)
    left = max(0, int(columns.min()) - padding)
    return (
        slice(top, min(shape[0], int(rows.max()) + padding + 1)),
        slice(left, min(shape[1], int(columns.max()) + padding + 1)),
    )


def find_gaps(original: np.ndarray, truth: np.ndarray) -> list[dict]:
    """Find uncovered labeled centerlines bounded by separate predicted roads."""
    components, count = ndimage.label(original, structure=NEIGHBORS)
    if count < 2 or not truth.any():
        return []
    centerline = skeletonize(truth.copy())
    distance, nearest = ndimage.distance_transform_edt(~original, return_indices=True)
    anchor_components = components[tuple(nearest)]
    covered = centerline & (distance <= ANCHOR_TOLERANCE)
    gaps, _ = ndimage.label(centerline & ~covered, structure=NEIGHBORS)
    found = []
    for index, bounds in enumerate(ndimage.find_objects(gaps), start=1):
        crop = tuple(slice(max(0, axis.start - 1), min(size, axis.stop + 1))
                     for axis, size in zip(bounds, original.shape))
        missing = gaps[crop] == index
        touching = covered[crop] & ndimage.binary_dilation(missing, structure=NEIGHBORS)
        groups = np.unique(anchor_components[crop][touching])
        if len(groups) != 2:
            continue
        points_a, points_b = (np.argwhere(touching & (anchor_components[crop] == group)) for group in groups)
        distances = np.linalg.norm(points_a[:, None] - points_b[None, :], axis=2)
        row, col = np.unravel_index(distances.argmin(), distances.shape)
        start, end = tuple(points_a[row]), tuple(points_b[col])
        offset = np.array([axis.start for axis in crop])
        anchors = nearest[:, [start[0] + offset[0], end[0] + offset[0]],
                          [start[1] + offset[1], end[1] + offset[1]]].T
        separation = float(np.linalg.norm(anchors[0] - anchors[1]))
        distance_band = band(separation)
        if distance_band is None:
            continue
        cost = np.where(missing, 1.0, np.inf)
        cost[start] = cost[end] = 1.0
        path, length = route_through_array(cost, start, end, fully_connected=True)
        if not math.isfinite(length) or length > DISTANCE_BANDS[-1][1]:
            continue
        found.append({"anchors_rc": anchors.tolist(), "path_rc": (np.asarray(path) + offset).tolist(),
                      "anchor_distance_px": round(separation, 2), "band": distance_band})
    return found


def sample_cases(candidates: list[dict], per_band: int, seed: int) -> list[dict]:
    """Review a repeatable set spanning gap lengths and distinct source tiles."""
    rng = random.Random(seed)
    by_band = defaultdict(list)
    for candidate in candidates:
        by_band[candidate["band"]].append(candidate)
    used_tiles = Counter()
    selected = []
    for _, cases in sorted(by_band.items(), key=lambda item: len(item[1])):
        rng.shuffle(cases)
        cases.sort(key=lambda case: used_tiles[case["tile_id"]])
        band_cases = []
        for case in cases:
            tile_id = case["tile_id"]
            if used_tiles[tile_id] >= 2:
                continue
            band_cases.append(case)
            used_tiles[tile_id] += 1
            if len(band_cases) == per_band:
                break
        selected.extend(band_cases)
    order = [f"{low}-{high}" for low, high in DISTANCE_BANDS]
    return sorted(selected, key=lambda case: (order.index(case["band"]), case["case_id"]))


def _review_card(case, image, truth, original, font):
    size = 152
    anchors, path = case["anchors_rc"], case["path_rc"]
    crop = _crop(anchors + path, truth.shape, padding=16)
    card = Image.new("RGB", (3 * size + 24, size + 53), "#152028")
    draw = ImageDraw.Draw(card)
    draw.text((8, 5), f"{case['case_id']}  |  {case['tile_id']}  |  {case['anchor_distance_px']:.1f} px",
              font=font, fill="white")
    for index, (title, mask, color) in enumerate((
        ("Aerial", None, None), ("Road label", truth, (30, 226, 121)),
        ("Raw prediction", original, (40, 185, 255)),
    )):
        pixels = image[crop].copy()
        if mask is not None:
            pixels[mask[crop]] = (0.35 * pixels[mask[crop]] + 0.65 * np.array(color)).astype(np.uint8)
        scale = min(size / pixels.shape[1], size / pixels.shape[0])
        patch = Image.fromarray(pixels).resize(
            (round(pixels.shape[1] * scale), round(pixels.shape[0] * scale)), Image.Resampling.NEAREST,
        )
        panel = ImageDraw.Draw(patch)

        def position(point):
            row, col = point
            return ((col - crop[1].start + 0.5) * scale, (row - crop[0].start + 0.5) * scale)

        if title == "Road label":
            panel.line([position(point) for point in path], fill="#17334c", width=2)
        for point in anchors:
            x, y = position(point)
            panel.ellipse((x - 4, y - 4, x + 4, y + 4), outline="white", width=2)
        left = 8 + index * (size + 4)
        draw.text((left, 26), title, fill="#dfe9f0", font=font)
        card.paste(patch, (left + (size - patch.width) // 2, 47 + (size - patch.height) // 2))
    return card


def _write_review(output, selected, dataset, predictor):
    pairs = {pair.tile_id: pair for pair in dataset.pairs}
    try:
        font = ImageFont.truetype("arial.ttf", 15)
    except OSError:
        font = ImageFont.load_default()
    cards = []
    for case in selected:
        image, truth = read_pair(dataset.root, pairs[case["tile_id"]])
        cards.append(_review_card(case, image, truth, predictor.predict(image), font))
    for index in range(0, len(cards), 6):
        page = cards[index:index + 6]
        width, height = page[0].size
        sheet = Image.new("RGB", (2 * width + 12, ((len(page) + 1) // 2) * (height + 4) + 8), "#0b141b")
        for number, card in enumerate(page):
            sheet.paste(card, (4 + (number % 2) * (width + 4), 4 + (number // 2) * (height + 4)))
        sheet.save(output / f"review-{index // 6 + 1:02}.png")
    with (output / "labels.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=("case_id", "tile_id", "label", "notes"))
        writer.writeheader()
        for case in selected:
            writer.writerow({key: case[key] for key in ("case_id", "tile_id")})


def _save_json(path, data):
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def mine(args, dataset, predictor, inputs):
    if args.output.exists():
        raise ValueError(f"Choose a fresh review directory; {args.output} already exists.")
    cases = []
    for pair in dataset.pairs:
        image, truth = read_pair(dataset.root, pair)
        for case in find_gaps(predictor.predict(image), truth):
            cases.append({"case_id": f"G{len(cases) + 1:03d}", "tile_id": pair.tile_id, **case})
    selected = sample_cases(cases, args.per_band, args.seed)
    args.output.mkdir(parents=True)
    _save_json(args.output / "candidates.json", {
        "inputs": inputs, "split": "validation", "tiles_scanned": len(dataset),
        "anchor_tolerance_px": ANCHOR_TOLERANCE, "seed": args.seed, "max_selected_per_band": args.per_band,
        "selected_ids": [case["case_id"] for case in selected], "candidates": cases,
    })
    _write_review(args.output, selected, dataset, predictor)
    print(f"Scanned {len(dataset)} tiles, found {len(cases)} candidates, selected {len(selected)} for review.")
    print(f"Candidate bands: {dict(Counter(case['band'] for case in cases))}")
    print(f"Review bands: {dict(Counter(case['band'] for case in selected))}")


def gap_outcome(case, original, added, truth, original_components, repaired_components):
    """Require a repaired path near the reviewed label, even if a detour also connects."""
    start, end = map(tuple, case["anchors_rc"])
    if not (original[start] and original[end] and original_components[start] != original_components[end]):
        raise ValueError(f"Anchors are no longer a broken connection for {case['case_id']}.")
    if repaired_components[start] != repaired_components[end]:
        return "missed"
    path = case["anchors_rc"] + case["path_rc"]
    crop = _crop(path, truth.shape, padding=CORRIDOR_RADIUS)
    offset = np.array([axis.start for axis in crop])
    guide = np.zeros(truth[crop].shape, dtype=bool)
    guide[tuple((np.asarray(path) - offset).T)] = True
    corridor = ndimage.binary_dilation(guide, structure=NEIGHBORS, iterations=CORRIDOR_RADIUS)
    near_label = ndimage.binary_dilation(truth[crop], structure=NEIGHBORS)
    local, _ = ndimage.label(corridor & (original[crop] | (added[crop] & near_label)), structure=NEIGHBORS)
    first, last = (local[tuple(np.asarray(point) - offset)] for point in (start, end))
    return "recovered" if first and first == last else "connected_outside_label_corridor"


def score(args, dataset, predictor, inputs):
    report_path = args.report or args.output / "metrics.json"
    if report_path.exists():
        raise ValueError(f"Choose a fresh score report; {report_path} already exists.")
    review = json.loads((args.output / "candidates.json").read_text(encoding="utf-8"))
    if review["inputs"] != inputs:
        raise ValueError("The selected model, threshold, or split differs from the one used for review.")
    rejections_hash = file_hash(args.rejections) if args.rejections else None
    rejected = load_rejections(args.rejections, inputs["manifest_sha256"])
    with (args.output / "labels.csv").open(encoding="utf-8-sig", newline="") as stream:
        labels = list(csv.DictReader(stream))
    by_id = {row["case_id"]: row for row in labels}
    if len(labels) != len(by_id) or set(by_id) != set(review["selected_ids"]):
        raise ValueError("Review labels must cover the selected cases once each.")
    if any(row["label"] not in LABELS for row in labels):
        raise ValueError(f"Label every reviewed case using one of {sorted(LABELS)} before scoring.")
    valid_by_tile = defaultdict(list)
    for case in review["candidates"]:
        if case["case_id"] in by_id and by_id[case["case_id"]]["label"] == "valid":
            valid_by_tile[case["tile_id"]].append(case)
    outcomes = []
    reviewed_joins_removed = 0
    for pair in dataset.pairs:
        if pair.tile_id not in valid_by_tile:
            continue
        image, truth = read_pair(dataset.root, pair)
        probabilities = predictor.predict_probabilities(image)
        original = probabilities >= predictor.threshold
        proposed = repair_variant(original, probabilities, threshold=predictor.threshold, variant=args.variant, image=image)
        result = apply_rejections(proposed, rejected.get(pair.tile_id, set()))
        reviewed_joins_removed += len(proposed.bridges) - len(result.bridges)
        before, _ = ndimage.label(original, structure=NEIGHBORS)
        after, _ = ndimage.label(original | result.added, structure=NEIGHBORS)
        for case in valid_by_tile[pair.tile_id]:
            status = gap_outcome(case, original, result.added, truth, before, after)
            outcomes.append({"case_id": case["case_id"], "tile_id": pair.tile_id, "band": case["band"], "status": status})
    recovered = sum(case["status"] == "recovered" for case in outcomes)
    if args.rejections and file_hash(args.rejections) != rejections_hash:
        raise RuntimeError("The reviewed join file changed during scoring.")
    _save_json(report_path, {
        "inputs": inputs, "source_revision": args.source_revision, "split": "validation", "variant": args.variant,
        "review_rejections_sha256": rejections_hash, "reviewed_joins_removed": reviewed_joins_removed,
        "repair_code_sha256": file_hash(Path(__file__).with_name("repair.py")),
        "labels_sha256": file_hash(args.output / "labels.csv"),
        "candidates_sha256": file_hash(args.output / "candidates.json"), "corridor_radius_px": CORRIDOR_RADIUS,
        "water_mask_supplied": False, "labels": dict(Counter(row["label"] for row in labels)),
        "tiles_with_valid_cases": len(valid_by_tile), "valid_gaps": len(outcomes), "recovered": recovered,
        "recall": recovered / len(outcomes) if outcomes else None, "per_case": outcomes,
    })
    print(f"Recovered {recovered}/{len(outcomes)} visually confirmed validation gaps.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("mine", "score"))
    parser.add_argument("--selection", type=Path, default=Path("artifacts/road-model-selection.json"))
    parser.add_argument("--manifest", type=Path, default=Path("artifacts/data/split.json"))
    parser.add_argument("--data-root", type=Path, default=Path("ML-M1_road_tiles"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/gap-recall-baseline"))
    parser.add_argument("--report", type=Path, help="Optional output path for score results")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--per-band", type=int, default=8)
    parser.add_argument("--source-revision")
    parser.add_argument("--variant", choices=VARIANTS, default="baseline")
    parser.add_argument("--rejections", type=Path, help="Optional manifest-bound file of reviewed joins to exclude")
    args = parser.parse_args()
    if args.per_band < 1:
        parser.error("--per-band must be positive.")
    manifest_hash = file_hash(args.manifest)
    selection = json.loads(args.selection.read_text(encoding="utf-8"))
    if selection.get("manifest_sha256") != manifest_hash:
        parser.error("The validation manifest does not match the frozen model selection.")
    torch.set_num_threads(min(4, torch.get_num_threads()))
    predictor = load_predictor(args.selection, device="cpu")
    dataset = RoadTileDataset(args.data_root, args.manifest, "validation", augment=False)
    inputs = {"manifest_sha256": manifest_hash, "checkpoint_sha256": file_hash(predictor.checkpoint_path),
              "architecture": predictor.architecture, "epoch": predictor.epoch, "threshold": predictor.threshold}
    (mine if args.action == "mine" else score)(args, dataset, predictor, inputs)


if __name__ == "__main__":
    main()
