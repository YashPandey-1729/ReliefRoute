"""Recover longer breaks along road ridges in the model's probability map."""

from collections import defaultdict

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree
from skimage.color import rgb2lab
from skimage.graph import route_through_array
from skimage.morphology import skeletonize

from .repair import Bridge, RepairResult, _CONNECTIVITY, _DEGREE, _FOOTPRINT, _endpoints
from .repair_experimental import (
    _centerline_directions, _divider_continues_at_join, _fragment_pair_supported, _fragment_profile,
    _parallel_band_windows, _track_divider_through_join, _window, repair_variant,
)

MAX_DISTANCE = 42
MIN_DIRECTION_COSINE = 0.65


def repair_evidence(image, probabilities, predict_probabilities):
    """Average aligned predictions from four views for gap search."""
    average = np.array(probabilities, dtype=np.float32, copy=True)
    for axes in ((1,), (0,), (0, 1)):
        flipped = np.ascontiguousarray(np.flip(image, axis=axes))
        average += np.flip(predict_probabilities(flipped), axis=axes)
    return np.maximum(0.8 * probabilities, average / 4)


def _path(start, end, labels, probabilities, blocked, threshold, method):
    chord = np.subtract(end, start, dtype=float)
    distance = np.linalg.norm(chord)
    direction = chord / distance
    width = min(8, 2 + 0.17 * distance)
    crop = _window((start, end), labels.shape, padding=int(width) + 5)
    offset = np.array([axis.start for axis in crop])
    local_start, local_end = tuple(start - offset), tuple(end - offset)
    local_labels = labels[crop]
    scores = probabilities[crop]
    first_component, last_component = labels[start], labels[end]
    row, col = np.ogrid[:scores.shape[0], :scores.shape[1]]
    dr, dc = row - local_start[0], col - local_start[1]
    along = dr * direction[0] + dc * direction[1]
    across = np.abs(dr * direction[1] - dc * direction[0])
    third = ~np.isin(local_labels, (0, first_component, last_component))
    third_halo = ndimage.binary_dilation(third, structure=_CONNECTIVITY)
    background = local_labels == 0
    floor = 0.12 * threshold
    allowed = (across <= width) & (along >= -0.01) & (along <= distance + 0.01)
    allowed &= ~blocked[crop] & ~third
    allowed &= ~background | ((scores >= floor) & ~third_halo)
    if not (allowed[local_start] and allowed[local_end]):
        return None
    cost = 0.35 - np.log(np.maximum(scores, 1e-5)) + 0.4 * (across / width)**2
    try:
        path, _ = route_through_array(np.where(allowed, cost, np.inf), local_start, local_end)
    except ValueError:
        return None
    points = np.asarray(path)
    length = np.linalg.norm(np.diff(points, axis=0), axis=1).sum()
    if length > 1.35 * distance + 1:
        return None
    components = local_labels[tuple(points.T)]
    missing = np.flatnonzero(components == 0)
    if not missing.size:
        return None
    first, last = missing[0], missing[-1]
    if (len(missing) != last - first + 1 or not np.all(components[:first] == first_component)
            or not np.all(components[last + 1:] == last_component)):
        return None

    gap = points[missing]
    edge_distance = np.minimum(gap + offset, np.array(labels.shape) - 1 - gap - offset)
    if edge_distance.min() < 4:
        return None
    values = scores[tuple(gap.T)]
    mean = float(values.mean())
    if mean < 0.42 * threshold or np.quantile(values, 0.25) < (0.18 if len(gap) < 15 else 0.26) * threshold:
        return None
    # Compare with both sides of the actual route, using its local tangent on bends.
    window = np.arange(first, last + 1)
    tangent = points[np.minimum(window + 3, len(points) - 1)] - points[np.maximum(window - 3, 0)]
    normal = tangent[:, [1, 0]] * [-1, 1]
    normal = normal / np.linalg.norm(normal, axis=1, keepdims=True)
    sides = np.concatenate((gap + 4 * normal, gap - 4 * normal))
    flank = ndimage.map_coordinates(scores, sides.T, order=1, mode="nearest").reshape(2, -1)
    center = values[1:-1] if len(gap) >= 5 else values
    flank = flank[:, 1:-1] if len(gap) >= 5 else flank
    if center.mean() < max(1.18 * flank.mean(), flank.mean() + 0.012):
        return None
    if center.mean() < 1.02 * flank.mean(axis=1).max():
        return None
    if len(gap) >= 9 and np.mean(center >= 1.03 * flank.mean(axis=0)) < 0.62:
        return None
    return Bridge(start, end, tuple(map(tuple, (gap + offset).tolist())), mean,
                  tuple(map(tuple, (points + offset).tolist())), method)


def _junction_targets(endpoint, labels, skeleton, degree, padded, network):
    crop = _window((endpoint.point,), labels.shape, padding=MAX_DISTANCE)
    local_labels = labels[crop]
    centers = skeleton[crop] & (degree[crop] == 2) & (local_labels != endpoint.component)
    centers &= network[crop] != network[endpoint.point]
    points = np.argwhere(centers) + [axis.start for axis in crop]
    chords = points - endpoint.point
    distances = np.linalg.norm(chords, axis=1)
    forward = chords @ endpoint.outward
    near = (distances <= MAX_DISTANCE) & (forward >= 0.83 * distances)
    approaches = chords[near] / distances[near, None]
    points = points[near]
    rank = distances[near] + 2 * (distances[near] - forward[near])
    targets = defaultdict(list)
    for index in np.argsort(rank):
        point = tuple(points[index].tolist())
        component = int(labels[point])
        # A wide road supplies many adjacent skeleton pixels for one junction.
        if len(targets[component]) >= 2 or any(np.linalg.norm(points[index] - other) < 5
                                                for other in targets[component]):
            continue
        directions = _centerline_directions(padded, point, guarded=False)
        if directions is None or np.dot(*directions) > -0.75:
            continue
        if any(abs(np.dot(approaches[index], tangent)) > 0.62 for tangent in directions):
            continue
        targets[component].append(point)
        yield point


def repair_extended(original, probabilities, image, *, evidence=None, water=None, threshold=0.25) -> RepairResult:
    """Keep supported short repairs and search wider corridors for longer missing links."""
    initial = repair_variant(original, probabilities, water=water, threshold=threshold,
                             variant="guarded-opening-refined", image=image)
    original = np.asarray(original, dtype=bool)
    evidence = np.asarray(probabilities if evidence is None else evidence)
    if evidence.shape != original.shape:
        raise ValueError("Repair evidence must match the road mask.")
    labels, component_count = ndimage.label(original, structure=_CONNECTIVITY)
    if component_count < 2:
        return initial
    used = {point for bridge in initial.bridges for point in (bridge.start, bridge.end)}
    endpoints = [endpoint for endpoint in _endpoints(original, labels) if endpoint.point not in used]
    if not endpoints:
        return initial
    blocked = ndimage.binary_dilation(initial.added, structure=_CONNECTIVITY)
    if water is not None:
        blocked |= ndimage.binary_dilation(np.asarray(water, dtype=bool), structure=_CONNECTIVITY)
    network, network_count = ndimage.label(original | initial.added, structure=_CONNECTIVITY)
    skeleton = skeletonize(original.copy(order="C"))
    padded = np.pad(skeleton, 1)
    degree = ndimage.convolve(skeleton.astype(np.uint8), _DEGREE, mode="constant")
    radii = ndimage.distance_transform_edt(original)
    profiles = [_fragment_profile(padded, radii, endpoint) for endpoint in endpoints]
    candidates = []
    pairs = cKDTree([endpoint.point for endpoint in endpoints]).query_pairs(MAX_DISTANCE, output_type="ndarray")
    for i, j in pairs:
        start, end = endpoints[i], endpoints[j]
        if network[start.point] == network[end.point] or not _fragment_pair_supported(profiles[i], profiles[j]):
            continue
        chord = np.subtract(end.point, start.point, dtype=float)
        required = MIN_DIRECTION_COSINE * np.linalg.norm(chord)
        if np.dot(start.outward, chord) < required or np.dot(end.outward, -chord) < required:
            continue
        bridge = _path(start.point, end.point, labels, evidence, blocked, threshold, "extended")
        if bridge is not None:
            candidates.append(bridge)
    for endpoint, (reach, _) in zip(endpoints, profiles):
        if reach < 6:
            continue
        for target in _junction_targets(endpoint, labels, skeleton, degree, padded, network):
            if target in used:
                continue
            bridge = _path(endpoint.point, target, labels, evidence, blocked, threshold, "extended-junction")
            if bridge is not None:
                candidates.append(bridge)

    def rank(bridge):
        return bridge.mean_probability - threshold * 0.006 * len(bridge.pixels)

    by_source = defaultdict(dict)
    for bridge in sorted(candidates, key=lambda bridge: (-rank(bridge), bridge.start, bridge.end)):
        by_source[bridge.start].setdefault(network[bridge.end], bridge)
        if bridge.method == "extended":
            by_source[bridge.end].setdefault(network[bridge.start], bridge)
    winners = {}
    for source, options in by_source.items():
        best, *alternatives = sorted(options.values(), key=rank, reverse=True)
        if not alternatives or rank(best) - rank(alternatives[0]) >= 0.08 * threshold:
            winners[source] = best

    added = initial.added.copy()
    accepted = list(initial.bridges)
    parent = list(range(network_count + 1))
    lab_image = None

    def root(component):
        while parent[component] != component:
            parent[component] = parent[parent[component]]
            component = parent[component]
        return component

    for bridge in sorted(set(winners.values()), key=lambda bridge: (-rank(bridge), bridge.start, bridge.end)):
        if winners.get(bridge.start) != bridge:
            continue
        if bridge.method == "extended" and winners.get(bridge.end) != bridge:
            continue
        if bridge.start in used or bridge.end in used:
            continue
        start, end = root(network[bridge.start]), root(network[bridge.end])
        pixels = tuple(np.asarray(bridge.pixels).T)
        if start == end or blocked[pixels].any():
            continue
        windows = list(_parallel_band_windows(bridge, labels))
        if windows:
            if lab_image is None:
                lab_image = rgb2lab(image)
            if _divider_continues_at_join(bridge, lab_image, windows) or (
                len(windows) == 1 and _track_divider_through_join(bridge, lab_image, windows[0])
            ):
                continue
        rows, cols = pixels
        for dr, dc in _FOOTPRINT:
            blocked[np.clip(rows + dr, 0, original.shape[0] - 1), np.clip(cols + dc, 0, original.shape[1] - 1)] = True
        parent[end] = start
        added[pixels] = True
        accepted.append(bridge)
        used.update((bridge.start, bridge.end))
    return RepairResult(added, tuple(accepted))
