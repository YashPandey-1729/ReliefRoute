"""Opt-in gap repair experiments that supplement the straight-bridge baseline."""

from collections import Counter
from math import dist

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree
from skimage.color import rgb2lab
from skimage.graph import route_through_array
from skimage.morphology import skeletonize

from .repair import (
    MAX_BRIDGE_DISTANCE, MAX_LATERAL_OFFSET, MIN_ALIGNMENT, Bridge, Pixel, RepairResult,
    _CONNECTIVITY, _DEGREE, _NEIGHBORS, _endpoints, _non_overlapping, repair_gaps,
)
from .repair_review import apply_rejections

VARIANTS = (
    "baseline", "guided", "junction", "combined", "guarded", "guarded-carriageway",
    "guarded-opening", "guarded-opening-refined",
)
MIN_CONTINUATION = 8.0
MAX_FRAGMENT_RADIUS_RATIO = 2.5
MIN_PARALLEL_STATIONS = 8
PROFILE_FRACTIONS = np.linspace(-0.05, 1.05, 23)
PROFILE_CENTER = (PROFILE_FRACTIONS >= 0.18) & (PROFILE_FRACTIONS <= 0.82)


def _window(points, shape, padding):
    return tuple(slice(max(0, min(axis) - padding), min(size, max(axis) + padding + 1))
                 for axis, size in zip(zip(*points), shape))


def _has_probability_ridge(probabilities, pixels, direction, *, require_center_peak=False):
    """Compare support in the gap with parallel strips three pixels away."""
    middle = pixels[1:-1] if len(pixels) >= 5 else pixels
    normal = np.array((-direction[1], direction[0]))
    flank_pixels = np.rint(np.concatenate((middle + 3 * normal, middle - 3 * normal))).astype(int)
    inside = ((0 <= flank_pixels) & (flank_pixels < probabilities.shape)).all(axis=1)
    if sum(inside) < len(middle):
        return False
    flank = probabilities[tuple(flank_pixels[inside].T)]
    center = probabilities[tuple(middle.T)]
    support = center.mean()
    if support < max(1.25 * flank.mean(), flank.mean() + 0.015):
        return False
    if not require_center_peak:
        return True
    # A nearby stronger strip can be the true continuation at a junction.
    for side in (normal, -normal):
        adjacent = np.rint(middle + side).astype(int)
        if np.any((adjacent < 0) | (adjacent >= probabilities.shape)):
            return False
        if support < 1.05 * probabilities[tuple(adjacent.T)].mean():
            return False
    return True


def _search_bridge(start: Pixel, end: Pixel, labels, probabilities, blocked, threshold, method, *, center_peak=False):
    """Find one short supported path without touching a third component."""
    minimum_ratio, mean_ratio = (0.25, 0.55) if method == "guided" else (0.08, 0.40)
    width = 2.0 if method == "guided" else 1.5
    crop = _window((start, end), labels.shape, padding=4)
    offset = np.asarray([axis.start for axis in crop])
    local_start, local_end = tuple(np.asarray(start) - offset), tuple(np.asarray(end) - offset)
    local_labels = labels[crop]
    scores = probabilities[crop]
    start_component, end_component = labels[start], labels[end]
    chord = np.subtract(end, start, dtype=float)
    distance = np.linalg.norm(chord)
    direction = chord / distance
    row, column = np.ogrid[:scores.shape[0], :scores.shape[1]]
    dr, dc = row - local_start[0], column - local_start[1]
    along = dr * direction[0] + dc * direction[1]
    across = np.abs(dr * direction[1] - dc * direction[0])
    third = ~np.isin(local_labels, (0, start_component, end_component))
    third_halo = ndimage.binary_dilation(third, structure=_CONNECTIVITY)
    may_add = (scores >= threshold * minimum_ratio) & ~third_halo
    allowed = (across <= width) & (along >= -1e-7) & (along <= distance + 1e-7) & ~third
    allowed &= (local_labels != 0) | may_add
    allowed &= ~blocked[crop]
    if not (allowed[local_start] and allowed[local_end]):
        return None

    cost = np.where(allowed, 0.35 - np.log(np.maximum(scores, 1e-4)), np.inf)
    try:
        path, _ = route_through_array(cost, local_start, local_end, fully_connected=True)
    except ValueError:
        return None
    points = np.asarray(path, dtype=int)
    length = np.linalg.norm(np.diff(points, axis=0), axis=1).sum()
    if length > 1.30 * distance + 1:
        return None
    components = local_labels[tuple(points.T)]
    missing = np.flatnonzero(components == 0)
    if not missing.size:
        return None
    first, last = missing[0], missing[-1]
    if (missing.size != last - first + 1 or not np.all(components[:first] == start_component)
            or not np.all(components[last + 1:] == end_component)):
        return None
    pixels = points[missing] + offset
    gap_scores = probabilities[tuple(pixels.T)]
    mean = float(gap_scores.mean())
    if mean < threshold * mean_ratio or not _has_probability_ridge(
        probabilities, pixels, direction, require_center_peak=center_peak,
    ):
        return None
    return Bridge(start, end, tuple(map(tuple, pixels.tolist())), mean,
                  path=tuple(map(tuple, (points + offset).tolist())), method=method)


def _neighbors(padded, pixel, previous=None):
    row, col = pixel
    return [(row + dr, col + dc) for dr, dc in _NEIGHBORS
            if (row + dr, col + dc) != previous and padded[row + dr + 1, col + dc + 1]]


def _trace_branch(padded, start, neighbor, steps):
    points = [start, neighbor]
    for _ in range(steps - 1):
        onward = _neighbors(padded, points[-1], points[-2])
        if len(onward) != 1:
            break
        points.append(onward[0])
    return points


def _fragment_profile(padded, radius_map, endpoint):
    neighbor, = _neighbors(padded, endpoint.point)
    branch = _trace_branch(padded, endpoint.point, neighbor, steps=12)
    reach = dist(branch[0], branch[-1])
    # Use the short continuation on each side so tapered tips do not hide a width mismatch.
    radius = np.median(radius_map[tuple(np.asarray(branch).T)])
    return reach, radius


def _fragment_pair_supported(first, second):
    short, long = sorted((first, second))
    if long[0] < MIN_CONTINUATION:
        return False
    return bool(short[0] >= MIN_CONTINUATION
                or max(short[1], long[1]) <= MAX_FRAGMENT_RADIUS_RATIO * min(short[1], long[1]))


def _guided_candidates(endpoints, labels, scores, blocked, threshold, profiles=None):
    pairs = cKDTree([endpoint.point for endpoint in endpoints]).query_pairs(MAX_BRIDGE_DISTANCE, output_type="ndarray")
    for first, second in sorted(map(tuple, pairs.tolist())):
        start, end = endpoints[first], endpoints[second]
        if start.component == end.component:
            continue
        if profiles is not None and not _fragment_pair_supported(profiles[first], profiles[second]):
            continue
        chord = np.subtract(end.point, start.point, dtype=float)
        required_alignment = np.linalg.norm(chord) * MIN_ALIGNMENT
        if np.dot(start.outward, chord) < required_alignment or np.dot(end.outward, -chord) < required_alignment:
            continue
        bridge = _search_bridge(start.point, end.point, labels, scores, blocked, threshold, "guided")
        if bridge is not None:
            yield bridge


def _centerline_directions(padded, point, *, guarded=False):
    """Estimate the directions of the two branches at an interior centerline pixel."""
    steps = 12 if guarded else 4
    minimum = MIN_CONTINUATION if guarded else 2.5
    directions = []
    for neighbor in _neighbors(padded, point):
        branch = _trace_branch(padded, point, neighbor, steps)
        tangent = np.subtract(branch[-1], point, dtype=float)
        length = np.linalg.norm(tangent)
        if length < minimum:
            return None
        directions.append(tangent / length)
    return directions if len(directions) == 2 else None


def _transverse_road(target, approach, component, labels, skeleton, degree, padded, *, guarded=False):
    crop = _window((target,), skeleton.shape, padding=7)
    centerline = np.argwhere(skeleton[crop] & (labels[crop] == component))
    if not len(centerline):
        return False
    centerline += [axis.start for axis in crop]
    distances = np.linalg.norm(centerline - target, axis=1)
    point = tuple(centerline[distances.argmin()].tolist())
    if distances.min() > 7 or degree[point] != 2:
        return False
    directions = _centerline_directions(padded, point, guarded=guarded)
    return bool(directions is not None and np.dot(*directions) <= -0.80
                and all(abs(np.dot(approach, tangent)) <= 0.60 for tangent in directions))


def _junction_candidates(endpoints, skeleton, padded, labels, scores, blocked, threshold, *, guarded=False):
    degree = ndimage.convolve(skeleton.astype(np.uint8), _DEGREE, mode="constant")
    for start in endpoints:
        crop = _window((start.point,), labels.shape, padding=int(MAX_BRIDGE_DISTANCE))
        local = labels[crop]
        contacts = np.argwhere((local != 0) & (local != start.component))
        contacts += [axis.start for axis in crop]
        chords = contacts - start.point
        distance = np.linalg.norm(chords, axis=1)
        lateral = np.abs(chords[:, 0] * start.outward[1] - chords[:, 1] * start.outward[0])
        near = (distance <= MAX_BRIDGE_DISTANCE) & (chords @ start.outward >= MIN_ALIGNMENT * distance)
        near &= lateral <= MAX_LATERAL_OFFSET
        contacts = contacts[near]
        targets = np.unique(labels[tuple(contacts.T)])
        if len(targets) != 1:
            continue
        order = np.lexsort((lateral[near], distance[near]))
        target = tuple(contacts[order[0]].tolist())
        if not _transverse_road(target, start.outward, int(targets[0]), labels, skeleton, degree, padded, guarded=guarded):
            continue
        bridge = _search_bridge(start.point, target, labels, scores, blocked, threshold, "junction", center_peak=guarded)
        if bridge is not None:
            yield bridge


def _parallel_band_windows(bridge, labels):
    """Find neighboring parallel bands on either side of the bridge."""
    start, end = np.asarray((bridge.start, bridge.end), dtype=float)
    across = end - start
    across /= np.linalg.norm(across)
    longitudinal = np.array((-across[1], across[0]))
    midpoint = (start + end) / 2
    left_component, right_component = labels[bridge.start], labels[bridge.end]
    offsets = np.arange(-24, 25)
    stations = np.arange(6, 25)
    fit_x = np.arange(MIN_PARALLEL_STATIONS)
    for sign in (-1, 1):
        # Cross-sections start beyond the short stubs used to propose the bridge.
        positions = midpoint + sign * stations[:, None, None] * longitudinal + offsets[None, :, None] * across
        cross_sections = ndimage.map_coordinates(labels, positions.transpose(2, 0, 1), order=0, mode="constant", cval=0)
        centers = np.full((len(stations), 2), np.nan)
        for index, section in enumerate(cross_sections):
            left, right = offsets[section == left_component], offsets[section == right_component]
            if len(left) < 2 or len(right) < 2 or not 2 <= right.min() - left.max() - 1 <= 24:
                continue
            left_center, right_center = np.median(left), np.median(right)
            if left_center <= -2 and right_center >= 2:
                centers[index] = left_center, right_center

        # A persistent gap between straight, nearly parallel bands is evidence of a divider.
        for index in range(len(centers) - MIN_PARALLEL_STATIONS + 1):
            band = centers[index:index + MIN_PARALLEL_STATIONS]
            if not np.isfinite(band).all():
                continue
            slopes, intercepts = np.polyfit(fit_x, band, 1)
            residual = np.max(np.abs(band - (fit_x[:, None] * slopes + intercepts)))
            if np.max(np.abs(slopes)) <= 0.50 and abs(slopes[0] - slopes[1]) <= 0.25 and residual <= 2.0:
                first = stations[index]
                yield sign, first, slopes, intercepts - first * slopes
                break


def _crosses_parallel_carriageways(bridge, labels):
    """Detect a divider between the two guided-bridge components away from their tips."""
    return next(_parallel_band_windows(bridge, labels), None) is not None


def _divider_profile(lab_image, midpoint, across, longitudinal, stations, slopes, intercepts):
    """Measure color across the bands relative to the pavement at either edge."""
    bands = stations[:, None] * slopes + intercepts
    offsets = bands[:, :1] + np.diff(bands, axis=1) * PROFILE_FRACTIONS
    positions = midpoint + stations[:, None, None] * longitudinal + offsets[..., None] * across
    if np.any((positions < 0) | (positions > np.array(lab_image.shape[:2]) - 1)):
        return None
    section = np.stack([ndimage.map_coordinates(lab_image[..., channel], positions.transpose(2, 0, 1), order=1)
                        for channel in range(3)], axis=-1)
    left = np.median(section[:, :4], axis=1)
    right = np.median(section[:, -4:], axis=1)
    pavement = left[:, None] + (right - left)[:, None] * np.clip(PROFILE_FRACTIONS, 0, 1)[None, :, None]
    return np.median(section - pavement, axis=0)[PROFILE_CENTER]


def _matches_divider_at_join(reference, at_join):
    reference_strength = np.linalg.norm(reference, axis=1)
    distinctive = reference_strength >= 10
    if distinctive.sum() < 2 or reference_strength.max() < 14:
        return False
    reference, at_join = reference[distinctive], at_join[distinctive]
    reference_strength = reference_strength[distinctive]
    join_strength = np.linalg.norm(at_join, axis=1)
    similar = np.sum(reference * at_join, axis=1) >= 0.60 * reference_strength * join_strength
    return bool(np.mean(similar & (join_strength >= 0.50 * reference_strength)) >= 2 / 3
                and np.vdot(reference, at_join) >= 0.75 * np.linalg.norm(reference) * np.linalg.norm(at_join))


def _divider_continues_at_join(bridge, lab_image, windows):
    """Require visible median material from both sides to persist at the join."""
    start, end = np.asarray((bridge.start, bridge.end), dtype=float)
    across = (end - start) / np.linalg.norm(end - start)
    midpoint = (start + end) / 2
    normal = np.array((-across[1], across[0]))
    by_side = {window[0]: window for window in windows}
    for side in (-1, 1):
        sign, first, slopes, intercepts = by_side.get(side) or by_side[-side]
        longitudinal = sign * normal
        stations = side * sign * np.arange(first, first + MIN_PARALLEL_STATIONS)
        reference = _divider_profile(lab_image, midpoint, across, longitudinal, stations, slopes, intercepts)
        at_join = _divider_profile(lab_image, midpoint, across, longitudinal, np.arange(-2, 3), slopes, intercepts)
        if reference is None or at_join is None or not _matches_divider_at_join(reference, at_join):
            return False
    return True


def _track_divider_through_join(bridge, lab_image, window):
    """Follow one narrow median signature from a visible band through the gap."""
    sign, first, slopes, intercepts = window
    start, end = np.asarray((bridge.start, bridge.end), dtype=float)
    across = (end - start) / np.linalg.norm(end - start)
    midpoint = (start + end) / 2
    longitudinal = sign * np.array((-across[1], across[0]))
    reference = _divider_profile(lab_image, midpoint, across, longitudinal,
                                 np.arange(first, first + MIN_PARALLEL_STATIONS), slopes, intercepts)
    if reference is None:
        return False
    strength = np.linalg.norm(reference, axis=1)
    stripe_bins = np.flatnonzero(strength >= 10)
    if not stripe_bins.size:
        return False

    # Require an uninterrupted trace into the join and two pixels past its center.
    stations = np.arange(first, -3, -1)
    profiles = []
    for station in stations:
        profile = _divider_profile(lab_image, midpoint, across, longitudinal, np.array([station]), slopes, intercepts)
        if profile is None:
            return False
        profiles.append(profile)
    profiles = np.asarray(profiles)
    offsets = intercepts[0] + (intercepts[1] - intercepts[0]) * PROFILE_FRACTIONS[PROFILE_CENTER]
    center_points = midpoint + offsets[:, None] * across
    distance_to_bridge = np.linalg.norm(center_points[:, None] - np.asarray(bridge.pixels), axis=2).min(axis=1)

    for index in stripe_bins:
        samples = np.arange(max(0, index - 1), min(len(strength), index + 2))
        colors = profiles[:, samples]
        contrasts = np.linalg.norm(colors, axis=2)
        aligned = colors @ reference[index] >= 0.80 * strength[index] * contrasts
        matches = aligned & (contrasts >= 0.55 * strength[index])
        matches[stations == 0] &= distance_to_bridge[samples] <= 2.0
        reachable = matches[0]
        for row in matches[1:]:
            # A visible stripe may shift one sample to either side but cannot jump or disappear.
            reachable = row & (reachable | np.r_[False, reachable[:-1]] | np.r_[reachable[1:], False])
            if not reachable.any():
                break
        if reachable.any():
            return True
    return False


def repair_variant(original, probabilities, *, water=None, threshold=0.25, variant="baseline", image=None) -> RepairResult:
    """Evaluate a repair variant while retaining accepted baseline bridges."""
    if variant not in VARIANTS:
        raise ValueError(f"Unknown gap repair variant {variant!r}.")
    uses_imagery = variant in ("guarded-opening", "guarded-opening-refined")
    if uses_imagery:
        image = np.asarray(image)
        if image.dtype != np.uint8 or image.shape != (*np.shape(original), 3):
            raise ValueError("The opening check requires an aligned uint8 RGB aerial image.")
    baseline = repair_gaps(original, probabilities, water=water, threshold=threshold)
    if variant == "baseline":
        return baseline

    original = np.asarray(original, dtype=bool)
    probabilities = np.asarray(probabilities)
    labels, count = ndimage.label(original, structure=_CONNECTIVITY)
    if count < 2:
        return baseline
    accepted_endpoints = {point for bridge in baseline.bridges for point in (bridge.start, bridge.end)}
    endpoints = [point for point in _endpoints(original, labels) if point.point not in accepted_endpoints]
    if not endpoints:
        return baseline
    blocked = ndimage.binary_dilation(baseline.added, structure=_CONNECTIVITY)
    if water is not None:
        blocked |= ndimage.binary_dilation(np.asarray(water, dtype=bool), structure=_CONNECTIVITY)
    network, _ = ndimage.label(original | baseline.added, structure=_CONNECTIVITY)
    candidates = []
    guarded = uses_imagery or variant in ("guarded", "guarded-carriageway")
    profiles = None
    if guarded or variant in ("junction", "combined"):
        skeleton = skeletonize(original.copy(order="C"))
        padded = np.pad(skeleton, 1)
        junction_ends = endpoints
        if guarded:
            radius_map = ndimage.distance_transform_edt(original)
            profiles = [_fragment_profile(padded, radius_map, endpoint) for endpoint in endpoints]
            junction_ends = [endpoint for endpoint, (reach, _) in zip(endpoints, profiles) if reach >= MIN_CONTINUATION]
        candidates.extend(_junction_candidates(
            junction_ends, skeleton, padded, labels, probabilities, blocked, threshold, guarded=guarded,
        ))
    if (guarded or variant in ("guided", "combined")) and len(endpoints) > 1:
        candidates.extend(_guided_candidates(endpoints, labels, probabilities, blocked, threshold, profiles))
    candidates = [bridge for bridge in candidates if network[bridge.start] != network[bridge.end]
                  and bridge.end not in accepted_endpoints]
    counts = Counter(point for bridge in candidates for point in (bridge.start, bridge.end))
    unique = [bridge for bridge in candidates if counts[bridge.start] == counts[bridge.end] == 1]
    accepted = list(baseline.bridges)
    added = baseline.added.copy()
    for bridge in sorted(_non_overlapping(unique), key=lambda link: (-link.mean_probability, link.start, link.end)):
        start, end = network[bridge.start], network[bridge.end]
        if start == end:
            continue
        network[network == end] = start
        added[tuple(np.asarray(bridge.pixels).T)] = True
        accepted.append(bridge)
    result = RepairResult(added, tuple(accepted))
    if variant == "guarded-carriageway":
        # Filter after selection so declining a crossing cannot enable a competing proposal.
        crossings = {(min(bridge.start, bridge.end), max(bridge.start, bridge.end)) for bridge in accepted
                     if bridge.method == "guided" and _crosses_parallel_carriageways(bridge, labels)}
        return apply_rejections(result, crossings)
    if uses_imagery:
        crossings = set()
        lab_image = None
        for bridge in accepted:
            if bridge.method != "guided":
                continue
            windows = list(_parallel_band_windows(bridge, labels))
            if not windows:
                continue
            if lab_image is None:
                lab_image = rgb2lab(image)
            continuous = _divider_continues_at_join(bridge, lab_image, windows)
            if not continuous and variant == "guarded-opening-refined" and len(windows) == 1:
                continuous = _track_divider_through_join(bridge, lab_image, windows[0])
            if continuous:
                crossings.add((min(bridge.start, bridge.end), max(bridge.start, bridge.end)))
        return apply_rejections(result, crossings)
    return result
