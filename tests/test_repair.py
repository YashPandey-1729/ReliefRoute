import unittest
from importlib.util import find_spec

import numpy as np

if any(find_spec(package) is None for package in ("scipy", "skimage")):
    raise unittest.SkipTest("Install requirements-repair.txt to test gap repair")

from scipy import ndimage
from skimage.draw import line

from reliefroute.repair import repair_gaps
from reliefroute.repair_experimental import _fragment_pair_supported, _has_probability_ridge, repair_variant
from reliefroute.repair_extended import repair_extended


class GapRepairTest(unittest.TestCase):
    def setUp(self):
        self.roads = np.zeros((48, 48), dtype=bool)
        self.roads[18, 6:17] = True
        self.roads[18, 24:36] = True
        self.probabilities = np.where(self.roads, 0.9, 0.04).astype(np.float32)
        self.probabilities[18, 17:24] = 0.22

    def test_facing_ends_with_probability_support_restore_a_route(self):
        before = self.roads.copy()
        result = repair_gaps(self.roads, self.probabilities)

        self.assertEqual(len(result.bridges), 1)
        bridge = result.bridges[0]
        self.assertEqual((bridge.start, bridge.end), ((18, 16), (18, 24)))
        self.assertEqual(bridge.pixels, tuple((18, column) for column in range(17, 24)))
        self.assertEqual(result.added.dtype, np.bool_)
        self.assertEqual(int(result.added.sum()), 7)
        self.assertEqual(ndimage.label(self.roads | result.added)[1], 1)
        self.assertFalse(np.any(result.added & self.roads))
        np.testing.assert_array_equal(self.roads, before)

    def test_water_on_or_next_to_the_proposed_gap_blocks_it(self):
        for row in (17, 18):
            with self.subTest(row=row):
                water = np.zeros_like(self.roads)
                water[row, 20] = True
                self.assertFalse(repair_gaps(self.roads, self.probabilities, water=water).bridges)

        water = np.zeros_like(self.roads)
        water[16, 20] = True
        self.assertEqual(len(repair_gaps(self.roads, self.probabilities, water=water).bridges), 1)

    def test_each_gap_pixel_and_mean_confidence_are_required(self):
        weak = self.probabilities.copy()
        weak[18, 20] = 0.04
        self.assertFalse(repair_gaps(self.roads, weak).bridges)

        weak[18, 17:24] = 0.14
        self.assertFalse(repair_gaps(self.roads, weak).bridges)

    def test_parallel_offset_and_perpendicular_tangent_are_rejected(self):
        for turn in (False, True):
            with self.subTest(perpendicular=turn):
                roads = self.roads.copy()
                roads[18, 24:36] = False
                if turn:
                    roads[18:30, 24] = True
                else:
                    roads[20, 24:36] = True
                probabilities = np.where(roads, 0.9, 0.22)
                self.assertFalse(repair_gaps(roads, probabilities).bridges)

    def test_nearby_unrelated_component_blocks_bridge(self):
        roads = self.roads.copy()
        roads[17, 20] = True
        self.assertFalse(repair_gaps(roads, self.probabilities).bridges)

    def test_ambiguous_partner_rejects_both_connections(self):
        roads = self.roads.copy()
        roads[18, 24:36] = False
        roads[17, 24:36] = True
        roads[19, 24:36] = True
        for row in (17, 19):
            isolated = roads.copy()
            isolated[row, 24:36] = False
            self.assertEqual(len(repair_gaps(isolated, np.where(isolated, 0.9, 0.22)).bridges), 1)
        self.assertFalse(repair_gaps(roads, np.where(roads, 0.9, 0.22)).bridges)

    def test_crossing_bridges_are_rejected(self):
        roads = np.zeros_like(self.roads)
        roads[24, 5:21] = roads[24, 29:43] = True
        self.assertEqual(len(repair_gaps(roads, np.where(roads, 0.9, 0.22)).bridges), 1)
        roads[5:21, 24] = roads[29:43, 24] = True
        self.assertFalse(repair_gaps(roads, np.where(roads, 0.9, 0.22)).bridges)


class ExtendedRepairTest(unittest.TestCase):
    def test_long_gap_needs_model_evidence_and_respects_flood_mask(self):
        roads = np.zeros((64, 80), dtype=bool)
        roads[30, 8:24] = roads[30, 49:68] = True
        image = np.zeros((*roads.shape, 3), dtype=np.uint8)
        scores = np.where(roads, 0.9, 0.01).astype(np.float32)
        evidence = scores.copy()
        evidence[30, 24:49] = 0.17

        self.assertFalse(repair_gaps(roads, evidence).bridges)
        self.assertFalse(repair_extended(roads, scores, image).bridges)
        result = repair_extended(roads, scores, image, evidence=evidence)
        self.assertEqual([bridge.method for bridge in result.bridges], ["extended"])
        self.assertTrue(result.added[30, 24:49].all())
        self.assertFalse(np.any(result.added & roads))

        water = np.zeros_like(roads)
        water[29, 36] = True
        self.assertFalse(repair_extended(roads, scores, image, evidence=evidence, water=water).bridges)


class ExperimentalRepairTest(unittest.TestCase):
    def test_guided_path_recovers_a_diagonal_gap_and_respects_water(self):
        roads = np.zeros((48, 48), dtype=bool)
        roads[line(10, 10, 15, 18)] = True
        roads[line(21, 23, 24, 31)] = True
        scores = np.where(roads, 0.95, 0.01).astype(np.float32)
        ridge = ((16, 19), (17, 20), (18, 20), (19, 21), (20, 22))
        scores[tuple(np.asarray(ridge).T)] = 0.17
        self.assertFalse(repair_gaps(roads, scores).bridges)
        result = repair_variant(roads, scores, variant="guided")
        self.assertEqual([bridge.method for bridge in result.bridges], ["guided"])
        self.assertTrue(result.added[18, 20])
        np.testing.assert_array_equal(repair_variant(roads, scores, variant="guarded").added, result.added)
        np.testing.assert_array_equal(repair_variant(roads, scores, variant="guarded-carriageway").added, result.added)
        water = np.zeros_like(roads)
        water[18, 21] = True
        self.assertFalse(repair_variant(roads, scores, water=water, variant="guided").bridges)

    def test_junction_requires_a_transverse_road_and_a_probability_ridge(self):
        roads = np.zeros((48, 48), dtype=bool)
        roads[7:19, 24] = True
        roads[26:29, 5:43] = True
        scores = np.where(roads, 0.95, 0.01).astype(np.float32)
        scores[19:26, 24] = 0.12
        self.assertFalse(repair_gaps(roads, scores).bridges)
        result = repair_variant(roads, scores, variant="junction")
        self.assertEqual([bridge.method for bridge in result.bridges], ["junction"])
        self.assertEqual(result.bridges[0].end, (26, 24))
        np.testing.assert_array_equal(repair_variant(roads, scores, variant="guarded").added, result.added)
        np.testing.assert_array_equal(repair_variant(roads, scores, variant="guarded-carriageway").added, result.added)

        water = np.zeros_like(roads)
        water[22, 25] = True
        self.assertFalse(repair_variant(roads, scores, water=water, variant="junction").bridges)
        uniform = np.where(roads, 0.95, 0.12).astype(np.float32)
        self.assertFalse(repair_variant(roads, uniform, variant="junction").bridges)

        roads[26:29, 5:43] = False
        roads[26:43, 24] = True
        scores = np.where(roads, 0.95, 0.01).astype(np.float32)
        scores[19:26, 24] = 0.12
        self.assertFalse(repair_variant(roads, scores, variant="junction").bridges)

    def test_junction_does_not_jump_from_a_parallel_road(self):
        roads = np.zeros((48, 48), dtype=bool)
        roads[6:20, 21] = True
        roads[6:42, 24:27] = True
        scores = np.where(roads, 0.95, 0.01).astype(np.float32)
        scores[19:23, 21:24] = np.where(roads[19:23, 21:24], 0.95, 0.20)
        self.assertFalse(repair_variant(roads, scores, variant="junction").bridges)

    def test_guarded_path_rejects_two_short_fragments(self):
        roads = np.zeros((48, 48), dtype=bool)
        roads[18, 9:15] = roads[18, 22:28] = True
        scores = np.where(roads, 0.95, 0.01).astype(np.float32)
        scores[18, 15:22] = 0.16
        self.assertEqual(len(repair_variant(roads, scores, variant="guided").bridges), 1)
        self.assertFalse(repair_variant(roads, scores, variant="guarded").bridges)

        roads[18, 5:9] = True
        scores[18, 5:9] = 0.95
        self.assertEqual(len(repair_variant(roads, scores, variant="guarded").bridges), 1)

    def test_guarded_path_checks_width_when_one_fragment_is_short(self):
        self.assertFalse(_fragment_pair_supported((6.0, 1.0), (12.0, 3.0)))
        self.assertTrue(_fragment_pair_supported((6.0, 1.0), (12.0, 2.0)))

    def test_guarded_junction_needs_room_on_both_sides_of_the_through_road(self):
        roads = np.zeros((48, 48), dtype=bool)
        roads[7:19, 24] = True
        roads[26:29, 18:31] = True
        scores = np.where(roads, 0.95, 0.01).astype(np.float32)
        scores[19:26, 24] = 0.12
        self.assertEqual(len(repair_variant(roads, scores, variant="junction").bridges), 1)
        self.assertFalse(repair_variant(roads, scores, variant="guarded").bridges)

    def test_guarded_junction_rejects_a_short_approaching_spur(self):
        roads = np.zeros((48, 48), dtype=bool)
        roads[13:19, 24] = True
        roads[26:29, 5:43] = True
        scores = np.where(roads, 0.95, 0.01).astype(np.float32)
        scores[19:26, 24] = 0.12
        self.assertEqual(len(repair_variant(roads, scores, variant="junction").bridges), 1)
        self.assertFalse(repair_variant(roads, scores, variant="guarded").bridges)

    def test_guarded_junction_rejects_a_stronger_adjacent_strip(self):
        scores = np.full((24, 24), 0.01, dtype=np.float32)
        path = np.array([(row, 10) for row in range(6, 14)])
        direction = np.array([1.0, 0.0])
        scores[6:14, 10] = 0.12
        self.assertTrue(_has_probability_ridge(scores, path, direction, require_center_peak=True))
        scores[6:14, 11] = 0.14
        self.assertTrue(_has_probability_ridge(scores, path, direction))
        self.assertFalse(_has_probability_ridge(scores, path, direction, require_center_peak=True))

    def test_carriageway_guard_blocks_facing_stubs_across_parallel_roads(self):
        roads = np.zeros((72, 72), dtype=bool)
        roads[8:63, 16:19] = roads[8:63, 39:42] = True
        roads[36, 18:28] = roads[36, 31:40] = True
        scores = np.where(roads, 0.95, 0.01).astype(np.float32)
        scores[36, 28:31] = 0.16

        for rotation in (0, 1, 2, 3):
            with self.subTest(rotation=rotation):
                original = np.rot90(roads, rotation)
                probabilities = np.rot90(scores, rotation)
                guarded = repair_variant(original, probabilities, variant="guarded")
                self.assertEqual([bridge.method for bridge in guarded.bridges], ["guided"])
                filtered = repair_variant(original, probabilities, variant="guarded-carriageway")
                self.assertFalse(filtered.bridges)
                self.assertFalse(filtered.added.any())

    def test_opening_check_distinguishes_a_visible_divider_from_open_pavement(self):
        roads = np.zeros((72, 72), dtype=bool)
        roads[8:63, 16:19] = roads[8:63, 39:42] = True
        roads[36, 18:28] = roads[36, 31:40] = True
        scores = np.where(roads, 0.95, 0.01).astype(np.float32)
        scores[36, 28:31] = 0.16
        divider = np.full((72, 72, 3), 66, dtype=np.uint8)
        divider[:, 27:33] = (178, 167, 128)
        opening = divider.copy()
        opening[31:42, 27:33] = 66

        for rotation in (0, 1):
            original = np.rot90(roads, rotation)
            probabilities = np.rot90(scores, rotation)
            with self.subTest(rotation=rotation):
                continuous = repair_variant(original, probabilities, variant="guarded-opening",
                                            image=np.rot90(divider, rotation))
                interrupted = repair_variant(original, probabilities, variant="guarded-opening",
                                             image=np.rot90(opening, rotation))
                self.assertFalse(continuous.bridges)
                self.assertEqual([bridge.method for bridge in interrupted.bridges], ["guided"])

    def test_opening_check_requires_aligned_rgb_imagery(self):
        with self.assertRaisesRegex(ValueError, "aligned uint8 RGB aerial image"):
            repair_variant(np.zeros((48, 48), dtype=bool), np.zeros((48, 48)), variant="guarded-opening")

    def test_refined_opening_tracks_a_visible_thin_divider_with_one_sided_road_bands(self):
        roads = np.zeros((72, 72), dtype=bool)
        roads[8:37, 16:19] = roads[8:37, 39:42] = True
        roads[36, 18:28] = roads[36, 31:40] = True
        scores = np.where(roads, 0.95, 0.01).astype(np.float32)
        scores[36, 28:31] = 0.16
        divider = np.full((72, 72, 3), 66, dtype=np.uint8)
        divider[:39, 29:31] = (153, 142, 116)
        opening = divider.copy()
        opening[33:42, 29:31] = 66

        earlier = repair_variant(roads, scores, variant="guarded-opening", image=divider)
        blocked = repair_variant(roads, scores, variant="guarded-opening-refined", image=divider)
        kept = repair_variant(roads, scores, variant="guarded-opening-refined", image=opening)
        self.assertEqual([bridge.method for bridge in earlier.bridges], ["guided"])
        self.assertFalse(blocked.bridges)
        self.assertEqual(kept.bridges, earlier.bridges)


if __name__ == "__main__":
    unittest.main()
