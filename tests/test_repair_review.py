import json
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

if any(find_spec(package) is None for package in ("scipy", "skimage")):
    raise unittest.SkipTest("Install requirements-repair.txt to test reviewed joins")

from reliefroute.repair import Bridge, RepairResult
from reliefroute.repair_review import apply_rejections, load_rejections


class RepairReviewTest(unittest.TestCase):
    def test_reversed_review_endpoints_only_remove_the_selected_bridge_on_its_tile(self):
        rejected = Bridge((3, 4), (3, 7), ((3, 5), (3, 6)), 0.17, method="guided")
        retained = Bridge((5, 4), (5, 7), ((5, 5), (5, 6)), 0.19, method="junction")
        all_pixels = np.zeros((10, 10), dtype=bool)
        all_pixels[3, 5:7] = all_pixels[5, 5:7] = True
        result = RepairResult(all_pixels, (rejected, retained))
        with TemporaryDirectory() as directory:
            path = Path(directory) / "rejections.json"
            path.write_text(json.dumps({"manifest_sha256": "valid", "rejections": [
                {"tile_id": "tile_a", "start_rc": [3, 7], "end_rc": [3, 4]},
            ]}), encoding="utf-8")
            joins = load_rejections(path, "valid")
        filtered = apply_rejections(result, joins["tile_a"])
        self.assertEqual(filtered.bridges, (retained,))
        self.assertFalse(filtered.added[3].any())
        self.assertTrue(filtered.added[5, 5:7].all())
        self.assertTrue(result.added[3, 5:7].all())
        self.assertIs(apply_rejections(result, joins.get("tile_b", set())), result)

    def test_review_file_from_another_manifest_is_rejected(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "rejections.json"
            path.write_text('{"manifest_sha256": "another", "rejections": []}', encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "does not match this dataset manifest"):
                load_rejections(path, "current")


if __name__ == "__main__":
    unittest.main()
