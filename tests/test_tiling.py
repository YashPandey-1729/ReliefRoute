import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image

from reliefroute.data.catalog import TILE_SIZE
from reliefroute.tiling import resolve_image_scale, stitch_probabilities


class TilingTest(unittest.TestCase):
    def test_odd_image_covers_the_last_row_and_column_without_resizing(self):
        image = np.zeros((563, 997, 3), dtype=np.uint8)
        image[..., 0] = np.random.default_rng(23).integers(0, 256, size=image.shape[:2], dtype=np.uint8)

        def predict_tile(tile):
            self.assertEqual(tile.shape, (TILE_SIZE, TILE_SIZE, 3))
            return tile[..., 0].astype(np.float32) / 255

        predict = Mock(side_effect=predict_tile)
        stitched = stitch_probabilities(image, predict)

        self.assertEqual(stitched.shape, image.shape[:2])
        self.assertEqual(stitched.dtype, np.float32)
        self.assertGreater(predict.call_count, 1)
        np.testing.assert_allclose(stitched, image[..., 0] / 255, atol=1e-7)

    def test_overlap_averages_probabilities_with_equal_weights(self):
        image = np.zeros((TILE_SIZE, 961, 3), dtype=np.uint8)
        shape = (TILE_SIZE, TILE_SIZE)
        predict = Mock(side_effect=[np.full(shape, score) for score in (0.125, 0.5, 0.875)])
        stitched = stitch_probabilities(image, predict)

        self.assertEqual(predict.call_count, 3)
        # Tile origins are 0, 448, and 449 for this width and the default overlap.
        expected = np.full((961,), 0.875, dtype=np.float32)
        expected[:448] = 0.125
        expected[448] = 0.3125
        expected[449:512] = 0.5
        expected[512:960] = 0.6875
        np.testing.assert_array_equal(stitched, np.broadcast_to(expected, stitched.shape))

    def test_short_dimensions_are_edge_padded_then_cropped(self):
        image = np.zeros((101, 701, 3), dtype=np.uint8)
        image[-1, :, 0] = 126

        def predict(tile):
            self.assertEqual(tile.shape, (TILE_SIZE, TILE_SIZE, 3))
            np.testing.assert_array_equal(tile[101:, :, 0], 126)
            return tile[..., 0].astype(np.float32) / 255

        stitched = stitch_probabilities(image, predict)
        np.testing.assert_allclose(stitched, image[..., 0] / 255, atol=1e-7)

        single = image[:1, :1]
        prediction = Mock(return_value=np.zeros((TILE_SIZE, TILE_SIZE), dtype=np.float32))
        self.assertEqual(stitch_probabilities(single, prediction).shape, (1, 1))
        prediction.assert_called_once()

    def test_native_tile_uses_one_prediction(self):
        image = np.zeros((TILE_SIZE, TILE_SIZE, 3), dtype=np.uint8)
        probabilities = np.full(image.shape[:2], 0.3, dtype=np.float32)
        predict = Mock(return_value=probabilities)
        np.testing.assert_array_equal(stitch_probabilities(image, predict), probabilities)
        predict.assert_called_once_with(image)

    def test_enlarged_tile_restores_the_single_prediction_to_the_original_grid(self):
        rng = np.random.default_rng(42)
        tile = rng.integers(0, 256, size=(512, 512, 3), dtype=np.uint8)
        enlarged = tile.repeat(2, axis=0).repeat(2, axis=1)
        expected = tile[..., 0].astype(np.float32) / 255
        predict = Mock(return_value=expected)
        result = stitch_probabilities(enlarged, predict, scale="auto")
        predict.assert_called_once()
        np.testing.assert_array_equal(predict.call_args.args[0], tile)
        np.testing.assert_array_equal(result, expected.repeat(2, axis=0).repeat(2, axis=1))
        self.assertEqual(result.dtype, np.float32)
        self.assertEqual(resolve_image_scale(enlarged, "native"), "native")

    def test_auto_distinguishes_interpolated_imagery_from_native_detail(self):
        rng = np.random.default_rng(23)
        native = rng.integers(0, 256, size=(1024, 1024, 3), dtype=np.uint8)
        tile = Image.fromarray(native[:512, :512])
        enlarged = np.asarray(tile.resize((1024, 1024), Image.Resampling.BICUBIC))
        self.assertEqual(resolve_image_scale(enlarged), "single")
        self.assertEqual(resolve_image_scale(native), "native")
        self.assertEqual(resolve_image_scale(np.zeros_like(native)), "native")
        self.assertEqual(resolve_image_scale(native[:512, :512], "single"), "native")
        with self.assertRaisesRegex(ValueError, "scale"):
            resolve_image_scale(native, "unknown")

    def test_one_scene_preserves_aspect_ratio_and_removes_padding(self):
        image = np.zeros((768, 1024, 3), dtype=np.uint8)
        image[384:, :, 1] = 255

        def predict(tile):
            self.assertEqual(tile.shape, (512, 512, 3))
            self.assertTrue((tile[:192, :, 1] == 0).all())
            self.assertTrue((tile[192:, :, 1] == 255).all())
            return tile[..., 1].astype(np.float32) / 255

        result = stitch_probabilities(image, predict, scale="single")
        np.testing.assert_array_equal(result, image[..., 1] / 255)

    def test_model_threshold_applies_to_the_stitched_probabilities(self):
        try:
            import torch
        except ImportError:
            self.skipTest("Install requirements-train.txt for model inference tests")
        from reliefroute.inference import RoadPredictor

        predictor = RoadPredictor(torch.nn.Identity(), "test", 0.25, 1, Path("test"), torch.device("cpu"))
        image = np.zeros((TILE_SIZE, 959, 3), dtype=np.uint8)
        first = np.full((TILE_SIZE, TILE_SIZE), 0.20, dtype=np.float32)
        second = np.full((TILE_SIZE, TILE_SIZE), 0.26, dtype=np.float32)
        with patch.object(predictor, "predict_probabilities", side_effect=[first, second]) as predict:
            mask = predictor.predict_image(image)
        self.assertEqual(predict.call_count, 2)
        self.assertEqual(mask.shape, image.shape[:2])
        self.assertEqual(mask.dtype, np.bool_)
        # The overlap averages to 0.23. Averaging already-thresholded masks would mark it as road.
        self.assertFalse(mask[:, :TILE_SIZE].any())
        self.assertTrue(mask[:, TILE_SIZE:].all())

    def test_rejects_invalid_input_or_tile_probabilities(self):
        image = np.zeros((TILE_SIZE, TILE_SIZE, 3), dtype=np.uint8)
        for invalid in (image[:0], image[..., :1], image.astype(np.float32)):
            with self.assertRaisesRegex(ValueError, "RGB"):
                stitch_probabilities(invalid, Mock())
        for overlap in (0, TILE_SIZE, 1.5):
            with self.assertRaisesRegex(ValueError, "overlap"):
                stitch_probabilities(image, Mock(), overlap=overlap)
        with self.assertRaisesRegex(ValueError, "probability map"):
            stitch_probabilities(image, Mock(return_value=np.zeros((2, 2))))
        with self.assertRaisesRegex(ValueError, "finite"):
            stitch_probabilities(image, Mock(return_value=np.full(image.shape[:2], np.nan)))


if __name__ == "__main__":
    unittest.main()
