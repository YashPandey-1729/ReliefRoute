import unittest
from io import BytesIO
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image

try:
    import streamlit as st
    import torch
    from streamlit.delta_generator import DeltaGenerator
    from streamlit.testing.v1 import AppTest
except ImportError as exc:
    raise unittest.SkipTest("Install requirements-demo.txt for Streamlit tests") from exc

from reliefroute.demo import encode_mask_png


class GapRepairAppTest(unittest.TestCase):
    def test_previewed_repair_routes_across_the_gap_until_a_flood_mask_blocks_it(self):
        st.cache_resource.clear()
        self.addCleanup(st.cache_resource.clear)
        scores = np.full((512, 512), 0.01, dtype=np.float32)
        scores[64, 32:64] = 0.9
        scores[64, 64:70] = 0.22
        scores[64, 70:105] = 0.9
        original_png = encode_mask_png(scores >= 0.25)
        predictor = Mock(threshold=0.25)
        predictor.predict_image_probabilities.return_value = scores

        tile = BytesIO()
        Image.new("RGB", (512, 512)).save(tile, "PNG")
        water = np.zeros((512, 512), dtype=bool)
        water[:, 66] = True
        incorrect_size = encode_mask_png(water[:100])

        app_path = Path(__file__).resolve().parents[1] / "app.py"
        with (
            patch("reliefroute.inference.load_predictor", return_value=predictor),
            patch.object(
                DeltaGenerator, "download_button", autospec=True, side_effect=DeltaGenerator.download_button,
            ) as download,
        ):
            app = AppTest.from_file(str(app_path)).run()
            uploads = app.get("file_uploader")
            if not hasattr(uploads[0], "set_value"):
                self.skipTest("This Streamlit version does not support uploads in AppTest")
            uploads[0].set_value([("roads.png", tile.getvalue(), "image/png")])
            app.run()
            app.button[0].click().run()
            self.assertFalse(app.exception)
            self.assertFalse(app.checkbox[0].value)

            app.checkbox[1].check().run()
            app.text_input[0].set_value("40, 64")
            app.text_input[1].set_value("900, 64")
            next(button for button in app.button if button.label == "Use these points").click().run()
            self.assertIn("Both points must be inside the image", app.warning[0].value)
            app.text_input[1].set_value("90, 64")
            next(button for button in app.button if button.label == "Use these points").click().run()
            self.assertIn("No connected route", app.warning[0].value)

            app.checkbox[0].check().run()
            self.assertFalse(app.exception)
            self.assertIn("1 proposed connection", [caption.value for caption in app.caption])
            captions = [caption.value for caption in app.caption]
            self.assertIn("Before gap repair", captions)
            self.assertIn("After gap repair · Orange marks proposed connections", captions)
            self.assertEqual(app.selectbox[1].label, "Inspect a proposed connection")
            self.assertIn("This route uses a proposed connection.", captions)
            self.assertEqual(next(metric.value for metric in app.metric if metric.label == "Route length"), "50.0 px")
            self.assertIsNone(app.number_input[0].value)

            app.number_input[0].set_value(0.5).run()
            self.assertFalse(app.exception)
            metrics = {metric.label: metric.value for metric in app.metric}
            self.assertEqual(metrics["Route length"], "25 m")
            self.assertEqual(metrics["Route length in kilometers"], "0.025 km")
            self.assertIn("This route uses a proposed connection.", [caption.value for caption in app.caption])

            app.number_input[0].set_value(0.0).run()
            self.assertIn("Meters per pixel must be a positive number.", [warning.value for warning in app.warning])
            self.assertEqual(next(metric.value for metric in app.metric if metric.label == "Route length"), "50.0 px")

            app.number_input[0].set_value(None).run()
            metrics = {metric.label: metric.value for metric in app.metric}
            self.assertEqual(metrics["Route length"], "50.0 px")
            self.assertNotIn("Route length in kilometers", metrics)

            app.toggle[0].set_value(True).run()
            self.assertFalse(app.exception)
            self.assertIn("This route uses a proposed connection.", [caption.value for caption in app.caption])
            app.toggle[0].set_value(False).run()

            app.checkbox[0].uncheck().run()
            self.assertIn("No connected route", app.warning[0].value)
            app.checkbox[0].check().run()

            app.get("file_uploader")[1].set_value([("roads_flood.png", encode_mask_png(water), "image/png")])
            app.run()
            self.assertFalse(app.exception)
            self.assertIn("No supported gaps found.", [caption.value for caption in app.caption])
            self.assertIn(
                "Flood screening excluded 1 proposal through water or its one-pixel buffer.",
                [caption.value for caption in app.caption],
            )
            self.assertIn("No connected route", app.warning[0].value)
            self.assertFalse(any(metric.label == "Route length" for metric in app.metric))

            app.get("file_uploader")[1].set_value([("roads_flood.png", incorrect_size, "image/png")])
            app.run()
            self.assertFalse(app.exception)
            self.assertTrue(app.info)
            self.assertIn("valid matching flood mask", app.info[0].value)

        self.assertEqual(predictor.predict_image_probabilities.call_count, 4)
        exported = [call.args[2] for call in download.call_args_list if call.kwargs.get("file_name") == "roads.png"]
        self.assertGreaterEqual(len(exported), 4)
        self.assertTrue(all(payload == original_png for payload in exported))
