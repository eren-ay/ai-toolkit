"""Offline tests for the automatic analysis path. No GPU, photos or real weights."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
from PIL import Image

import garment
import muse
import sapiens_analysis as sa
import subject
import visual_checks as vc


class AutomaticAnalysis(unittest.TestCase):
    def setUp(self):
        self.frame = Image.new("RGB", (320, 480), "navy")
        self.labels = np.zeros((480, 320), np.uint8)
        self.labels[24:103, 120:190] = 3
        self.labels[103:240, 90:230] = 23
        self.labels[240:415, 112:200] = 13
        self.joints = {
            "nose": [155, 60, 0.96],
            "left_shoulder": [110, 110, 0.99],
            "right_shoulder": [210, 110, 0.97],
            "left_hip": [140, 240, 0.87],
            "right_hip": [180, 240, 0.92],
            "left_knee": [145, 315, 0.94],
            "left_ankle": [146, 431, 0.97],
            "left_forefinger4": [140, 65, 0.99],
        }
        self.row = self.labels, self.joints

    def test_muse_uses_parts_without_sam(self):
        def reply(content, schema, name, tokens):
            if name == "visual_tools":
                return {"zoom": "face", "garment_color": "pants"}
            return {"observations": "No change."}

        with (
            patch.object(sa, "analyze", return_value=[self.row, self.row]),
            patch.object(subject, "locate", side_effect=AssertionError),
            patch.object(subject, "predict", side_effect=AssertionError),
            patch.object(muse, "complete", side_effect=reply),
        ):
            text, evidence = muse.inspect_detail(
                self.frame, self.frame, [], "", lambda _: None
            )
            self.assertIn("face:", text)
            self.assertIn("outfit:", text)
            self.assertFalse(
                evidence.subject.hands
            )  # A predicted fingertip without hand pixels is weak evidence.
            self.assertEqual(
                garment.sample_stats(evidence.subject, "pants")[0], ["blue"] * 3
            )
            self.assertIsNone(garment.sample_stats(evidence.subject, "unknown"))

    def test_reject_missing_or_misaligned_face(self):
        self.assertIsNone(vc.person(self.frame, self.labels, {}))
        self.assertIsNone(
            vc.person(self.frame, self.labels, dict(self.joints, nose=[130, 180, 0.98]))
        )
        self.assertIsNone(
            vc.person(self.frame, self.labels, dict(self.joints, nose=[151, 70, 0.1]))
        )

    def test_sizes_use_matching_weights_and_separate_caches(self):
        keys = set()
        for value in ("0.4B", "0.8b", "1B"):
            size = sa.model_size(value)
            with (
                patch.object(sa, "SIZE", size),
                patch.object(sa, "revision", return_value="same"),
            ):
                paths = sa.model_paths()
                for task in ("SEG", "POSE"):
                    self.assertIn(f"sapiens2_{size}_", paths[task + "_CONFIG"].name)
                    self.assertEqual(
                        paths[task + "_WEIGHTS"].name,
                        f"sapiens2_{size}_{task.lower()}.safetensors",
                    )
                keys.add(sa.key(self.frame))
        self.assertEqual(len(keys), 3)
        with self.assertRaises(ValueError):
            sa.model_size("0.5b")

    def test_cache_and_edit_invalidation(self):
        def fake_worker(args, **kwargs):
            for name, path in sa.model_paths().items():
                self.assertEqual(kwargs["env"]["PAIR_SAPIENS_" + name], str(path))
            paths = list(Path(args[-1]).glob("*.png"))
            self.assertEqual(len(paths), 1)
            for p in paths:
                cv2.imwrite(str(p.with_suffix(".mask.png")), self.labels)
                p.with_suffix(".json").write_text("{}")

        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(sa, "CACHE", Path(tmp)),
            patch.object(sa, "revision", return_value="1") as rev,
            patch.object(sa.subprocess, "run", side_effect=fake_worker) as run,
            patch.object(sa, "counts", {"hits": 0, "misses": 0}),
        ):
            self.assertEqual(len(sa.analyze([self.frame, self.frame.copy()])), 2)
            self.assertTrue(np.array_equal(sa.analyze([self.frame])[0][0], self.labels))
            self.assertEqual(run.call_count, 1)
            self.frame.putpixel((3, 3), (255, 0, 0))
            sa.analyze([self.frame])
            self.assertEqual(run.call_count, 2)
            rev.return_value = "2"
            sa.analyze([self.frame])
            self.assertEqual(run.call_count, 3)
            self.assertEqual(len(list(Path(tmp).iterdir())), 3)
