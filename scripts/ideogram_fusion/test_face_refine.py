"""CPU-only guardrail tests for the optional second pass."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
from PIL import Image

from face_refine import blend, check_motion, locate, refine
from generate import parse_args


class FaceTests(unittest.TestCase):
    def setUp(self):
        self.im = Image.new("RGB", (240, 300), (90, 120, 160))
        self.mask = np.zeros((300, 240), np.uint8)
        self.mask[40:244, 55:184] = 3
        self.mask[138:147, 127:182] = 6
        self.mask[64:90, 60:90] = 4
        self.j = {
            "right_eye": (96, 100, 0.9),
            "left_eye": (144, 100, 0.9),
            "tip_of_chin": (120, 178, 0.8),
            "nose": (120, 130, 0.9),
        }

    def test_only_inside(self):
        region = locate(self.im, (self.mask, self.j))
        detail = Image.new("RGB", (640, 640), "white")
        out = blend(self.im, region, detail, 0.85)
        diff = np.any(np.asarray(out) != np.asarray(self.im), axis=2)
        self.assertTrue(diff[120, 120])
        self.assertFalse(diff[self.mask != 3].any())
        self.assertFalse(diff[186:].any())
        self.assertEqual(self.im.tobytes(), blend(self.im, region, detail, 0).tobytes())
        self.assertTrue(np.any((region.alpha > 0) & (region.alpha < 1)))

    def test_ambiguous(self):
        self.assertIsNone(locate(self.im, (self.mask, {})))
        self.j["tip_of_chin"] = (120, 175, 0.1)
        self.assertIsNone(locate(self.im, (self.mask, self.j)))
        out, meta = refine(
            SimpleNamespace(views={"r": {"side": "ref"}}),
            None,
            self.im,
            [("r", 1, None)],
            1,
            analysis=(self.mask, self.j),
        )
        self.assertIs(out, self.im)
        self.assertFalse(meta["applied"])

    def test_cannot_condition_on_target(self):
        with self.assertRaises(ValueError):
            refine(
                SimpleNamespace(views={"t": {"side": "target"}}),
                None,
                self.im,
                [("t", 1, None)],
                1,
            )

    def test_movement(self):
        self.im = self.im.crop((0, 0, 240, 240))
        d = Mock()
        a = np.array(
            [50, 50, 100, 150, 96, 100, 144, 100, 120, 130, 103, 158, 137, 158, 0.95]
        )
        for index in [4, 8, 11]:
            b = a.copy()
            b[index] += 10
            d.detect.side_effect = [a, b]
            self.assertTrue(check_motion(d, self.im, self.im, 48)[0])
        d.detect.side_effect = [a, a]
        self.assertIsNone(check_motion(d, self.im, self.im, 48)[0])
        d.detect.side_effect = [None, a]
        self.assertTrue(check_motion(d, self.im, self.im, 48)[0])

    def test_opt_in(self):
        args = ["--reference", "a.png", "--prompt", "Smile", "--output", "b.png"]
        self.assertIsNone(parse_args(args).refine_face)
        self.assertEqual(
            parse_args(args + ["--refine-face", "gentle"]).refine_face, "gentle"
        )
