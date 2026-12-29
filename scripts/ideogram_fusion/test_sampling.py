"""Small tensor checks for sampling masks, guidance, evaluation isolation and pose scores."""

import unittest
from types import SimpleNamespace
import torch
import numpy as np

from focus import ReferenceFocus, FocusConfig
from guidance import soft_oval, precondition, IdentityGuide, GuideConfig
from pose_score import compare
from paired import comparisons, summarize


class FocusTests(unittest.TestCase):
    def test_only_output_to_ref_changes(self):
        config = FocusConfig(start_step=0, end_step=1)
        obj = ReferenceFocus(None, None, config)
        obj.weight = torch.tensor([1.0, 2.0])
        obj.step = 0
        args = (torch.zeros(1, 6, 4),)
        source = dict(indicator=torch.tensor([[3, 5, 5, 2, 2, -1]]))
        obj.before_model(None, (), source)
        mask = torch.ones(1, 1, 6, 6, dtype=torch.bool)
        mask[:, :, :, 5] = False
        layer = SimpleNamespace(attention_backend="native")
        _, kw = obj.before_attention(layer, args, {"attn_mask": mask})
        bias = kw["attn_mask"][0, 0]
        self.assertTrue(
            torch.equal(bias[3, :5], torch.tensor([0.0, 1.0, 2.0, 0.0, 0.0]))
        )
        self.assertEqual(float(bias[:3, :5].sum()), 0.0)
        self.assertTrue(torch.isneginf(bias[:, 5]).all())
        self.assertTrue(mask[0, 0, 0, 0])
        obj.before_model(None, (), source)
        self.assertIsNone(obj.before_attention(layer, args, {"attn_mask": mask}))

    def test_oval_is_local_and_bounded(self):
        mask = soft_oval([16, 16, 32, 32], (6, 6), "cpu")
        self.assertEqual(mask[0, 0, -1, -1], 0)
        d = precondition(torch.randn(1, 128, 6, 6), mask)
        self.assertTrue((d[:, :, -1, -1] == 0).all())
        self.assertGreater(d.abs().sum(), 0)
        self.assertLessEqual(float(d.abs().max()), 2.5)
        self.assertTrue(
            torch.equal(precondition(torch.zeros_like(d), mask), torch.zeros_like(d))
        )

    def test_empty_or_ambiguous_face_skips(self):
        faces = SimpleNamespace(
            layouts=SimpleNamespace(detector=None), source=lambda _: torch.zeros(1, 512)
        )
        g = IdentityGuide(None, faces, [], GuideConfig())
        v = torch.randn(1, 128, 6, 6)
        self.assertIs(g(6, None, None, None, v, None, None, None), v)
        g.enabled = True
        g.detect = lambda _: None
        self.assertIs(
            g(6, torch.zeros_like(v), torch.tensor(0.5), None, v, None, None, None), v
        )

    def test_pose_score_missing_keypoints(self):
        mask = np.ones((4, 4), bool)
        truth = ({"nose": np.zeros(2)}, {"nose": np.zeros(2)}, mask, None)
        empty = ({}, {}, ~mask, None)
        self.assertEqual(compare(truth, truth)["pose"], 0)
        self.assertEqual(compare(empty, truth)["pose"], 0.25)
        self.assertEqual(compare(empty, truth)["silhouette"], 0)

    def test_repeat_mode_restores_process_flags_on_failure(self):
        guide = IdentityGuide.__new__(IdentityGuide)
        guide.repeatable = True
        prev = torch.are_deterministic_algorithms_enabled()
        warn = torch.is_deterministic_algorithms_warn_only_enabled()

        def fail(pred, row):
            self.assertTrue(torch.are_deterministic_algorithms_enabled())
            raise RuntimeError("test error")

        guide._direction = fail
        with self.assertRaisesRegex(RuntimeError, "test error"):
            guide.direction(None, None)
        self.assertEqual(prev, torch.are_deterministic_algorithms_enabled())
        self.assertEqual(warn, torch.is_deterministic_algorithms_warn_only_enabled())

    def test_alignment_of_evaluation_keys(self):
        def row(num):
            return {
                **{k: [num, num] for k in ("ref", "anchor", "target", "same", "other")},
                "sha": str(num),
            }

        results = {
            "eval/base/test-edit-5.png": row(0.1),
            "eval/var/test-edit-5.png": row(0.4),
            "eval/var/test-edit-6.png": row(0.5),
        }
        report = summarize(comparisons(results, "base", "var"))
        self.assertEqual((report["valid"], report["n"]), (1, 1))
        self.assertEqual(report["same"], [0.3, 0.3])


if __name__ == "__main__":
    unittest.main()
