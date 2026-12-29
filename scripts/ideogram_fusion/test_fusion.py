"""Fast deterministic checks. Synthetic tensors only, no dataset/model downloads."""

import unittest
from types import SimpleNamespace
import numpy as np
import torch
from torch import nn
import torch.utils.checkpoint

from adapters import AttentionLoRA, Fusion
from face import CANON, similarity, aligned_grid, warp
from layout import geometry, weights, Layouts, CHANNELS
from objectives import compare_geometry
from pairs import check_view
from train import Recipe, make_plan


class AdapterTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(44)
        torch.set_num_threads(2)
        self.model = nn.Module()
        self.model.layers = nn.ModuleList([nn.Module()])
        attention = nn.Module()
        attention.qkv = nn.Linear(4, 12, bias=False)
        attention.o = nn.Linear(4, 4, bias=False)
        self.model.layers[0].attention = attention
        self.model.requires_grad_(False)
        self.attn = attention

    def test_zero_start_train_restore_and_removal(self):
        lora = AttentionLoRA(self.model, rank=2, first=0)
        x = torch.randn(4, 4)
        base = self.attn.qkv(x)
        with lora.applied(self.model):
            self.assertTrue(torch.equal(self.attn.qkv(x), base))
            opt = torch.optim.SGD(lora.parameters(), lr=1.0)
            out = torch.utils.checkpoint.checkpoint(
                self.attn.qkv, x, use_reentrant=False
            )
            out.square().sum().backward()
            opt.step()
            trained = self.attn.qkv(x)
            self.assertFalse(torch.equal(trained, base))
            self.assertTrue(all(p.grad is None for p in self.model.parameters()))
            state = lora.export()
            self.assertEqual(
                set(state),
                {
                    f"diffusion_model.layers.0.attention.{proj}.lora_{key}.weight"
                    for proj in ("o", "qkv")
                    for key in ("A", "B")
                },
            )
        self.assertTrue(torch.equal(self.attn.qkv(x), base))
        restored = AttentionLoRA(self.model, rank=2, first=0)
        restored.restore(state)
        with self.assertRaisesRegex(RuntimeError, "stop"), restored.applied(self.model):
            self.assertTrue(
                torch.allclose(self.attn.qkv(x), trained, atol=0.03, rtol=0.02)
            )
            restored.strength = 0
            self.assertTrue(torch.equal(self.attn.qkv(x), base))
            raise RuntimeError("stop")
        self.assertTrue(torch.equal(self.attn.qkv(x), base))
        self.assertFalse(self.attn.qkv._forward_hooks)

    def test_fusion_zero_and_mask(self):
        f = Fusion(dim=32)
        z = torch.randn(32, 512)
        m = torch.zeros(32, len(CHANNELS))
        m[:7, 0] = 1.0
        identity = torch.randn(1, 512)
        out = f(z, m, identity)
        self.assertTrue(torch.equal(out, z))
        out.square().mean().backward()
        self.assertGreater(f.mixing[-1].weight.grad.abs().sum(), 0)
        torch.optim.SGD(f.parameters(), lr=20.0).step()
        update = f(z, m, identity)
        self.assertFalse(torch.equal(z[:7], update[:7]))
        self.assertTrue(torch.equal(z[7:], update[7:]))
        self.assertLessEqual((update - z).abs().max(), f.gain + 1e-5)
        self.assertFalse(torch.equal(f(z, m, -identity), update))
        with self.assertRaises(ValueError):
            f(z, m[:2], identity)


class GeometryTests(unittest.TestCase):
    def test_exclude_neck_and_occlusions(self):
        mask = np.zeros((128, 96), np.uint8)
        mask[12:100, 30:70] = 3
        mask[28:44, 30:44] = 6
        mask[48:50, 48:59] = 25
        points = {
            "r_center_of_iris": (36, 32, 0.9),
            "l_center_of_iris": (60, 32, 0.9),
            "left_wrist": (34, 33, 0.9),
        }
        m = geometry(mask, points, (30, 10, 70, 65), None, mask.shape)
        self.assertEqual(m[92, 51, 0], 0)
        self.assertEqual(m[32, 36, 5], 0)
        self.assertGreater(m[32, 60, 5], 0.5)
        self.assertEqual(m[32, 36, 2], 1)
        self.assertGreater(m[49, 53, 7], 0.8)
        crop = geometry(mask, points, (30, 10, 70, 65), (30, 10, 70, 65), (55, 40))
        self.assertTrue(torch.allclose(m[10:65, 30:70, :-1], crop[:, :, :-1]))
        w = weights(m)
        self.assertAlmostEqual(float(w.mean()), 1.0, places=5)
        self.assertGreater(w[0, 0, 32, 60], w[0, 0, 92, 51])
        self.assertTrue(torch.equal(weights(torch.zeros_like(m)), torch.ones_like(w)))

    def test_alignment_gradient(self):
        source = CANON * 1.42 + [12, 17]
        affine = similarity(source)
        recovered = source @ affine[:, :2].T + affine[:, 2]
        np.testing.assert_allclose(recovered, CANON, atol=1e-6)
        f = torch.randn(1, 3, 200, 200, requires_grad=True)
        patch = warp(f, aligned_grid(source, 200, 200, "cpu"))
        self.assertEqual(tuple(patch.shape), (1, 3, 112, 112))
        mask = torch.ones_like(patch[:, :1])
        self.assertEqual(compare_geometry(patch, patch, mask).item(), 0)
        compare_geometry(patch, patch * 0, mask).backward()
        self.assertGreater(f.grad.abs().sum().item(), 0)
        with self.assertRaises(ValueError):
            similarity(np.zeros((5, 2)))

    def test_training_targets_blocked_as_references(self):
        dummy = SimpleNamespace(views={"t": {"side": "target"}})
        with self.assertRaises(ValueError):
            Layouts.for_refs(dummy, {"refs": [("t", 16, None)]}, [(1, 1)])


class SplitTests(unittest.TestCase):
    def test_holdout_and_marks(self):
        v = {
            "name": "char-1/sample.png",
            "side": "ref",
            "updated": 9,
            "folder": "char-1",
            "pixels": "abc",
        }
        views = {"1_01_ref": v, "1_19_ref": v}
        choices = {v["name"]: dict(updated=9, role="both")}
        check_view("1_01_ref", "ref", 1, views, choices, set())
        for key, role, blocked in [
            ("1_01_ref", "target", set()),
            ("1_01_ref", "ref", {"abc"}),
            ("1_19_ref", "ref", set()),
        ]:
            with self.assertRaises(ValueError):
                check_view(key, role, 1, views, choices, blocked)
        choices[v["name"]]["role"] = "skip"
        with self.assertRaises(ValueError):
            check_view("1_01_ref", "ref", 1, views, choices, set())

    def test_deterministic_matched_plan(self):
        rows = [
            dict(
                char=c,
                target=f"{c}_{i}",
                ref=f"r{j}",
                anchor="a",
                single="one",
                two="two",
                rotation=j,
            )
            for i in range(5)
            for j in (0, 1)
            for c in (1, 2)
        ]
        ev = SimpleNamespace(
            views={s["target"]: dict(size=[345, 650]) for s in rows},
            box=lambda _: (0, 0, 30, 30),
        )
        plan = make_plan(rows, ev, Recipe(), 10)
        self.assertEqual(plan, make_plan(rows, ev, Recipe(extra=True, fusion=True), 10))
        self.assertTrue(
            all(
                s["target"].startswith("1_")
                and s["width"] % 32 == s["height"] % 32 == 0
                for s in plan
            )
        )
        self.assertEqual(len({(s["target"], s["refs"][0][0]) for s in plan}), 10)


if __name__ == "__main__":
    unittest.main()
