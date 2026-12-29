"""Small Ideogram regression tests. No model downloads or training data."""

import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

# Import only Ideogram. The full extension registry initializes unrelated CUDA
# kernels at import time, even when running the CPU tests.
_MODELS = Path(__file__).resolve().parents[1] / "extensions_built_in" / "diffusion_models"
with patch.object(sys, "path", [str(_MODELS), *sys.path]):
    from ideogram4.src.transformer import Ideogram4Config, Ideogram4MRoPE


class RotaryPrecisionTest(unittest.TestCase):
    def check_precision(self, device):
        cfg = Ideogram4Config()
        rope = Ideogram4MRoPE(
            cfg.emb_dim // cfg.num_heads, cfg.rope_theta, cfg.mrope_section
        )
        positions = torch.tensor(
            [[[0, 0, 0], [1, 2, 3], [65536, 65537, 65599], [65536, 65601, 65602]]],
            device=device,
        )
        table = rope.inv_freq.to(device).clone()
        expected = rope.to(device)(positions)
        for dtype in (torch.float32, torch.bfloat16, torch.float16):
            with self.subTest(device=device, dtype=dtype):
                rope.to(dtype=dtype)
                torch.testing.assert_close(rope.inv_freq, table, atol=0, rtol=0)
                with torch.autocast(device, dtype=torch.bfloat16):
                    actual = rope(positions)
                torch.testing.assert_close(actual, expected, atol=0, rtol=0)
                self.assertNotIn("inv_freq", rope.state_dict())

    def test_cpu(self):
        self.check_precision("cpu")

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    def test_cuda(self):
        self.check_precision("cuda")
