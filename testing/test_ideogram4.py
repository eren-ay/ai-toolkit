"""Small Ideogram regression tests. No model downloads or training data."""

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

# Import only Ideogram. The full extension registry initializes unrelated CUDA
# kernels at import time, even when running the CPU tests.
_MODELS = Path(__file__).resolve().parents[1] / "extensions_built_in" / "diffusion_models"
with patch.object(sys, "path", [str(_MODELS), *sys.path]):
    from ideogram4.ideogram46 import Ideogram46Model
    from ideogram4.src.pipeline import predict_velocity
    from ideogram4.src.pipeline46 import Ideogram46Pipeline
    from ideogram4.src.transformer import (
        Ideogram4Config, Ideogram4MRoPE, Ideogram4Transformer2DModel,
    )


def small_transformer():
    return Ideogram4Transformer2DModel(Ideogram4Config(
        emb_dim=256, num_layers=1, num_heads=1, intermediate_size=256,
        adanln_dim=64, in_channels=4, ref_in_channels=8, llm_features_dim=16,
    ))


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


class ReferenceGuidanceTest(unittest.TestCase):
    def sample(self, scale, references=True, steps=1, transformer=None):
        if transformer is None:
            transformer = small_transformer().eval()
        calls = []
        transformer.register_forward_pre_hook(
            lambda module, args, kwargs: calls.append(kwargs), with_kwargs=True
        )

        class Preview:
            text_features_for_references = Ideogram46Model.text_features_for_references
            generation_prompt_length = 2
            device_torch = torch.device("cpu")
            torch_dtype = torch.float32
            model_config = SimpleNamespace(model_kwargs={})
            vae_scale_factor = 8
            patch_size = 2

            def decode_latents(self, x, **kwargs):
                return x[:, :3]

        model = Preview()
        model.transformer = transformer
        Ideogram46Pipeline(model)(
            SimpleNamespace(text_embeds=[torch.ones(5, 16)]),
            SimpleNamespace(text_embeds=[torch.full((4, 16), -1.0)]) if scale > 1 else None,
            height=32, width=32, num_inference_steps=steps, guidance_scale=scale,
            ref_tokens=[torch.ones(2, 8)] if references else None,
            ref_grids=[[(1, 1), (1, 1)]] if references else None,
        )
        return calls

    def test_guidance_drops_images_and_keeps_full_negative_prompt(self):
        positive, negative = self.sample(3)
        self.assertEqual(positive["indicator"].tolist(), [[3, 3, 3, 5, 5, 2, 2, 2, 2]])
        self.assertIn("ref_latents", positive)
        self.assertNotIn("ref_latents", negative)
        self.assertEqual(negative["indicator"].tolist(), [[3, 3, 3, 3, 2, 2, 2, 2]])

    def test_default_does_not_require_negative_prompt(self):
        positive, = self.sample(1)
        self.assertIn("ref_latents", positive)

    def test_text_only_uses_complete_prompts(self):
        positive, negative = self.sample(3, references=False)
        self.assertEqual(positive["indicator"].tolist(), [[3] * 5 + [2] * 4])
        self.assertEqual(negative["indicator"].tolist(), [[3] * 4 + [2] * 4])

    def test_frozen_projection_reused_only_within_a_sample(self):
        model = small_transformer().eval().requires_grad_(False)
        lengths = []
        model.llm_cond_proj.register_forward_pre_hook(
            lambda module, args: lengths.append(args[0].shape[1])
        )
        self.sample(3, steps=3, transformer=model)
        self.assertEqual(lengths, [3, 4])
        self.sample(1, steps=2, transformer=model)
        self.assertEqual(lengths, [3, 4, 3])
        model.llm_cond_proj.requires_grad_(True)
        self.sample(1, steps=2, transformer=model)
        self.assertEqual(lengths, [3, 4, 3, 3, 3])


class CompactConditioningTest(unittest.TestCase):
    def test_mixed_references_match_full_inputs_and_gradients(self):
        model = small_transformer()
        model.enable_gradient_checkpointing()
        latents = torch.randn(2, 4, 2, 2, requires_grad=True)
        text = torch.randn(2, 3, 16, requires_grad=True)
        mask = torch.tensor([[1, 1, 1], [1, 0, 0]])
        ref = torch.randn(2, 8, requires_grad=True)
        inputs = (latents, text, ref, model.llm_cond_proj.weight, model.llm_cond_norm.weight)

        def predict(features, projected=False):
            return predict_velocity(
                model, latents, torch.tensor([0.3, 0.6]), features, mask,
                [ref, None], [[(1, 2)], []], text_is_projected=projected,
            )

        def expand_text(module, args, kwargs):
            # Reproduce the previous full-width text sequence as a baseline.
            padding = kwargs["x"].shape[1] - text.shape[1]
            kwargs["llm_features"] = torch.nn.functional.pad(text, (0, 0, 0, padding))

        with model.register_forward_pre_hook(expand_text, with_kwargs=True):
            expected = predict(text)
            expected_grads = torch.autograd.grad(expected.square().mean(), inputs)

        widths = []
        with model.llm_cond_proj.register_forward_pre_hook(
            lambda module, args: widths.append(args[0].shape[1])
        ):
            actual = predict(text)
            grads = torch.autograd.grad(actual.square().mean(), inputs)
        self.assertEqual(widths, [3])
        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(grads, expected_grads)
        torch.testing.assert_close(predict(model.project_text(text), True), expected)

    def test_image_only_skips_text_layers(self):
        model = small_transformer()
        with patch.object(model, "project_text", side_effect=AssertionError):
            result = predict_velocity(
                model, torch.randn(1, 4, 2, 2), torch.tensor([0.5]),
                torch.empty(1, 0, 16), torch.empty(1, 0),
            )
        self.assertTrue(torch.isfinite(result).all())
