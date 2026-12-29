"""Small NF4 regression tests. No downloaded checkpoints or network access."""

import unittest

import torch


@unittest.skipUnless(torch.cuda.is_available(), "Ideogram NF4 training requires CUDA")
class IdeogramNF4Test(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import bitsandbytes as bnb
        from extensions_built_in.diffusion_models.ideogram4.src.transformer import (
            Ideogram4Config, Ideogram4Transformer2DModel,
        )

        cls.config = Ideogram4Config(
            emb_dim=256, num_layers=1, num_heads=1, intermediate_size=512,
            adanln_dim=64, in_channels=128, ref_in_channels=512, llm_features_dim=256,
        )
        model = Ideogram4Transformer2DModel(cls.config).bfloat16()
        state = model.state_dict()
        for name, layer in model.named_modules():
            if isinstance(layer, torch.nn.Linear) and not name.endswith("adaln_modulation"):
                key = name + ".weight"
                data, stats = bnb.functional.quantize_4bit(
                    state.pop(key).cuda(), quant_type="nf4", compress_statistics=False,
                )
                state[key] = data.cpu()
                for suffix, value in stats.as_dict(packed=True).items():
                    state[key + "." + suffix] = value.cpu()
        cls.state = state

    def test_packed_forward_backward_and_unload(self):
        from extensions_built_in.diffusion_models.ideogram4.src.nf4 import load_nf4_transformer
        from extensions_built_in.diffusion_models.ideogram4.ideogram46 import Ideogram46Model
        from toolkit.lora_special import LINEAR_MODULES
        from toolkit.memory_management import MemoryManager

        model = load_nf4_transformer(self.state, torch.bfloat16)
        Ideogram46Model._rebuild_rope(model)
        model.to("cuda", dtype=torch.bfloat16)
        self.assertEqual(model.config, self.config)
        self.assertEqual(model.dtype, torch.bfloat16)
        self.assertEqual(model.input_proj.weight.dtype, torch.uint8)
        self.assertIn(type(model.layers[0].attention.qkv).__name__, LINEAR_MODULES)
        self.assertEqual(model.layers[0].adaln_modulation.weight.dtype, torch.bfloat16)
        self.assertFalse(any(p.requires_grad for p in model.parameters()))
        x = torch.randn(1, 3, 128, device="cuda", requires_grad=True)
        prediction = model(
            x=x, llm_features=torch.randn(1, 3, 256, device="cuda"),
            ref_latents=torch.randn(1, 3, 512, device="cuda"),
            indicator=torch.tensor([[3, 5, 2]], device="cuda"),
            segment_ids=torch.zeros(1, 3, device="cuda", dtype=torch.long),
            position_ids=torch.zeros(1, 3, 3, device="cuda", dtype=torch.long),
            t=torch.tensor([0.5], device="cuda"),
        )
        prediction.square().mean().backward()
        self.assertTrue(torch.isfinite(x.grad).all())
        self.assertGreater(x.grad.abs().max().item(), 0)
        MemoryManager.free(model)
        self.assertTrue(all(p.is_meta for p in model.parameters()))
        self.assertIsNone(model.input_proj.quant_state)

    def test_rejects_wrong_packed_size(self):
        from extensions_built_in.diffusion_models.ideogram4.src.nf4 import load_nf4_transformer

        state = dict(self.state)
        state["input_proj.weight"] = state["input_proj.weight"][:-1]
        with self.assertRaisesRegex(ValueError, "input_proj"):
            load_nf4_transformer(state, torch.bfloat16)

    def test_compact_text_and_fusion_reference_gradients(self):
        from extensions_built_in.diffusion_models.ideogram4.src.nf4 import load_nf4_transformer
        from extensions_built_in.diffusion_models.ideogram4.src.pipeline import predict_velocity
        from extensions_built_in.diffusion_models.ideogram4.ideogram46 import Ideogram46Model
        from scripts.ideogram_fusion.engine import Engine
        from types import SimpleNamespace
        from unittest.mock import patch

        model = load_nf4_transformer(self.state, torch.bfloat16)
        Ideogram46Model._rebuild_rope(model)
        model.to("cuda", dtype=torch.bfloat16).eval()
        model.enable_gradient_checkpointing()
        engine = Engine.__new__(Engine)
        engine.dtype = torch.bfloat16
        engine.sd = SimpleNamespace(model=model, device_torch=torch.device("cuda"))
        raw = torch.randn(3, 256, dtype=engine.dtype)
        with patch.object(engine, "textfile", return_value="unused"), patch(
            "scripts.ideogram_fusion.engine.load_file", return_value={"text": raw}
        ):
            text = engine.text("test")
        latents = torch.randn(1, 128, 2, 2, device="cuda", dtype=engine.dtype)
        t = torch.tensor([0.5], device="cuda")
        ref = torch.randn(2, 512, device="cuda", requires_grad=True)
        grids = [(1, 2)]
        expected = predict_velocity(model, latents, t, raw[None].cuda(), text[1], [ref], [grids])
        actual = engine.velocity(latents, t, text, ref, grids)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        actual.square().mean().backward()
        self.assertTrue(torch.isfinite(ref.grad).all())
        self.assertGreater(ref.grad.abs().max().item(), 0)

    def test_rejects_missing_weights(self):
        from extensions_built_in.diffusion_models.ideogram4.src.nf4 import load_nf4_transformer

        state = dict(self.state)
        del state["input_proj.bias"]
        with self.assertRaisesRegex(ValueError, "input_proj.bias"):
            load_nf4_transformer(state, torch.bfloat16)

    def test_rank_256_lora_update_preserves_packed_base(self):
        from extensions_built_in.diffusion_models.ideogram4.ideogram46 import Ideogram46Model
        from extensions_built_in.diffusion_models.ideogram4.src.nf4 import load_nf4_transformer
        from toolkit.config_modules import ModelConfig, NetworkConfig
        from toolkit.lora_special import LoRASpecialNetwork
        from toolkit.optimizer import get_optimizer
        from types import SimpleNamespace

        base = ModelConfig(arch="ideogram4.6:nf4", name_or_path="local", model_kwargs={"local_nf4": True})
        holder = Ideogram46Model("cuda", base, dtype="bf16")
        model = load_nf4_transformer(self.state, torch.bfloat16)
        holder._rebuild_rope(model)
        model.to("cuda", dtype=torch.bfloat16)
        model.enable_gradient_checkpointing()
        holder.model = model
        network = LoRASpecialNetwork(
            text_encoder=None, unet=model, lora_dim=256, alpha=256,
            train_unet=True, train_text_encoder=False, transformer_only=True,
            network_config=NetworkConfig(linear=256, linear_alpha=256),
            is_transformer=True, target_lin_modules=holder.target_lora_modules,
            base_model=holder, ignore_if_contains=["adaln_modulation"],
        )
        network.force_to(holder.device_torch, dtype=torch.float32)
        holder.network = network
        network._update_torch_multiplier()
        network.apply_to(None, model, False, True)
        network.is_active = True
        self.assertEqual(len(network.unet_loras), 5)  # fused QKV, output, W1/W2/W3
        params = list(network.parameters())
        self.assertTrue(all(p.dtype == torch.float32 for p in params))
        optimizer = get_optimizer(params, "adamw", 1e-5, {"eps": 1e-15, "betas": [0.9, 0.95], "weight_decay": 0})
        before = [p.detach().clone() for p in params]
        packed = model.layers[0].attention.qkv.weight.detach().clone()
        embeds = SimpleNamespace(text_embeds=[torch.randn(3, 256, device="cuda", dtype=torch.bfloat16)])
        x = torch.randn(1, 128, 2, 2, device="cuda", dtype=torch.bfloat16)
        pred = holder.get_noise_prediction(x, torch.tensor([500.]), embeds)
        pred.float().square().mean().backward()
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in params))
        optimizer.step()
        self.assertTrue(any(not torch.equal(a, b) for a, b in zip(params, before)))
        self.assertTrue(torch.equal(model.layers[0].attention.qkv.weight, packed))
        self.assertFalse(any(p.requires_grad for p in model.parameters()))
