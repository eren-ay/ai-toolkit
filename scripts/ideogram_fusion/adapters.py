"""Independent, removable adapters for Ideogram. No base tensor is merged or updated."""

from __future__ import annotations
import math
from contextlib import contextmanager
import torch
from torch import nn
import torch.nn.functional as F
from layout import CHANNELS


class LowRank(nn.Module):
    def __init__(self, layer, rank):
        super().__init__()
        self.lora_A = nn.Linear(layer.in_features, rank, bias=False)
        self.lora_B = nn.Linear(rank, layer.out_features, bias=False)
        nn.init.zeros_(self.lora_B.weight)

    def forward(self, x):
        # FP32 optimizer state with BFloat16 forward parity with the Studio loader.
        u = F.linear(x, self.lora_A.weight.to(x.dtype))
        return F.linear(u, self.lora_B.weight.to(x.dtype))


class AttentionLoRA(nn.Module):
    def __init__(self, model, rank=8, first=8, end=32, projections=("qkv", "o")):
        super().__init__()
        self.paths = [
            f"layers.{i}.attention.{proj}"
            for i in range(first, min(end, len(model.layers)))
            for proj in projections
        ]
        if not self.paths:
            raise ValueError("No adaptation layers")
        self.updates = nn.ModuleList(
            [LowRank(model.get_submodule(name), rank) for name in self.paths]
        )
        self.strength = 1.0

    @contextmanager
    def applied(self, model):
        handles = []

        def add(update):
            def hook(module, inputs, output):
                if self.strength == 0:
                    return output
                return output + update(inputs[0]).to(output.dtype) * self.strength

            return hook

        try:
            for path, layer in zip(self.paths, self.updates, strict=True):
                handles.append(
                    model.get_submodule(path).register_forward_hook(add(layer))
                )
            yield self
        finally:
            for handle in handles:
                handle.remove()

    def export(self):
        return {
            f"diffusion_model.{name}.{k}": param.detach()
            .to(torch.bfloat16)
            .cpu()
            .contiguous()
            for name, update in zip(self.paths, self.updates, strict=True)
            for k, param in update.state_dict().items()
        }

    def restore(self, tensors):
        if set(tensors) != set(self.export()):
            raise ValueError("Incompatible LoRA")
        for name, layer in zip(self.paths, self.updates, strict=True):
            layer.load_state_dict(
                {k: tensors[f"diffusion_model.{name}.{k}"] for k in layer.state_dict()}
            )


class Fusion(nn.Module):
    """Target-free additive reference conditioning, initially the exact base model.

    Reference-grid maps are computed at source resolution. The two projections
    keep texture and shape separate until the identity vector is introduced.
    Do not pass desired output pose data into this module.
    """

    def __init__(self, dim=160, gain=0.30):
        super().__init__()
        self.texture = nn.Linear(512, dim, bias=False)
        self.spatial = nn.Linear(len(CHANNELS), dim)
        self.identity = nn.Linear(512, dim, bias=False)
        self.mixing = nn.Sequential(
            nn.LayerNorm(dim),
            nn.SiLU(),
            nn.Linear(dim, dim),
            nn.SiLU(),
            nn.Linear(dim, 512, bias=False),
        )
        nn.init.zeros_(self.mixing[-1].weight)
        self.gain = gain
        self.strength = 1.0

    def forward(self, refs, layout, embedding):
        if refs.shape != (len(layout), 512) or layout.shape[-1] != len(CHANNELS):
            raise ValueError("Reference and evidence grids differ")
        (
            face,
            hair,
            hands,
            clothing,
            person,
            eye,
            nose,
            lip,
            body,
            gesture,
            u,
            v,
            detail,
        ) = layout.unbind(-1)
        focus = (
            (face + 0.4 * hair + 0.11 * person + 0.1 * hands + 0.05 * body)
            .clamp(0, 1)
            .unsqueeze(1)
        )
        identity_gate = (face + 0.25 * hair + 0.05 * person).clamp(0, 1).unsqueeze(1)
        tex = self.texture(F.layer_norm(refs.float(), (512,)))
        ident = self.identity(embedding.float() * math.sqrt(512))
        features = tex + self.spatial(layout * 2.5) + identity_gate * ident
        delta = self.mixing(features).tanh() * self.gain
        return refs + focus * delta * self.strength
