"""Reversible, bounded reference-attention bias for the local Ideogram sampler."""

from contextlib import contextmanager
from dataclasses import dataclass
from extensions_built_in.diffusion_models.ideogram4.src.transformer import (
    INPUT_IMAGE_LATENT_INDICATOR,
    OUTPUT_IMAGE_INDICATOR,
)


@dataclass(frozen=True)
class FocusConfig:
    strength: float = 1.0
    first: int = 5
    end: int = 28
    start_step: int = 1
    end_step: int = 11
    primary: float = 1.0
    detail: float = 1.0
    hair: float = 0.18
    hands: float = 0.0
    torso: float = 0.0


class ReferenceFocus:
    def __init__(self, model, layouts, cfg):
        self.model = model
        self.layouts = layouts
        self.cfg = cfg
        self.weight = None
        self.step = 0

    def prepare(self, spec, refs, grids):
        m = self.layouts.for_refs(spec, grids).to(refs.device)
        face, hair, hands, clothes, _, eyes, nose, lips, torso, gesture, _, _, close = (
            m.unbind(-1)
        )
        c = self.cfg
        shape = face + 0.32 * eyes + 0.18 * nose + 0.10 * lips
        w = (
            shape
            + c.hair * hair
            + c.hands * (hands + 0.5 * gesture)
            + c.torso * (clothes + 0.4 * torso)
        ).clamp(0, 1.5)
        self.weight = w * (c.primary + (c.detail - c.primary) * close) * c.strength
        self.step = 0
        return refs

    def before_model(self, module, args, kwargs):
        indicator = kwargs["indicator"]
        if indicator.size(0) != 1 or self.weight is None:
            raise ValueError("One prepared sample required")
        self.cached = None
        self.active = (
            self.cfg.start_step <= self.step < self.cfg.end_step
            and self.cfg.strength != 0.0
        )
        self.step += 1
        if not self.active:
            return
        ref = indicator[0] == INPUT_IMAGE_LATENT_INDICATOR
        output = indicator[0] == OUTPUT_IMAGE_INDICATOR
        w = self.weight.new_zeros((indicator.size(1),))
        w[ref] = self.weight
        self.bias = w[None, :]
        self.output = output[:, None]

    def before_attention(self, module, args, kwargs):
        if not self.active:
            return
        if module.attention_backend != "native":
            raise RuntimeError("Reference bias needs SDPA")
        if self.cached is None:
            valid = kwargs["attn_mask"]
            adjusted = self.bias.to(args[0].dtype) * self.output
            # Only output queries may read the extra bias. Text, input images
            # and padding retain the original masks.
            self.cached = adjusted[None, None].masked_fill_(~valid, float("-inf"))
        kwargs["attn_mask"] = self.cached
        return args, kwargs

    @contextmanager
    def applied(self):
        handles = []
        try:
            handles.append(
                self.model.register_forward_pre_hook(
                    self.before_model, with_kwargs=True
                )
            )
            for layer in self.model.layers[self.cfg.first : self.cfg.end]:
                handles.append(
                    layer.attention.register_forward_pre_hook(
                        self.before_attention, with_kwargs=True
                    )
                )
            yield self
        finally:
            self.cached = None
            for h in handles:
                h.remove()
