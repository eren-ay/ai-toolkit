"""Optional reference-only facial guidance for the direct sampler.

All coordinates are estimated on the current prediction. This class has no
access to a desired output or its landmarks. The clean estimate can provide
identity evidence in the middle of denoising, subject to a reliability gate.
"""

from __future__ import annotations
from dataclasses import dataclass
import numpy as np
import torch
import torch.nn.functional as F
from face import aligned_grid, warp
from extensions_built_in.diffusion_models.ideogram4.src.pipeline import (
    unpatchify_latents,
    patchify_latents,
)


@dataclass(frozen=True)
class GuideConfig:
    strength: float = 0.18
    first: int = 5
    last: int = 10
    iterations: int = 1
    min_score: float = 0.78
    style_weight: float = 0.0
    anchor_weight: float = 0.65
    smoothing: float = 0.65


def soft_oval(row, shape, device):
    """A soft ellipse on the VAE's fine grid. Bound the change to the face."""
    h, w = shape
    l, t, bw, bh = [float(n) for n in row[:4]]
    y, x = torch.meshgrid(
        torch.arange(2 * h, device=device),
        torch.arange(2 * w, device=device),
        indexing="ij",
    )
    radius = (((x + 0.5) * 8 - (l + 0.5 * bw)) / (0.64 * bw)).square() + (
        ((y + 0.5) * 8 - (t + 0.50 * bh)) / (0.58 * bh)
    ).square()
    return ((1.25 - radius) * 1.45).clamp(0, 1)[None, None]


def precondition(grad, mask, amount=0.65):
    g = unpatchify_latents(grad)
    blurred = F.avg_pool2d(g, 3, stride=1, padding=1)
    g = torch.lerp(g, blurred, amount)
    # Normalize over the selected region. Per-coordinate clipping limits the
    # influence of an isolated bright highlight or the detector's eye corners.
    rms = (
        (g.square() * mask).sum() / (mask.sum() * g.shape[1]).clamp_min(1.0e-6)
    ).sqrt()
    unit = (g / rms.clamp_min(1.0e-6)).clamp(-2.5, 2.5)
    return patchify_latents(unit * mask)


class IdentityGuide:
    def __init__(self, eng, faces, refs, cfg: GuideConfig, *, repeatable=False):
        self.repeatable = repeatable
        self.eng = eng
        self.faces = faces
        self.detector = faces.layouts.detector
        self.cfg = cfg
        self.trace = []
        self.identity = faces.source(refs)
        if len(refs) > 1:
            primary = faces.embedding(refs[0][0])
            extra = [faces.embedding(r[0]) for r in refs[1:]]
            extra = [f for f in extra if f is not None]
            if primary is not None and extra:
                self.identity = F.normalize(
                    torch.lerp(
                        primary,
                        F.normalize(torch.stack(extra).mean(0)),
                        cfg.anchor_weight,
                    )
                )
        self.enabled = bool(self.identity.abs().sum() > 0)
        self.previous = None

    def detect(self, z):
        # Detection is intentionally detached. Never backpropagate through
        # the choice of face, which would move the comparison crop instead.
        pixels = self.eng.sd.decode_latents(z).float().clamp(-1, 1)
        bgr = (
            ((pixels[0] + 1) * 127.5)
            .round()
            .byte()
            .permute(1, 2, 0)
            .cpu()
            .numpy()[:, :, ::-1]
        ).copy()
        row = self.detector.detect(bgr, ignore_weak_distractors=True)
        if row is None or row[-1] < self.cfg.min_score:
            return None
        h, w = bgr.shape[:2]
        l, t, bw, bh = row[:4]
        if not (
            0.65 <= bh / bw < 2.0
            and l > -0.1 * bw
            and l + bw < w + 0.1 * bw
            and t > -0.2 * bh
            and t + bh < h + 0.15 * bh
        ):
            return None
        center = np.array([l + bw * 0.5, t + bh * 0.5])
        if (
            self.previous is not None
            and np.linalg.norm(center - self.previous) > max(bw, bh) * 0.8
        ):
            return None
        self.previous = center
        return row

    def direction(self, predicted, row):
        # Opt in only in the standalone process. The CUDA grid-sample
        # backward can accumulate pixels in an unpredictable order.
        if not self.repeatable:
            return self._direction(predicted, row)
        before = torch.are_deterministic_algorithms_enabled()
        warn = torch.is_deterministic_algorithms_warn_only_enabled()
        try:
            torch.use_deterministic_algorithms(True)
            return self._direction(predicted, row)
        finally:
            torch.use_deterministic_algorithms(before, warn_only=warn)

    @torch.enable_grad()
    def _direction(self, predicted, row):
        h, w = predicted.shape[-2:]
        l, t, bw, bh = row[:4]
        points = row[4:14].reshape(5, 2)
        # Decode just a context window with enough margin for the face warp.
        x1, y1 = np.maximum(
            0, np.floor([(l - 0.7 * bw) / 16, (t - 0.75 * bh) / 16]).astype(int) - 4
        )
        x2, y2 = np.minimum(
            [w, h], np.ceil([(l + 1.7 * bw) / 16, (t + 1.65 * bh) / 16]).astype(int) + 4
        )
        z = predicted[..., y1:y2, x1:x2].detach().requires_grad_(True)
        grid = aligned_grid(
            points - [x1 * 16, y1 * 16], (x2 - x1) * 16, (y2 - y1) * 16, z.device
        )
        pixels = self.eng.sd.decode_latents(z)
        if self.repeatable:
            aligned = warp(pixels.cpu(), grid.cpu()).to(pixels.device).clamp(-1, 1)
        else:
            aligned = warp(pixels, grid).clamp(-1, 1)
        # Average slightly different sampling footprints so color and sharp
        # edges are not optimized for only one alignment.
        smoothed = F.avg_pool2d(aligned, 3, 1, 1, count_include_pad=False)
        batch = torch.cat([aligned, smoothed])
        feat = self.faces.encoder(batch)
        objective = (feat * self.identity).sum(1).mean()
        g = torch.autograd.grad(objective, z, only_inputs=True)[0].detach()
        grad = torch.zeros_like(predicted)
        grad[..., y1:y2, x1:x2] = g
        mask = soft_oval(row, (h, w), grad.device)
        step = precondition(grad, mask, self.cfg.smoothing)
        if not torch.isfinite(step).all():
            raise ValueError("Nonfinite face guidance")
        return step, float(objective.detach())

    def __call__(self, i, x, t, u, v, text, refs, grids):
        cfg = self.cfg
        if not self.enabled or i < cfg.first or i > cfg.last or not cfg.strength:
            return v
        clean = x - t * v.float()
        row = self.detect(clean)
        if row is None:
            self.trace.append({"i": i, "skip": True})
            return v
        z = clean
        for k in range(cfg.iterations):
            d, score = self.direction(z, row)
            z = z + d * (cfg.strength / cfg.iterations)
            self.trace.append(
                dict(
                    i=i,
                    k=k,
                    t=float(t),
                    score=score,
                    box=row[:4].tolist(),
                    confidence=float(row[-1]),
                )
            )
        return v.float() - (z - clean) / t.clamp_min(0.10)
