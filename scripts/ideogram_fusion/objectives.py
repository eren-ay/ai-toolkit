"""Identity conditioning plus training-only, differentiable facial supervision."""

from __future__ import annotations
from functools import lru_cache
import numpy as np
import torch
import torch.nn.functional as F
from face import AdaFace, aligned_grid, warp
from engine import tensor_rgb


def local_gradients(rgb):
    """Luminance derivatives at two scales, relative to the target expression."""
    y = (rgb * rgb.new_tensor([0.299, 0.587, 0.114])[None, :, None, None]).sum(
        1, keepdim=True
    )
    d = []
    for k in (3, 7):
        smoothed = F.avg_pool2d(y, k, stride=1, padding=k // 2)
        d.append(smoothed[:, :, :, k:] - smoothed[:, :, :, :-k])
        d.append(smoothed[:, :, k:, :] - smoothed[:, :, :-k, :])
    return d


def compare_geometry(pred, goal, mask):
    a, b = local_gradients(pred), local_gradients(goal)
    terms = []
    for p, q in zip(a, b, strict=True):
        w = F.interpolate(mask, size=p.shape[2:], mode="bilinear", align_corners=False)
        terms.append(((p - q).abs() * w).sum() / w.sum().clamp_min(1e-4))
    return torch.stack(terms).mean()


class FaceEvidence:
    def __init__(self, eng, layouts):
        self.eng = eng
        self.layouts = layouts
        self.encoder = AdaFace(eng.device)
        self.device = eng.device

    @lru_cache(maxsize=256)
    @torch.no_grad()
    def aligned(self, key):
        w, h = self.eng.views[key]["size"]
        points = self.layouts.points(key, w, h)
        if points is None:
            return None
        rgb = tensor_rgb(self.eng.image(key))[None].to(self.device) * 2 - 1
        return warp(rgb, aligned_grid(points, w, h, self.device))

    @lru_cache(maxsize=256)
    @torch.no_grad()
    def embedding(self, key):
        crop = self.aligned(key)
        if crop is None:
            return None
        return self.encoder(crop)

    @torch.no_grad()
    def source(self, refs):
        embeddings = []
        for key, _, _ in refs:
            if self.eng.views[key]["side"] != "ref":
                raise ValueError("Target data cannot be used as reference")
            feat = self.embedding(key)
            if feat is not None:
                embeddings.append(feat)
        if not embeddings:
            return torch.zeros((1, 512), device=self.device)
        return F.normalize(torch.stack(embeddings).mean(0))

    def supervised(self, predicted, key, identity):
        if self.eng.views[key]["side"] != "target":
            raise ValueError("Wrong role")
        h, w = [i * 16 for i in predicted.shape[-2:]]
        points = self.layouts.points(key, w, h)
        if points is None or np.linalg.norm(points[1] - points[0]) < 12:
            return None
        grid = aligned_grid(points, w, h, self.device)
        # Only decode the required area, with 6 latent cells of context.
        transformed = (grid[0].detach().cpu().numpy() + 1) * [w / 2, h / 2]
        l, t = np.maximum(0, np.floor(transformed.min((0, 1)) / 16).astype(int) - 6)
        r, b = np.minimum(
            [w // 16, h // 16], np.ceil(transformed.max((0, 1)) / 16).astype(int) + 6
        )
        pixels = self.eng.sd.decode_latents(predicted[:, :, t:b, l:r]).float()
        crop = warp(
            pixels,
            aligned_grid(
                points - [l * 16, t * 16], (r - l) * 16, (b - t) * 16, self.device
            ),
        ).clamp(-1, 1)
        goal = self.aligned(key)
        target = self.embedding(key)
        # The training image supplies the desired expression/view. Identity
        # comes from the reference and a view-tolerant target embedding.
        emb = self.encoder(crop)
        mix = F.normalize(identity * 0.55 + target * 0.45)
        identity_loss = 1.0 - (emb * mix).sum()
        # Relative luminance gradients around the observed eyes, nose and lips.
        heat = self.layouts.get(key, (h // 2, w // 2)).to(self.device)
        weight = (0.12 * heat[:, :, 0] + heat[:, :, 5:8].sum(-1)).clamp_max(1)
        mask = warp(weight[None, None], grid).clamp_min(0)
        geometry_loss = compare_geometry(crop, goal, mask)
        return identity_loss, geometry_loss
