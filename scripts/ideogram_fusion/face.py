"""Offline face measurement and differentiable frozen identity encoder.

CVLFace AdaFace IR101 is used for the experimental identity term. Keep SFace
out of the optimizer and use it as a separate evaluation model. Only features
from the supplied references are valid as conditioning.
"""

from pathlib import Path
import hashlib
import os
import cv2 as cv
import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import load_file

_ASSETS = (
    Path(__file__).resolve().parents[2]
    / "datasets/character-consistency/pilots/char1-20-20261228-0123/dual-reference"
)
ASSETS = Path(os.getenv("PAIR_FACE_ASSETS", _ASSETS))
ADA_SHA = "2ea535a43877bd3de8091903935c783ce335be66a9f8917fae9a7a18ae4bbf56"
# Five points in OpenCV FaceRecognizerSF order, mapped to an aligned 112px square.
CANON = np.array(
    (
        (38.2946, 51.6963),
        (73.5318, 51.5014),
        (56.0252, 71.7366),
        (41.5493, 92.3655),
        (70.7299, 92.2041),
    ),
    np.float64,
)


def similarity(points, dst=CANON):
    """Least-squares similarity transform from pixel centers, no mirror."""
    source = np.array(points, np.float64).reshape(-1, 2)
    if not np.isfinite(source).all() or np.ptp(source, axis=0).min() < 2:
        raise ValueError("Invalid landmarks")
    x, y = source.T
    one, zero = np.ones_like(x), np.zeros_like(x)
    m = np.vstack(
        [np.stack([x, -y, one, zero], axis=1), np.stack([y, x, zero, one], axis=1)]
    )
    a, b, c, d = np.linalg.lstsq(m, np.asarray(dst).T.reshape(-1), rcond=None)[0]
    return np.array([[a, -b, c], [b, a, d]], np.float64)


def aligned_grid(points, width, height, device):
    """Inverse pixel map for differentiable alignment with grid_sample."""
    mat = cv.invertAffineTransform(similarity(points))
    y, x = np.mgrid[:112, :112].astype("float32")
    inv = np.stack([x, y, np.ones_like(y)], axis=-1) @ mat.T
    grid = ((inv + 0.5) * 2 / [width, height] - 1).astype(np.float32)
    return torch.from_numpy(grid)[None].to(device)


def warp(x, grid):
    return F.grid_sample(x.float(), grid, padding_mode="zeros", align_corners=False)


class Detector:
    def __init__(self, assets=ASSETS, with_sface=True):
        cv.setNumThreads(2)
        self.det = cv.FaceDetectorYN.create(
            str(assets / "analysis/face_detection_yunet_2023mar.onnx"),
            "",
            (320, 320),
            0.64,
        )
        if with_sface:
            self.sf = cv.FaceRecognizerSF.create(
                str(assets / "analysis/face_recognition_sface_2021dec.onnx"), ""
            )

    def detect(self, bgr, *, ignore_weak_distractors=False):
        for scale in (1, 2):
            if scale == 2 and max(bgr.shape[:2]) > 1500:
                continue
            inp = bgr if scale == 1 else cv.resize(bgr, None, fx=scale, fy=scale)
            self.det.setInputSize(inp.shape[1::-1])
            candidates = self.det.detect(inp)[1]
            if candidates is None:
                continue
            # A bright tree can look like a second face. In evaluation a
            # high-confidence face may disambiguate weak detections. Keep
            # ambiguous pairs unscored, and keep the training rule strict.
            if ignore_weak_distractors and candidates[:, -1].max() >= 0.90:
                candidates = candidates[candidates[:, -1] >= 0.80]
            best = max(candidates, key=lambda q: q[2] * q[3])
            if best[-1] < 0.68 or min(best[2:4]) < 22 * scale:
                continue
            if sum(q[2] * q[3] > 0.5 * best[2] * best[3] for q in candidates) > 1:
                return None
            row = best.copy()
            row[:14] /= scale
            return row
        return None

    def feature(self, bgr, row):
        face = self.sf.alignCrop(bgr, row)
        feat = self.sf.feature(face).ravel().copy()
        return face, feat / max(np.linalg.norm(feat), 1e-8)


class AdaFace:
    """Frozen IR-101. Input is a 112x112 aligned RGB tensor in [-1,1]."""

    def __init__(self, device="cpu", assets=ASSETS):
        path = assets / "research/ada.safetensors"
        with path.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != ADA_SHA:
                raise ValueError("Unexpected AdaFace weights")
        self.w = {
            k.removeprefix("model.net."): v
            for k, v in load_file(path, device=str(device)).items()
        }
        self.device = device

    def layer(self, x, k, stride=1):
        get = lambda suffix: self.w.get(k + "." + suffix)
        p = get("weight")
        if get("running_mean") is not None:
            return F.batch_norm(
                x, get("running_mean"), get("running_var"), p, get("bias")
            )
        if p.ndim == 4:
            return F.conv2d(x, p, stride=stride, padding=p.size(-1) // 2)
        if p.ndim == 2:
            return F.linear(x, p, get("bias"))
        return F.prelu(x, p)

    def __call__(self, x):
        x = x.float()
        for i in range(3):
            x = self.layer(x, "input_layer." + str(i))
        for j in range(49):
            pref = f"body.{j}."
            stride = 2 if j in (0, 3, 16, 46) else 1
            if pref + "shortcut_layer.0.weight" in self.w:
                skip = self.layer(
                    self.layer(x, pref + "shortcut_layer.0", stride),
                    pref + "shortcut_layer.1",
                )
            else:
                skip = x[:, :, ::stride, ::stride]
            for i in range(6):
                x = self.layer(x, pref + "res_layer." + str(i), stride if i == 4 else 1)
            x = x + skip
        return F.normalize(
            self.layer(
                self.layer(
                    self.layer(x, "output_layer.0").flatten(1), "output_layer.3"
                ),
                "output_layer.4",
            )
        )

    @torch.no_grad()
    def features(self, bgr):
        x = (
            torch.from_numpy(np.stack(bgr)[:, :, :, ::-1].copy())
            .permute(0, 3, 1, 2)
            .float()
            / 127.5
            - 1
        )
        return self(x.to(self.device)).cpu().numpy()
