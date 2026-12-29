"""Project frozen Sapiens2 evidence into the model's reference and target grids."""

from __future__ import annotations
from functools import lru_cache
import json
import cv2 as cv
import numpy as np
import torch
from snapshot import DEFAULT
import sapiens_analysis
from face import Detector

# The DOME-29 label for skin includes the neck. Eye positions come from
# pose, never from a fictitious eye segmentation category.
CHANNELS = (
    "face",
    "hair",
    "hands",
    "clothes",
    "person",
    "eyes",
    "nose",
    "mouth",
    "torso_pose",
    "hand_pose",
    "u",
    "v",
    "closeup",
)
POINTS = {
    "eyes": ("r_center_of_iris", "l_center_of_iris", "left_eye", "right_eye"),
    "nose": ("nose", "tip_of_nose"),
    "mouth": (
        "center_of_cupid_bow",
        "center_of_lower_outer_lip",
        "r_outer_corner_of_mouth",
        "l_outer_corner_of_mouth",
    ),
    "torso_pose": (
        "left_shoulder",
        "right_shoulder",
        "left_elbow",
        "right_elbow",
        "left_hip",
        "right_hip",
        "left_knee",
        "right_knee",
        "left_ankle",
        "right_ankle",
    ),
    "hand_pose": (
        "left_wrist",
        "right_wrist",
        "left_forefinger4",
        "right_forefinger4",
        "left_thumb4",
        "right_thumb4",
    ),
}


def geometry(mask, joints, face, box, grid, detected=None):
    """Return area pooled class fractions and soft keypoints in row-major order."""
    h, w = mask.shape
    l, t, r, b = box or (0, 0, w, h)
    gh, gw = grid
    if r <= l or b <= t or l < 0 or t < 0 or r > w or b > h:
        raise ValueError("Crop outside image")
    selected = mask[t:b, l:r]

    def pooled(arr):
        return cv.resize(arr.astype(np.float32), (gw, gh), interpolation=cv.INTER_AREA)

    def fraction(*labels):
        return pooled(np.isin(selected, labels))

    y, x = np.mgrid[:gh, :gw].astype("float32")
    X = (x + 0.5) * (r - l) / gw + l
    Y = (y + 0.5) * (b - t) / gh + t
    if detected is not None:
        left, top, bw, bh = detected[:4]
        cx, cy = left + bw * 0.5, top + bh * 0.5
        a, d = bw * 0.61, bh * 0.59
    elif face:
        left, top, right, bottom = face
        bw = right - left
        bh = min(bottom - top, bw * 1.5)
        cx, cy = left + bw * 0.5, top + bh * 0.5
        a, d = bw * 0.60, bh * 0.6
    else:
        raise ValueError("No trusted face")
    a = max(a, 1.0)
    d = max(d, 1.0)
    # Restrict Face_Neck to a small ellipse before pooling. This also prevents
    # a nearby second subject from contributing to facial identity.
    yy, xx = np.ogrid[t:b, l:r]
    ellipse = ((xx - cx) / a) ** 2 + ((yy - cy) / d) ** 2 <= 1
    facial = pooled(ellipse & np.isin(selected, (3, 24, 25, 26, 27, 28)))

    def heat(group):
        heat = np.zeros_like(X)
        scale = max(0.55 * max((r - l) / gw, (b - t) / gh), float(bw) * 0.085)
        if group == "torso_pose":
            scale = max(scale, min(w, h) * 0.023)
        for name in POINTS[group]:
            px, py, c = joints.get(name, (0, 0, 0))
            if c < 0.42 or px < l or px >= r or py < t or py >= b:
                continue
            heat = np.maximum(
                heat, c * np.exp(-0.5 * ((X - px) ** 2 + (Y - py) ** 2) / scale**2)
            )
        return heat

    hands = fraction(6, 15)
    person = pooled(selected != 0)
    eyes = heat("eyes") * facial
    nose = heat("nose") * facial
    mouth = np.maximum(
        heat("mouth") * facial,
        pooled(ellipse & np.isin(selected, (24, 25, 26, 27, 28))),
    )
    stack = [
        facial,
        fraction(4),
        hands,
        fraction(1, 13, 23),
        person,
        eyes,
        nose,
        mouth,
        heat("torso_pose") * person,
        heat("hand_pose") * hands,
        np.clip((X - cx) / a, -1, 1) * facial,
        np.clip((Y - cy) / d, -1, 1) * facial,
        np.full_like(X, float(box is not None)),
    ]
    result = np.stack(stack, -1).astype(np.float32)
    if not np.isfinite(result).all():
        raise ValueError("Invalid map")
    return torch.from_numpy(result)


def weights(layout):
    """Conserve average loss scale while capping the influence of tiny regions."""
    face, hair, hands, clothing, person, eyes, nose, lips, body, gesture, *_ = (
        layout.unbind(-1)
    )
    emphasis = face + 1.5 * eyes + 0.4 * nose + 0.6 * lips

    def weighted(x, strength, cap):
        return x * (strength / x.mean().clamp_min(1e-6)).clamp(max=cap)

    w = (
        torch.ones_like(person)
        + weighted(emphasis, 0.45, 24.0)
        + weighted(hands + gesture, 0.08, 5.0)
        + weighted(hair, 0.06, 2.0)
        + 0.15 * person
        + 0.2 * body
    )
    return (w / w.mean())[None, None]


class Layouts:
    def __init__(self, out=DEFAULT):
        self.out = out
        self.views = json.loads((out / "views.json").read_text())
        self.regions = json.loads((out / "regions.json").read_text())
        self.detector = Detector(with_sface=False)

    @lru_cache(maxsize=256)
    def detection(self, key):
        v = self.views[key]
        bgr = cv.imread(str(self.out / "data" / (v["pixels"] + ".png")))
        row = self.detector.detect(bgr)
        if row is None:
            return None
        face = self.regions[v["pixels"]]["face"]
        if face:
            x, y, w, h = row[:4]
            if not (
                face[0] - 0.25 * w < x + w * 0.5 < face[2] + 0.25 * w
                and face[1] - 0.25 * h < y + h * 0.5 < face[3] + 0.25 * h
            ):
                return None
        return row

    @lru_cache(maxsize=160)
    def raw(self, key):
        region = self.regions[self.views[key]["pixels"]]
        with np.load(
            sapiens_analysis.CACHE / (region["cache"] + ".npz"), allow_pickle=False
        ) as store:
            mask = cv.imdecode(store["mask"], 0)
            joints = json.loads(store["pose"].tobytes())
        return mask, joints, region["face"]

    @lru_cache(maxsize=768)
    def get(self, key, grid, box=None):
        return geometry(*self.raw(key), box, grid, self.detection(key))

    def points(self, key, width, height):
        det = self.detection(key)
        if det is None:
            return None
        return (
            det[4:14].reshape(5, 2)
            * np.array([width, height])
            / self.views[key]["size"]
        )

    def for_refs(self, spec, grids):
        data = []
        for (k, _, box), grid in zip(spec["refs"], grids, strict=True):
            if self.views[k]["side"] != "ref":
                raise ValueError("Targets cannot condition inference")
            data.append(
                self.get(k, tuple(grid), tuple(box) if box else None).flatten(0, 1)
            )
        return torch.cat(data)


if __name__ == "__main__":
    from describe import names

    layouts = Layouts()
    for k in names():
        m = layouts.get(k, (40, 32))
        print(
            k,
            "face",
            round(float(m[:, :, 0].sum()), 1),
            "wmax",
            round(float(weights(m).max()), 1),
            "aligned",
            layouts.detection(k) is not None,
        )
