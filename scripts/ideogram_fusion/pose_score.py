"""Offline target comparisons. No output of this module reaches sampling."""

from __future__ import annotations
from pathlib import Path
import json
import argparse
import cv2 as cv
import numpy as np
from PIL import Image
from snapshot import DEFAULT
import sapiens_analysis as sa

BODY = ["nose"] + [
    s + "_" + k
    for s in ["left", "right"]
    for k in ["shoulder", "elbow", "wrist", "hip", "knee", "ankle"]
]
FACE = [
    "l_center_of_iris",
    "r_center_of_iris",
    "nose",
    "r_outer_corner_of_mouth",
    "l_outer_corner_of_mouth",
    "center_of_lower_outer_lip",
    "center_of_cupid_bow",
]


def normed(joints, size, names):
    points = {}
    for name in names:
        x, y, c = joints.get(name, (0, 0, 0))
        if c > 0.5 and 0 <= x < size[0] and 0 <= y < size[1]:
            points[name] = np.array([x / size[0], y / size[1]])
    return points


def errors(a, b):
    # Mean frame-relative distance to a visible target landmark, capped at a
    # quarter of the frame. Missing predictions are charged the cap.
    if not b:
        return None
    dist = [
        min(0.25, float(np.linalg.norm(p - a[k]))) if k in a else 0.25
        for k, p in b.items()
    ]
    return round(float(np.mean(dist)), 5)


def features(image, res):
    mask, joints = res
    body = normed(joints, image.size, BODY)
    face = normed(joints, image.size, FACE)
    # Use the largest subject. Do not reward matching the amount of background.
    count, labs, stats, _ = cv.connectedComponentsWithStats(
        (mask != 0).astype(np.uint8)
    )
    primary = (
        labs == 1 + np.argmax(stats[1:, 4])
        if count > 1
        else np.zeros_like(mask, dtype=bool)
    )
    primary = (
        cv.resize(primary.astype(np.float32), (128, 128), interpolation=cv.INTER_AREA)
        > 0.5
    )
    eyes = {s: face.get(s + "_center_of_iris") for s in ("l", "r")}
    eye_angle = None
    if all(p is not None for p in eyes.values()):
        dx, dy = (eyes["l"] - eyes["r"]) * image.size
        if dx > 4:
            eye_angle = float(np.arctan2(dy, dx) * 180 / np.pi)
    return body, face, primary, eye_angle


def compare(left, right):
    body, face, primary, angle = left
    gt, gtf, other, gtangle = right
    return dict(
        pose=errors(body, gt),
        landmarks=errors(face, gtf),
        keypoints=len(body),
        visible=len(gt),
        matched=len(body.keys() & gt.keys()),
        silhouette=round(
            float(
                np.count_nonzero(primary & other)
                / max(np.count_nonzero(primary | other), 1)
            ),
            5,
        ),
        tilt_delta=round(abs(angle - gtangle), 2)
        if angle is not None and gtangle is not None
        else None,
    )


def run(out, paths):
    results = out / "pose-scores.json"
    prior = json.loads(results.read_text()) if results.exists() else {}
    v = json.loads((out / "views.json").read_text())
    cases = json.loads((out / "cases.json").read_text())
    targets = {}
    for name, s in cases.items():
        gt = Image.open(out / "data" / (v[s["target"]]["pixels"] + ".png")).convert(
            "RGB"
        )
        targets[name] = features(gt, sa.analyze([gt])[0])
    todo = []
    for p in paths:
        key = str(p.relative_to(out))
        if (
            not p.with_suffix(".json").is_file()
            or prior.get(key, {}).get("stamp") == p.stat().st_mtime_ns
        ):
            continue
        todo.append(p)
    print("Pose and segmentation", len(todo), "new renders")
    for k in range(0, len(todo), 220):
        batch = todo[k : k + 220]
        images = [Image.open(p).convert("RGB") for p in batch]
        outputs = sa.analyze(images)
        for p, im, res in zip(batch, images, outputs, strict=True):
            name = str(p.relative_to(out))
            case = json.loads(p.with_suffix(".json").read_text())["request"]["case"]
            prior[name] = dict(
                compare(features(im, res), targets[case]), stamp=p.stat().st_mtime_ns
            )
        tmp = results.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(prior, indent=2))
        tmp.replace(results)
        print("Processed", k + len(batch), sa.counts, flush=True)
    return prior


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["*"])
    ap.add_argument("--out", type=Path, default=DEFAULT)
    args = ap.parse_args()
    imgs = sorted(
        {
            p
            for label in args.models
            for p in (args.out / "eval").glob(label + "/*.png")
            if p.parent.name != "repeat"
        }
    )
    run(args.out, imgs)
