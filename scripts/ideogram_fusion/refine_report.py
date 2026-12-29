"""Score frozen before/after renders independently of refinement. No embeddings saved."""

import argparse
import hashlib
import json
import os
from pathlib import Path

import cv2 as cv
import numpy as np
from PIL import Image

from describe import GALLERY
from face import Detector
from face_refine import locate, sa
from refine_pilot import DEFAULT, cases


def read(p):
    return json.loads(p.read_text())


def displacement(before, after):
    """Approximate iris motion and lip opening change in output pixels."""

    def point(pose, k):
        x, y, c = pose[k]
        if c < 0.5:
            raise ValueError("Uncertain facial landmarks")
        return np.array([x, y])

    def mouth(pose):
        return np.linalg.norm(
            point(pose, "center_of_upper_inner_lip")
            - point(pose, "center_of_lower_inner_lip")
        )

    try:
        eye = max(
            np.linalg.norm(point(before, k) - point(after, k))
            for k in ("l_center_of_iris", "r_center_of_iris")
        )
        return round(float(eye), 2), round(abs(float(mouth(before) - mouth(after))), 2)
    except (ValueError, KeyError):
        return None, None


def report(root, modes):
    folder = root / "diagnostics/refine"
    v = read(root / "views.json")
    tasks = read(root / "cases.json")
    prior = read(root / "diagnostics/resolution/readout.json")["rows"]
    det = Detector()

    def path(k):
        return root / "data" / (v[k]["pixels"] + ".png")

    def extract(p, generated=False):
        im = cv.imread(str(p))
        row = det.detect(im, ignore_weak_distractors=generated)
        if row is None:
            raise ValueError(f"Unscorable face {p}")
        return row, det.feature(im, row)[1]

    gal = {
        k: [extract(path(f"{k}_{idx:02}_ref"))[1] for idx in indices]
        for k, indices in GALLERY.items()
    }
    rows = []
    outputs = [folder / mode / src.name for src, _ in cases(root) for mode in modes]
    poses = {
        p: pose
        for p, (_, pose) in zip(
            outputs,
            sa.analyze([Image.open(p).convert("RGB") for p in outputs]),
            strict=True,
        )
    }

    for src, s in cases(root):
        name = s["case"]
        char = int(s["refs"][0][0][0])
        anchor = path(s["refs"][1][0])
        target = path(tasks[name]["target"])

        desired_feat = extract(target)[1]
        anchor_feat = extract(anchor)[1]

        def info(p, generated, group=gal[char], goal=desired_feat, ref=anchor_feat):
            row, vec = extract(p, generated)
            return {
                "file": os.path.relpath(p, folder),
                "box": row[:4].tolist(),
                "size": list(Image.open(p).size),
                "score": round(float(np.mean([vec @ q for q in group])), 5),
                "target": round(float(goal @ vec), 5),
                "anchor": round(float(ref @ vec), 5),
            }

        image = Image.open(src).convert("RGB")
        original = np.asarray(image)
        # Reuse the exact baseline crop transform as a second check. Changes
        # in detected box alignment alone can influence a similarity score.
        fixed_row = extract(src, True)[0]

        a = sa.analyze([image])[0]
        region = locate(image, a)
        x, y, r, b = region.box
        mask = np.zeros(original.shape[:2], bool)
        mask[y:b, x:r] = region.alpha > 0
        row = {
            "scene": name,
            "seed": s["seed"],
            "size": image.size,
            "before": info(src, True),
            "source": info(anchor, False),
            "main": info(path(s["refs"][0][0]), False),
            "desired": info(target, False),
        }
        old = next(q for q in prior if q["seed"] == s["seed"])["large12"]
        assert row["before"]["score"] == old["score"]
        for k in modes:
            dest = folder / k / src.name
            meta = read(dest.with_suffix(".json"))
            assert (
                meta["source_sha256"] == hashlib.sha256(src.read_bytes()).hexdigest()
                and s["seed"] == meta["seed"]
            )
            result = np.asarray(Image.open(dest).convert("RGB"))
            diff = np.any(original != result, axis=-1)
            assert not diff[~mask].any() and not diff[np.isin(a[0], [6, 15])].any()
            assert bool(diff.any()) == meta["applied"]
            iris, lip = displacement(a[1], poses[dest])
            fixed = det.feature(
                cv.cvtColor(result, cv.COLOR_RGB2BGR), fixed_row.copy()
            )[1]
            fixed_score = round(float(np.mean([fixed @ q for q in gal[char]])), 5)
            row[k] = dict(
                fixed=fixed_score,
                iris=iris,
                lip=lip,
                **info(dest, True),
                changed=int(diff.sum()),
                time=meta["seconds"],
                applied=meta["applied"],
                reason=meta.get("reason", ""),
            )
        print(
            s["seed"],
            [(k, row[k]["score"], row[k]["target"]) for k in ["before"] + modes],
        )
        rows.append(row)
    stats = {}
    for k in ["before"] + modes:

        def mean(col, k=k):
            return round(float(np.mean([r[k][col] for r in rows])), 5)

        diffs = np.array([r[k]["score"] - r["before"]["score"] for r in rows])
        stats[k] = {
            "score": mean("score"),
            "target": mean("target"),
            "anchor": mean("anchor"),
            "won": int((diffs > 0).sum()),
            "lost": int((diffs < 0).sum()),
            "skipped": sum(not r[k].get("applied", True) for r in rows),
            "time": mean("time") if k != "before" else 0,
        }
    print(stats)
    doc = {"rows": rows, "stats": stats}
    (folder / "scores.json").write_text(json.dumps(doc, indent=2))
    template = Path(__file__).with_name("refinement.html")
    if template.exists():
        (folder / "index.html").write_text(
            template.read_text().replace("/*RESULTS*/", json.dumps(doc))
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=DEFAULT)
    p.add_argument(
        "--modes",
        nargs="+",
        choices=["gentle", "detail", "portrait"],
        default=["gentle", "detail", "portrait"],
    )
    args = p.parse_args()
    report(args.root, args.modes)
