"""Local evaluation against the source, target and an unused same-character gallery.

Only the running CPU process sees the evaluation embeddings. On disk keep
bounding boxes, model scores and candidate pixel hashes. SFace is never trained
against. Scores do not measure edit success and are not identity decisions.
"""

from pathlib import Path
import argparse
import hashlib
import json
import numpy as np
import cv2 as cv
import torch
from face import AdaFace, Detector
from snapshot import DEFAULT
from describe import GALLERY


def mean(numbers):
    numbers = [v for v in numbers if v is not None]
    return float(np.mean(numbers)) if numbers else None


def measure(out, paths, *, full=False):
    torch.set_num_threads(4)
    views = json.loads((out / "views.json").read_text())
    tasks = json.loads((out / "cases.json").read_text())
    detector = Detector()
    af = AdaFace()

    def filename(key):
        return "data/" + views[key]["pixels"] + ".png"

    reserved = {j: [filename(f"{j}_{i:02}_ref") for i in GALLERY[j]] for j in GALLERY}
    refs = {filename(v[k]) for v in tasks.values() for k in ("ref", "target", "anchor")}
    refs.update(p for group in reserved.values() for p in group)
    log = out / "metrics.json"
    results = json.loads(log.read_text() or "{}") if log.exists() and not full else {}
    cache = {}

    def process(group):
        crops = []
        valid = []
        for f in group:
            image = cv.imread(str(out / f))
            if image is None:
                raise ValueError(f)
            row = detector.detect(image, ignore_weak_distractors=f.startswith("eval/"))
            results[f] = dict(
                width=image.shape[1],
                height=image.shape[0],
                box=None,
                sha=hashlib.sha256(image.tobytes()).hexdigest(),
            )
            if row is None:
                continue
            results[f].update(
                box=[round(float(x), 2) for x in row[:4]], confidence=float(row[-1])
            )
            face, sfeat = detector.feature(image, row)
            crops.append(face)
            valid.append((f, sfeat))
        if valid:
            for (f, sf), a in zip(valid, af.features(crops)):
                cache[f] = (sf, a)

    def scores(f, others):
        others = [p for p in others if p in cache]
        if f not in cache or not others:
            return None
        return [
            round(float(np.mean([cache[f][i] @ cache[u][i] for u in others])), 5)
            for i in [0, 1]
        ]

    def chunks(items):
        for i in range(0, len(items), 6):
            yield items[i : i + 6]

    for group in chunks(sorted(refs)):
        process(group)
    for t in tasks.values():
        assert filename(t["ref"]) in cache and filename(t["target"]) in cache
    for ident, group in reserved.items():
        if not all(p in cache for p in group):
            print("Gallery omissions", ident, [p for p in group if p not in cache])
        for p in group:
            results[p]["cohort"] = scores(p, [q for q in group if p != q])
    todo = []
    for p in paths:
        f = str(p.relative_to(out))
        if not p.with_suffix(".json").exists():
            continue
        if f in results and results[f].get("stamp") == p.stat().st_mtime_ns:
            continue
        todo.append(f)
    for group in chunks(todo):
        process(group)
        for f in group:
            spec = json.loads((out / f).with_suffix(".json").read_text())["request"]
            t = tasks[spec["case"]]
            j = int(t["ref"][0])
            results[f].update(
                ref=scores(f, [filename(t["ref"])]),
                anchor=scores(f, [filename(t["anchor"])]),
                target=scores(f, [filename(t["target"])]),
                same=scores(f, reserved[j]),
                other=scores(
                    f, [p for k, group in reserved.items() if k != j for p in group]
                ),
                stamp=(out / f).stat().st_mtime_ns,
            )
    tmp = log.with_suffix(".tmp")
    tmp.write_text(json.dumps(results, indent=2))
    tmp.replace(log)
    return results


def summary(out, paths, results):
    rows = {}
    for p in paths:
        k = str(p.relative_to(out))
        if k not in results:
            continue
        spec = json.loads(p.with_suffix(".json").read_text())["request"]
        group = f"Char {spec['refs'][0][0].split('_')[0]}"
        rows.setdefault((p.parent.name, spec["method"], group), []).append(results[k])
    print(
        "group | usable/total | SFace and AdaFace, respectively, for gallery, other character, reference and target"
    )

    def mean_score(records, key):
        available = [r[key] for r in records if r[key] is not None]
        if not available:
            return "n/a"
        return "/".join(f"{value:.3f}" for value in np.mean(available, axis=0))

    for name, records in sorted(rows.items()):
        valid = [r for r in records if r["same"]]
        print(
            "/".join(name),
            f"{len(valid)}/{len(records)}",
            " ".join(
                mean_score(valid, key) for key in ["same", "other", "ref", "target"]
            )
            if valid
            else "No faces",
        )


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--out", type=Path, default=DEFAULT)
    a.add_argument("--models", nargs="+", default=["*"])
    a.add_argument("--full", action="store_true")
    args = a.parse_args()
    paths = sorted(
        {p for m in args.models for p in (args.out / "eval").glob(m + "/*.png")}
    )
    results = measure(args.out, paths, full=args.full)
    summary(args.out, paths, results)
