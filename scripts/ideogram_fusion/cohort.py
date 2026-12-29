"""Calibrate measurements against real input differences. No embedding persistence."""

from __future__ import annotations
import json
import cv2 as cv
import torch
from face import AdaFace, Detector
from snapshot import DEFAULT
from describe import GALLERY, RESERVED


def main(out=DEFAULT):
    torch.set_num_threads(4)
    v = json.loads((out / "views.json").read_text())
    det, ada = Detector(), AdaFace()
    result = {}
    source = {
        k
        for k in v
        if k.endswith("_ref") and int(k.split("_")[1]) in RESERVED[int(k[0])]
    }
    gallery = {i: [f"{i}_{x:02}_ref" for x in GALLERY[i]] for i in GALLERY}
    features = {}
    for k in sorted(source):
        bgr = cv.imread(str(out / "data" / (v[k]["pixels"] + ".png")))
        row = det.detect(bgr)
        if row is None:
            continue
        crop, s = det.feature(bgr, row)
        a = ada.features([crop])[0]
        features[k] = (s, a)
        result[k] = {
            "area": int(row[2] * row[3]),
            "confidence": round(float(row[-1]), 3),
            "scores": {},
        }
    for k, (sf, af) in features.items():
        group = int(k[0])
        r = result[k]
        for p, (s, a) in features.items():
            if p == k:
                continue
            r["scores"][p] = [round(float(sf @ s), 4), round(float(af @ a), 4)]
        others = [ref for k, refs in gallery.items() if k != group for ref in refs]
        for name, refs in [("same", gallery[group]), ("other", others)]:
            vals = [r["scores"][p] for p in refs if p in r["scores"]]
            r[name] = [round(sum(e) / len(e), 3) for e in zip(*vals)] if vals else None
        print(
            k,
            r["area"],
            r["same"],
            r["other"],
            r["scores"].get("1_05_ref"),
        )
    (out / "cohort.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
