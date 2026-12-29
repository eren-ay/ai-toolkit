"""Reprocess frozen one-megapixel controls. Never condition on evaluation photos."""

import argparse
import hashlib
import json
import time
from pathlib import Path

from PIL import Image

from engine import DEFAULT, Engine, save_png
from face_refine import DETAIL_PROMPT, refine, sa
from layout import Layouts
from objectives import FaceEvidence


def cases(root):
    for scene, base in [("balcony", 2701), ("fire", 2705), ("tree", 2707)]:
        for offset in [0, 104, 809]:
            seed = base + offset
            p = (
                root
                / "diagnostics"
                / "resolution"
                / "large12"
                / f"{scene}-compact-{seed}.png"
            )
            doc = json.loads(p.with_suffix(".json").read_text())
            req = doc["request"]
            if (req["case"], req["seed"], doc["settings"]["guide"]["strength"]) != (
                scene,
                seed,
                0.12,
            ):
                raise ValueError(p)
            yield p, req


def run(root, modes):
    eng = Engine(root)
    originals = list(cases(root))
    images = [Image.open(p).convert("RGB") for p, _ in originals]
    analyses = sa.analyze(images)
    eng.prepare_text([DETAIL_PROMPT])
    eng.load()
    faces = FaceEvidence(eng, Layouts(root))
    for mode in modes:
        for (src, s), image, analysis in zip(originals, images, analyses, strict=True):
            dest = root / "diagnostics/refine" / mode / src.name
            if dest.exists() or dest.with_suffix(".json").exists():
                raise FileExistsError(dest)
            start = time.monotonic()
            result, meta = refine(
                eng,
                faces,
                image,
                s["refs"],
                s["seed"],
                analysis=analysis,
                mode=mode,
                repeatable=True,
            )
            meta.update(
                source_sha256=hashlib.sha256(src.read_bytes()).hexdigest(),
                seconds=round(time.monotonic() - start, 3),
            )
            save_png(result, dest)
            dest.with_suffix(".json").write_text(json.dumps(meta, indent=2))
            print(
                mode,
                src.name,
                meta["applied"],
                meta.get("reason"),
                meta.get("eye_shift"),
                meta["seconds"],
                flush=True,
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
    run(args.root, args.modes)
