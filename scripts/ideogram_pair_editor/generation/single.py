"""Refine one model's scene renders in a fresh process using the matched Char 5 recipe.

Use the same mask, crop, reference order, guidance and blend for every model.
Base never creates an adapter network. Jobs never swap models in the same process.
"""

import itertools
import json
import sys
import time
from pathlib import Path

import numpy as np
import render
import scene
from job_progress import report
from model_choice import configure_adapter
from PIL import Image
from reference_store import identity_refs

sys.path.insert(0, str(render.ROOT / "scripts/ideogram_fusion"))
from face import Detector, cv, torch
from face_refine import DETAIL_PROMPT, blend, check_motion, locate, sa


def prompt(n):
    numbers = [str(i) for i in range(2, n + 2)]
    label = (
        "image 2"
        if n == 1
        else "images " + ", ".join(numbers[:-1]) + " and " + numbers[-1]
    )
    return DETAIL_PROMPT.replace("image 2", label)


def save(p, data):
    p.write_text(json.dumps(data, indent=2))


class References:
    def __init__(self, job, cases):
        self.detector = Detector(with_sface=False)
        self.rows = {}
        self.boxes = {}
        views = {}
        (job / "data").mkdir(exist_ok=True)
        for f in sorted({f for c in cases for f in c["refs"]}):
            key = Path(f).stem
            img = Image.open(f).convert("RGB")
            w, h = img.size
            factor = min(1, 1600 / max(w, h))
            arr = cv.imread(f)
            arr = (
                cv.resize(arr, None, fx=factor, fy=factor, interpolation=cv.INTER_AREA)
                if factor < 1
                else arr
            )
            row = self.detector.detect(arr, ignore_weak_distractors=True)
            if row is None:
                raise ValueError(f"No single reference face in {key}")
            row[:14] /= factor
            self.rows[key] = row
            x, y, bw, bh = row[:4]
            span = min(round(1.52 * max(bw, bh)), w, h)
            x0, y0 = np.clip(
                np.rint([x + (bw - span) / 2, y + (bh - span) / 2]).astype(int),
                0,
                [w - span, h - span],
            ).tolist()
            self.boxes[key] = (x0, y0, x0 + span, y0 + span)
            digest = render.checksum(f)
            dest = job / "data" / (digest + ".png")
            if not dest.exists():
                img.save(dest)
            assert Image.open(dest).tobytes() == img.tobytes()
            views[key] = {"size": img.size, "pixels": digest, "side": "ref"}
            print("reference", key, img.size, self.boxes[key])
        save(job / "views.json", views)

    def points(self, key, w, h):
        return self.rows[key][4:14].reshape(5, 2)

    def inputs(self, c):
        return [(k, 384**2, self.boxes[k]) for k in (Path(f).stem for f in c["refs"])]


@torch.no_grad()
def main(job):
    from engine import (
        Engine,
        get_ideogram4_sigmas,
        patchify_reference_latents,
        save_png,
        tensor_rgb,
    )
    from guidance import GuideConfig, IdentityGuide
    from objectives import FaceEvidence

    cases = json.loads((job / "scenes.json").read_text())
    models = json.loads((job / "models.json").read_text())
    if len(models) != 1 or not cases:
        raise ValueError("Expected one model and at least one scene")
    label, checkpoint = next(iter(models.items()))
    scene.verify(job, label, checkpoint, cases)
    # Verify against all scene inputs first, then renumber only the portraits
    # for the separate face-pass prompt, crops and identity guidance.
    cases = [dict(c, refs=identity_refs(c)) for c in cases]
    report(job, "Locating faces in the reference photos…")
    layouts = References(job, cases)
    eng = Engine(job)
    report(job, "Encoding the face instructions…")
    eng.prepare_text([prompt(n) for n in sorted({len(c["refs"]) for c in cases})])
    report(job, "Loading Ideogram for face refinement…")
    eng.load()
    eng.sd.model.disable_gradient_checkpointing()
    adapter_hash = configure_adapter(render, eng.sd, label, checkpoint)
    print("Refining", label, "adapter SHA", adapter_hash, flush=True)
    faces = FaceEvidence(eng, layouts)
    for c in cases:
        src = job / "hi" / label / (c["id"] + ".png")
        dst = job / "hi_detail" / label / src.name
        ident = c["id"]
        start = time.monotonic()
        outfile = dst.with_suffix(".json")
        spec = {
            "case": ident,
            "label": label,
            "source": render.checksum(src),
            "model": adapter_hash,
            "refs": [render.checksum(f) for f in c["refs"]],
            "seed": c["seed"],
            "prompt": prompt(len(c["refs"])),
            "version": 1,
        }
        if outfile.exists():
            prev = json.loads(outfile.read_text())
            if spec != prev["spec"] or render.checksum(dst) != prev["out"]:
                raise ValueError("Incompatible prior output")
            continue
        img = Image.open(src).convert("RGB")
        report(job, "Detecting the face and building the mask…")
        reg = locate(img, sa.analyze([img])[0])
        meta = {"spec": spec, "applied": False}
        out = img
        mask = Image.new("L", img.size, 0)
        if reg is None:
            meta.update(reason="No reliable face mask")
        else:
            refs = layouts.inputs(c)
            assert all(faces.embedding(k) is not None for k, _, _ in refs)
            size = 640
            crop = img.crop(reg.box).resize((size, size), Image.Resampling.LANCZOS)
            z = eng.sd.encode_images(
                (tensor_rgb(crop)[None] * 2 - 1).to(eng.device)
            ).float()
            packs = [patchify_reference_latents(z)] + [eng.ref(*r) for r in refs]
            tokens = torch.cat([p[0] for p in packs])
            grids = [p[1] for p in packs]
            text = eng.text(spec["prompt"])
            sigmas = get_ideogram4_sigmas(
                24, size, size, mu=1.25, std=2.25, alpha=0.25, device=eng.device
            )[-13:]
            noise = torch.randn(
                z.shape,
                device="cpu",
                generator=torch.Generator(device="cpu").manual_seed(c["seed"]),
            ).to(eng.device)
            x = torch.lerp(z, noise, sigmas[0])
            guide = IdentityGuide(
                eng,
                faces,
                refs,
                GuideConfig(strength=0.08, first=6, last=10),
                repeatable=True,
            )
            for i, (t, u) in enumerate(itertools.pairwise(sigmas)):
                report(job, "Refining the face", i + 1, len(sigmas) - 1)
                v = eng.velocity(x, t.view(1), text, tokens, grids)
                v = guide(i, x, t, u, v, text, tokens, grids)
                x = x + v.float() * (u - t)
            detail = eng.image_out(x)
            report(job, "Checking facial alignment…")
            reason, motion = check_motion(
                layouts.detector,
                crop,
                detail,
                reg.gap * size / (reg.box[2] - reg.box[0]),
            )
            meta.update(
                motion,
                box=reg.box,
                gap=reg.gap,
                refs=refs,
                guide_steps=sum("box" in q for q in guide.trace),
            )
            if reason:
                meta.update(reason=reason)
            else:
                report(job, "Blending the refined face…")
                out = blend(img, reg, detail, 0.85)
                mask.paste(
                    Image.fromarray((reg.alpha > 0).astype("uint8") * 255), reg.box
                )
                meta.update(applied=True)
        delta = np.any(np.asarray(out) != np.asarray(img), axis=-1)
        assert (
            not delta[np.array(mask) == 0].any()
            and bool(delta.any()) == meta["applied"]
        )
        report(job, "Saving the final image…")
        save_png(mask, dst.with_suffix(".mask.png"))
        save_png(out, dst)
        meta.update(
            out=render.checksum(dst),
            pixels=int(delta.sum()),
            seconds=round(time.monotonic() - start, 2),
        )
        save(outfile, meta)
        print(
            "result",
            label,
            ident,
            img.size,
            meta["pixels"],
            meta.get("reason", "accepted"),
            meta.get("guide_steps"),
            meta["seconds"],
            flush=True,
        )
    report(job, "Releasing the face model…")


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())
