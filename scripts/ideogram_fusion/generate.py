"""Render new edits with reference-only guidance using the local AI Toolkit NF4 model.

This entry point receives no example target. It accepts a full character
reference and optionally one portrait. Weights stay local. Input image
copies and intermediate features live in an isolated temporary directory.
"""

from __future__ import annotations
from contextlib import nullcontext
from dataclasses import asdict
import argparse
import hashlib
import json
import os
from pathlib import Path
import tempfile

from PIL import Image, ImageOps
from snapshot import sa, vc

PRESETS = {
    "off": {"strength": 0.0},
    "light": {"strength": 0.08},
    "balanced": {"strength": 0.12},
    "strong": {"strength": 0.18},
    "soft": {"strength": 0.14, "smoothing": 0.93, "first": 4, "last": 9},
    "early": {"strength": 0.22, "first": 4, "last": 8},
}


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--reference",
        type=Path,
        required=True,
        help="First image, showing the character",
    )
    p.add_argument(
        "--portrait",
        type=Path,
        help="Optional second photo showing the same face clearly",
    )
    prompt = p.add_mutually_exclusive_group(required=True)
    prompt.add_argument("--prompt", help="Text edit instruction")
    prompt.add_argument(
        "--json", type=Path, help="Native instruction caption or pilot render manifest"
    )
    p.add_argument(
        "--repeatable",
        action="store_true",
        help="Use deterministic face gradients and CPU crop alignment on this machine",
    )
    p.add_argument(
        "--refine-face",
        choices=("gentle", "detail", "portrait"),
        help="Refine one face with Sapiens2 and retain the first render separately",
    )
    p.add_argument("--preset", choices=list(PRESETS), default="balanced")
    p.add_argument(
        "--checkpoint",
        type=Path,
        help="Optional pilot checkpoint manifest such as models/uniform/0072.json",
    )
    p.add_argument("--width", type=int, default=640)
    p.add_argument("--height", type=int, default=832)
    p.add_argument("--seed", type=int, default=2705)
    p.add_argument("--output", type=Path, required=True, help="New PNG file")
    p.add_argument(
        "--compare",
        action="store_true",
        help="Also render a matching base control with no adapters or face guidance",
    )
    args = p.parse_args(argv)
    if args.seed < 0 or args.seed > 4294967295:
        p.error("Use an unsigned 32-bit seed")
    if any(n % 16 or n < 256 or n > 4096 for n in (args.width, args.height)):
        p.error("Use multiples of 16 between 256 and 4096")
    if args.output.suffix.lower() != ".png":
        p.error("Choose a .png output path")
    if args.checkpoint:
        if (
            args.checkpoint.suffix != ".json"
            or not args.checkpoint.stem.isdigit()
            or not args.checkpoint.is_file()
        ):
            p.error("Use a numbered checkpoint JSON file")
    return args


def instruction(args):
    if args.json:
        import muse

        doc = json.loads(args.json.read_text())
        if "request" in doc:
            doc = doc["request"]["caption"]
        if not isinstance(doc, dict) or "instruction_caption" not in doc:
            raise ValueError("Expected an Ideogram edit caption")
        # Do not take reference paths, generation settings or target data from a manifest.
        return muse.normalize(doc)
    if not args.prompt.strip():
        raise ValueError("Empty instruction")
    text = args.prompt.strip() + " Keep the identity of the person in image 1."
    if args.portrait:
        text += " Image 2 shows the same person. Use it only for facial details."
    return text


def inputs(tmp, paths, need_sapiens=True):
    imgs = []
    views = {}
    regions = {}
    (tmp / "data").mkdir()
    for i, path in enumerate(paths):
        with Image.open(path) as raw:
            image = ImageOps.exif_transpose(raw).convert("RGB")
        ident = hashlib.sha256(f"{image.size}".encode() + image.tobytes()).hexdigest()
        image.save(tmp / "data" / (ident + ".png"), compress_level=1)
        views[str(i)] = dict(
            name=path.name, side="ref", size=list(image.size), pixels=ident
        )
        imgs.append(image)
        regions[ident] = dict(face=None)
    if need_sapiens:
        # Respect the existing role/version selections when passed their exact
        # pixels. Reuse cached analysis if available, without saving new user
        # photos or derived data to the regular dataset.
        old_cache = sa.CACHE
        try:
            dest = tmp / "sapiens2"
            dest.mkdir()
            for image in imgs:
                key = sa.key(image) + ".npz"
                if (old_cache / key).is_file():
                    (dest / key).write_bytes((old_cache / key).read_bytes())
            sa.CACHE = dest
            analyses = sa.analyze(imgs)
            for v, img, (mask, joints) in zip(
                views.values(), imgs, analyses, strict=True
            ):
                p = vc.person(img, mask, joints)
                face = p.regions["face"][0] if p else None
                v_key = v["pixels"]
                regions[v_key] = dict(face=face, cache=sa.key(img))
        except Exception:
            sa.CACHE = old_cache
            raise
    for name, value in [("views", views), ("regions", regions), ("cases", {})]:
        (tmp / (name + ".json")).write_text(json.dumps(value))
    return views


def export_png(image, dest):
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open("xb") as fh:
        image.save(fh, format="PNG")


def generate(args):
    if args.repeatable:
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("The local NF4 sampler requires a CUDA GPU")
    from engine import Engine
    from evaluate import Eval
    from guidance import GuideConfig, IdentityGuide
    from layout import Layouts
    from objectives import FaceEvidence
    from train import Trial

    caption = instruction(args)
    output = args.output
    control = output.with_name(output.stem + ".base.png")
    sidecar = output.with_suffix(".json")
    first = output.with_name(output.stem + ".stage1.png")
    destinations = [output, sidecar]
    if args.compare:
        destinations.append(control)
    if args.refine_face:
        destinations.append(first)
    for p in destinations:
        if p.exists():
            raise FileExistsError(f"{p} already exists. Use a new output name.")
    weights = (
        None if args.checkpoint is None else json.loads(args.checkpoint.read_text())
    )
    fusion = bool(weights and weights["cfg"]["fusion"])
    cfg = GuideConfig(**PRESETS[args.preset])
    paths = [args.reference] + ([args.portrait] if args.portrait else [])
    old_cache = sa.CACHE
    try:
        with tempfile.TemporaryDirectory(prefix="ideogram-edit-") as root:
            tmp = Path(root)
            views = inputs(
                tmp,
                paths,
                need_sapiens=bool(args.portrait or fusion or args.refine_face),
            )
            eng = Engine(tmp)
            ev = Eval(eng)
            layouts = Layouts(tmp)
            refs = [("0", args.width * args.height, None)]
            if args.portrait:
                if not ev.regions[views["1"]["pixels"]]["face"]:
                    raise ValueError(
                        "Could not locate one clear face in the portrait. Try a different portrait."
                    )
                refs.append(("1", 384**2, ev.box("1")))
            if cfg.strength and all(layouts.detection(k) is None for k in views):
                raise ValueError(
                    "No reliable reference face found. Try a clearer portrait or use --preset off."
                )
            captions = [caption]
            if args.refine_face:
                from face_refine import DETAIL_PROMPT, refine

                captions.append(DETAIL_PROMPT)
            eng.prepare_text(captions)
            eng.load()
            s = dict(
                refs=refs,
                width=args.width,
                height=args.height,
                seed=args.seed,
                caption=caption,
            )
            faces = (
                FaceEvidence(eng, layouts)
                if fusion or cfg.strength or args.refine_face
                else None
            )
            tokens, grids = ev.inputs(s)
            text = eng.text(caption)

            def render(ref, guide):
                z = eng.render(
                    args.width, args.height, args.seed, text, ref, grids, callback=guide
                )
                return eng.image_out(z)

            if args.compare:
                export_png(render(tokens, None), control)
            trial = (
                Trial.restore(
                    ev,
                    layouts,
                    faces,
                    args.checkpoint.parent,
                    int(args.checkpoint.stem),
                )
                if weights
                else None
            )
            guide = (
                IdentityGuide(eng, faces, refs, cfg, repeatable=args.repeatable)
                if cfg.strength
                else None
            )
            with trial.context() if trial else nullcontext():
                if trial:
                    tokens = trial.infer(s, tokens, grids)
                result = render(tokens, guide)
            refinement = None
            if args.refine_face:
                export_png(result, first)
                result, refinement = refine(
                    eng,
                    faces,
                    result,
                    refs,
                    args.seed,
                    mode=args.refine_face,
                    repeatable=args.repeatable,
                )
                if not refinement["applied"]:
                    print("Face refinement skipped.", refinement["reason"])
            export_png(result, output)
            steps = (
                [row["i"] for row in guide.trace if not row.get("skip")]
                if guide
                else []
            )
            if guide and not steps:
                print("No reliable face found during rendering. Guidance was skipped.")
            with sidecar.open("x") as fh:
                json.dump(
                    dict(
                        request=s,
                        inputs=[v["name"] for v in views.values()],
                        guidance=asdict(cfg),
                        applied_steps=steps,
                        refinement=refinement,
                        repeatable=args.repeatable,
                        checkpoint=str(args.checkpoint) if weights else None,
                    ),
                    fh,
                    indent=2,
                )
            print("Saved", output, "guided steps", steps)
    finally:
        sa.CACHE = old_cache


if __name__ == "__main__":
    os.umask(0o077)
    generate(parse_args())
