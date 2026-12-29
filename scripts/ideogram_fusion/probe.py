"""Controlled reference, training and sampling comparisons in one GPU session."""

from __future__ import annotations
import argparse
import copy
from dataclasses import asdict
from contextlib import nullcontext
import gc
import json
import re
import torch
from pathlib import Path
from engine import Engine, DEFAULT, mem
from evaluate import Eval
from objectives import FaceEvidence
from layout import Layouts
from train import Trial, resolution
from guidance import GuideConfig, IdentityGuide
from focus import ReferenceFocus, FocusConfig


def revise(ev, s, *, other=None, area=None, crop=None, ref_area=None, doc=None):
    s = copy.deepcopy(s)
    current = s["refs"]
    if area:
        w, h = resolution((s["width"], s["height"]), area)
        s.update(width=w, height=h)
        current[0] = (current[0][0], w * h, None)
    if ref_area:
        k = current[0][0]
        if ref_area == "native":
            w, h = ev.views[k]["size"]
            ref_area = w * h
        current[0] = (k, ref_area, None)
    if other:
        key = other[current[0][0][0]]
        if (
            ev.views[key]["side"] != "ref"
            or ev.views[key]["folder"] != ev.views[current[0][0]]["folder"]
        ):
            raise ValueError("Invalid extra face")
        if ev.views[key]["name"] == ev.views[ev.tasks[s["case"]]["target"]]["name"]:
            raise ValueError("Evaluation leak")
        current[1:] = [(key, 384**2, ev.box(key))]
        s["caption"] = copy.deepcopy(ev.tasks[s["case"]]["two"])
    if crop:
        for i, (k, ar, b) in enumerate(current):
            if b is not None:
                current[i] = (k, crop, b)
    if doc:
        key = s["case"]
        s["caption"] = doc[key]["two" if len(current) > 1 else "reviewed"]
    return s


def prepare(ev, cfg):
    specs = list(ev.specs(cfg["cases"], cfg["methods"], cfg.get("offsets", [0])))
    desc = cfg.get("revisions", {}).copy()
    if "doc" in desc:
        desc["doc"] = json.loads((ev.eng.out / desc["doc"]).read_text())
    return [revise(ev, s, **desc) for s in specs]


def execute(ev, evidence, layouts, cfg, specs):
    label = cfg["name"]
    if not re.fullmatch(r"[a-zA-Z0-9_-]+", label):
        raise ValueError("Invalid trial name")
    settings = {}
    guide = trial = None
    if "guide" in cfg:
        gcfig = GuideConfig(**cfg["guide"])
        guide = lambda s: IdentityGuide(ev.eng, evidence, s["refs"], gcfig)
        settings["guide"] = asdict(gcfig)
    if "checkpoint" in cfg:
        key, step = cfg["checkpoint"]
        trial = Trial.restore(ev, layouts, evidence, ev.eng.out / "models" / key, step)
        if trial.lora is not None:
            trial.lora.strength = cfg.get("lora_strength", 1.0)
        if trial.fusion is not None:
            trial.fusion.strength = cfg.get("fusion_strength", 1.0)
        settings.update(
            checkpoint=cfg["checkpoint"],
            lora_strength=cfg.get("lora_strength", 1.0),
            fusion_strength=cfg.get("fusion_strength", 1.0),
        )
    emphasis = None
    if "focus" in cfg:
        fc = FocusConfig(**cfg["focus"])
        emphasis = ReferenceFocus(ev.eng.sd.model, layouts, fc)
        settings["focus"] = asdict(fc)

    def update(s, refs, grids):
        if trial:
            refs = trial.infer(s, refs, grids)
        if emphasis:
            refs = emphasis.prepare(s, refs, grids)
        return refs

    with (
        trial.context() if trial else nullcontext(),
        emphasis.applied() if emphasis else nullcontext(),
    ):
        ev.run(specs, label, update, guide, settings or None)
    print("Done", label, mem(), flush=True)


def main():
    a = argparse.ArgumentParser()
    a.add_argument("designs", nargs="+", type=Path)
    a.add_argument("--out", type=Path, default=DEFAULT)
    a.add_argument(
        "--interactive",
        action="store_true",
        help="Accept another design file path on stdin after finishing initial renders.",
    )
    args = a.parse_args()
    eng = Engine(args.out)
    ev = Eval(eng)
    layouts = Layouts(args.out)
    faces = None
    queue = args.designs
    while queue:
        design = queue.pop(0)
        trials = json.loads(design.read_text())
        specs = [prepare(ev, c) for c in trials]
        needed = [
            s["caption"]
            for group in specs
            for s in group
            if not eng.textfile(s["caption"]).exists()
        ]
        if needed and eng.loaded:
            # Allow encoding additional prompts without constructing the base twice.
            eng.sd.model.to("cpu")
            torch.cuda.empty_cache()
        if needed:
            eng.prepare_text(needed)
            if eng.loaded:
                eng.sd.model.to(eng.device)
        eng.load()
        if faces is None:
            faces = FaceEvidence(eng, layouts)
        for cfg, items in zip(trials, specs, strict=True):
            execute(ev, faces, layouts, cfg, items)
            gc.collect()
        if not queue and args.interactive:
            print("Design file or ENTER to release GPU", flush=True)
            try:
                path = input().strip()
            except EOFError:
                return
            if path:
                queue.append(Path(path))


if __name__ == "__main__":
    main()
