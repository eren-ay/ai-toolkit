"""Compare the 432-row extension with its 72-row subset at identical training budgets."""

from contextlib import nullcontext
from dataclasses import asdict
import gc
import json
import re

import torch

from engine import Engine, DEFAULT, signature
from evaluate import Eval
from guidance import GuideConfig, IdentityGuide
from layout import Layouts
from monitor import register
from pair_dataset import dataset
from objectives import FaceEvidence
from refine_pilot import cases
from train import RECIPES, Trial, make_plan, validate
import muse

STEPS = 432
CFG = RECIPES["uniform"]


def read(p):
    return json.loads(p.read_text())


def plans(ev, old, new):
    for rows, count in ((old, 72), (new, 432)):
        validate(rows, ev)
        if (
            len(rows) != count
            or len(
                {
                    (ev.views[r["target"]]["pixels"], ev.views[r["ref"]]["pixels"])
                    for r in rows
                }
            )
            != count
        ):
            raise ValueError("Unexpected duplicate pairs or row count")
        for row in rows:
            for key in ["single", "two"]:
                if muse.normalize(row[key]) != row[key]:
                    raise ValueError("Invalid caption")
    if any(r not in new for r in old):
        raise ValueError("Control is not a subset")
    a, b = [make_plan(rows, ev, CFG, STEPS) for rows in (old, new)]
    if (
        signature(a[:72]) != signature(read(ev.eng.out / "models/uniform/plan.json"))
        or a[:72] != b[:72]
    ):
        raise ValueError("Archived training schedule no longer matches")
    for left, right in zip(a, b, strict=True):
        if any(
            left[k] != right[k]
            for k in ("target", "seed", "sigma", "kind", "width", "height")
        ):
            raise ValueError("Unmatched training schedule")
        if any(
            ev.views[x[0]]["name"] == ev.views[right["target"]]["name"]
            for x in right["refs"]
        ):
            raise ValueError("Target leak")
    if len({(s["target"], s["refs"][0][0]) for s in b}) != STEPS:
        raise ValueError("Not all pairs sampled")
    return a, b


def samples(ev):
    # Reuse the exact stored reference area, including the smaller first view.
    result = []
    for path, req in cases(ev.eng.out):
        settings = read(path.with_suffix(".json"))["settings"]["guide"]
        if settings != asdict(GuideConfig(strength=0.12)):
            raise ValueError("Wrong guide")
        case = ev.tasks[req["case"]]
        if [i[0] for i in req["refs"]] != [case["ref"], case["anchor"]] or req[
            "caption"
        ] != case["two"]:
            raise ValueError("Test inputs changed")
        req["method"] = "paired"
        result.append(req)
    return result


def render(ev, faces, specs, model, step=432):
    cfg = GuideConfig(strength=0.12)
    trial = (
        Trial.restore(ev, faces.layouts, faces, ev.eng.out / "models" / model, step)
        if model
        else None
    )

    def guide(s):
        return IdentityGuide(ev.eng, faces, s["refs"], cfg, repeatable=True)

    settings = dict(
        guide=asdict(cfg), repeatable=True, checkpoint=[model, step] if trial else None
    )
    with trial.context() if trial else nullcontext():
        ev.run(
            specs,
            f"{model}_{step:03d}" if model else "base",
            trial.infer if trial else None,
            guide,
            settings,
        )


def run(expanded_name, control_name, validate_only=False, control_only=False):
    root = DEFAULT
    for name in [expanded_name, control_name]:
        if (
            not re.fullmatch("[a-zA-Z0-9_-]{1,60}", name)
            or expanded_name == control_name
        ):
            raise ValueError("Supply two distinct, safe run names")
    eng = Engine(root)
    ev = Eval(eng)
    original = read(root / "train.json")
    expanded = read(root / "expand432/train.json")
    plan_old, plan_new = plans(ev, original, expanded)
    specs = samples(ev)
    if len(specs) != 9:
        raise ValueError("Expected nine test renders")
    dataset(root, expanded, plan_new)
    print(
        "Verified 432 distinct pairs, identical controlled schedule and nine held-out requests.",
        flush=True,
    )
    if validate_only:
        return
    arms = {expanded_name: expanded, control_name: original}
    if control_only:
        base = root / "models" / expanded_name
        if signature(read(base / "plan.json")) != signature(plan_new) or read(
            base / "0432.json"
        )["data_hash"] != signature(plan_new):
            raise ValueError("The completed expanded trial differs from this plan")
        for label in ("base", "uniform_072", f"{expanded_name}_432"):
            for req in specs:
                img = root / "eval" / label / f"{req['case']}-paired-{req['seed']}.png"
                if (
                    not img.is_file()
                    or read(img.with_suffix(".json"))["request"] != req
                ):
                    raise ValueError("Missing or mismatched previous sample")
        del arms[expanded_name]
    for name in arms:
        if (root / "models" / name).exists():
            raise FileExistsError(name)
    register(root, {k: CFG for k in arms}, [STEPS], len(specs))
    eng.prepare_text(
        [s["caption"] for group in [plan_old, plan_new, specs] for s in group]
    )
    eng.load()
    layouts = Layouts(root)
    faces = FaceEvidence(eng, layouts)
    for name, rows in arms.items():
        trial = Trial(ev, layouts, None, CFG)
        trial.train(rows, name, [72, 216, STEPS], [])
        del trial
        gc.collect()
        torch.cuda.empty_cache()
        if name == expanded_name:
            render(ev, faces, specs, None)
            render(ev, faces, specs, "uniform", 72)
        render(ev, faces, specs, name)
    print("Paired experiment complete", flush=True)
