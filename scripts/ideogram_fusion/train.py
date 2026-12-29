"""Paired pilots on a frozen AI Toolkit Ideogram 4.6 NF4 base. Local/offline."""

from __future__ import annotations
from contextlib import nullcontext
from dataclasses import asdict, dataclass
import argparse
import gc
import json
from pathlib import Path
import random
import time
import torch
from safetensors.torch import load_file, save_file
from engine import Engine, DEFAULT, signature, mem
from evaluate import Eval
from adapters import AttentionLoRA, Fusion
from objectives import FaceEvidence
from layout import Layouts, weights
from pairs import check_view
from snapshot import read_choices, C

AREA = 512 * 576


@dataclass
class Recipe:
    chars: tuple = (1,)
    lora: bool = True
    spatial: bool = True
    fusion: bool = False
    extra: bool = False
    lr: float = 4.0e-5
    lr_ref: float = 0.0015
    id_strength: float = 0.05
    shape_strength: float = 0.15
    rank: int = 8
    first: int = 8
    end: int = 32
    seed: int = 1623
    area: int = AREA
    reference: str = "mixed"


RECIPES = {
    "one": Recipe(),
    "two": Recipe(chars=(1, 5)),
    "uniform": Recipe(chars=(1, 5), spatial=False),
    "reference": Recipe(chars=(1, 5), fusion=True, lora=False),
    "joint": Recipe(chars=(1, 5), fusion=True),
    "identity": Recipe(chars=(1, 5), fusion=True, extra=True),
    "transfer": Recipe(fusion=True, extra=True),
    "loraid": Recipe(chars=(1, 5), extra=True),
}


def resolution(size, area):
    w, h = size
    scale = (area / (w * h)) ** 0.5
    return max(32, round(w * scale / 32) * 32), max(32, round(h * scale / 32) * 32)


def make_plan(rows, ev, cfg, steps):
    # Sample one instance per distinct target in each epoch. Rotate between
    # a similar reference and another outfit instead of oversampling cutouts.
    rng = random.Random(cfg.seed)
    lookup = {}
    for s in rows:
        if s["char"] in cfg.chars:
            bucket = lookup.setdefault(s["target"], {})
            if s["rotation"] in bucket:
                raise ValueError("Duplicate target rotation")
            bucket[s["rotation"]] = s
    if not lookup or any(
        set(bucket) != set(range(len(bucket))) for bucket in lookup.values()
    ):
        raise ValueError("Expected consecutive rotations per target starting at zero")
    # Keep the RNG and first two passes identical to the original pilot.
    # Swap adjacent pairs of rotations, then cycle over the whole set.
    initial = {k: rng.randrange(2) for k in sorted(lookup)}
    plan = []
    epoch = 0
    while len(plan) < steps:
        names = sorted(lookup)
        rng.shuffle(names)
        for key in names:
            bucket = lookup[key]
            slot = epoch % len(bucket)
            if len(bucket) % 2 == 0:
                slot ^= initial[key]
            s = bucket[slot]
            w, h = resolution(ev.views[key]["size"], cfg.area)
            refs = [(s["ref"], cfg.area, None)]
            kind = (
                rng.choice(["single", "single", "zoom", "compact"])
                if cfg.reference == "mixed"
                else cfg.reference
            )
            if kind != "single":
                anchor = s["anchor"] if kind == "compact" else s["ref"]
                refs.append((anchor, 384**2, ev.box(anchor)))
            # Include low-noise and structure steps in each block of five.
            step = len(plan)
            sigma = 0.10 + 0.17 * ((step * 3) % 5) + rng.random() * 0.16
            plan.append(
                dict(
                    target=key,
                    refs=refs,
                    kind=kind,
                    width=w,
                    height=h,
                    seed=7130000 + cfg.seed + step,
                    sigma=sigma,
                    caption=s["two" if len(refs) > 1 else "single"],
                )
            )
        epoch += 1
    return plan[:steps]


def validate(rows, ev):
    views = ev.views
    choices, _ = read_choices(C)
    blocked = {
        views[c[k]]["pixels"]
        for c in ev.tasks.values()
        for k in ["ref", "target", "anchor"]
    }
    for row in rows:
        for col in ("ref", "anchor", "target"):
            check_view(
                row[col],
                "target" if col == "target" else "ref",
                row["char"],
                views,
                choices,
                blocked,
            )
        if len({views[row[k]]["name"] for k in ("ref", "anchor", "target")}) != 3:
            raise ValueError("Self-conditioning")
    if not rows:
        raise ValueError("Empty dataset")


class Trial:
    def __init__(self, ev, layouts, faces, cfg):
        self.ev = ev
        self.eng = ev.eng
        self.layouts = layouts
        self.faces = faces
        self.cfg = cfg
        self.device = self.eng.device
        torch.manual_seed(cfg.seed)
        self.lora = self.fusion = None
        self.groups = []
        self.model = self.eng.sd.model
        if any(p.requires_grad for p in self.model.parameters()):
            raise RuntimeError("Expected a frozen model")
        if cfg.lora:
            self.lora = AttentionLoRA(self.model, cfg.rank, cfg.first, cfg.end).to(
                self.device
            )
            self.groups.append(dict(params=list(self.lora.parameters()), lr=cfg.lr))
        if cfg.fusion:
            self.fusion = Fusion().to(self.device)
            self.groups.append(
                dict(params=list(self.fusion.parameters()), lr=cfg.lr_ref)
            )

    def context(self):
        return self.lora.applied(self.model) if self.lora is not None else nullcontext()

    def update_refs(self, s, refs, grids, embedding=None):
        if self.fusion is None:
            return refs
        if embedding is None:
            embedding = self.faces.source(s["refs"])
        layout = self.layouts.for_refs(s, grids).to(self.device)
        return self.fusion(refs, layout, embedding)

    @torch.no_grad()
    def infer(self, s, refs, grids):
        return self.update_refs(s, refs, grids)

    def loss(self, s):
        target = s["target"]
        z = self.eng.latent(target, s["width"], s["height"]).float()
        rng = torch.Generator(device="cpu").manual_seed(s["seed"])
        noise = torch.randn(z.shape, generator=rng).to(self.device)
        t = z.new_tensor([s["sigma"]])
        xt = z * (1 - t) + noise * t
        text = self.eng.text(s["caption"])
        refs, grids = self.ev.inputs(s)
        evidence = self.cfg.fusion or self.cfg.extra
        source = self.faces.source(s["refs"]) if evidence else None
        conditioned = self.update_refs(s, refs, grids, source)
        pred = self.eng.velocity(xt, t, text, conditioned, grids)
        err = (pred - (noise - z)).square()
        m = self.layouts.get(target, tuple(z.shape[2:]))
        w = weights(m).to(self.device) if self.cfg.spatial else 1.0
        loss = (w * err).mean()
        stat = dict(
            mse=float(err.detach().mean()),
            spatial=float(loss.detach()),
            delta=float((conditioned.detach() - refs).square().mean().sqrt()),
        )
        if self.cfg.extra and s["sigma"] < 0.61:
            extra = self.faces.supervised(xt - t * pred, target, source)
            if extra is not None:
                ident, shape = extra
                loss = (
                    loss
                    + self.cfg.id_strength * ident
                    + self.cfg.shape_strength * shape
                )
                stat.update(
                    identity=float(ident.detach()), geometry=float(shape.detach())
                )
        return loss, stat

    def save(self, base, step, plan):
        base.mkdir(exist_ok=True, parents=True)
        files = {}
        metadata = {
            "cfg": json.dumps(asdict(self.cfg)),
            "step": str(step),
            "data_hash": signature(plan[:step]),
            "base": self.eng.base.name,
        }
        if self.lora is not None:
            files["lora"] = f"lora-{step:04d}.safetensors"
            save_file(self.lora.export(), str(base / files["lora"]), metadata=metadata)
        if self.fusion is not None:
            files["fusion"] = f"fusion-{step:04d}.safetensors"
            save_file(
                self.fusion.state_dict(), str(base / files["fusion"]), metadata=metadata
            )
        (base / f"{step:04d}.json").write_text(
            json.dumps(
                dict(
                    files=files,
                    cfg=asdict(self.cfg),
                    step=step,
                    data_hash=signature(plan[:step]),
                ),
                indent=2,
            )
        )

    @classmethod
    def restore(cls, ev, layouts, faces, base, step):
        data = json.loads((base / f"{step:04d}.json").read_text())
        trial = cls(ev, layouts, faces, Recipe(**data["cfg"]))
        if trial.lora is not None:
            trial.lora.restore(load_file(base / data["files"]["lora"]))
        if trial.fusion is not None:
            trial.fusion.load_state_dict(load_file(base / data["files"]["fusion"]))
        return trial

    def train(self, rows, name, checkpoints, specs):
        base = self.eng.out / "models" / name
        base.mkdir(parents=True, exist_ok=False)
        plan = make_plan(rows, self.ev, self.cfg, max(checkpoints))
        (base / "plan.json").write_text(json.dumps(plan, indent=2, ensure_ascii=False))
        (base / "recipe.json").write_text(json.dumps(asdict(self.cfg), indent=2))
        print(
            name,
            len(plan),
            "steps",
            len(set(r["target"] for r in plan)),
            "targets",
            sum(p.numel() for g in self.groups for p in g["params"]),
            "parameters",
            mem(),
            flush=True,
        )
        opt = torch.optim.AdamW(
            self.groups, weight_decay=0.01, betas=(0.9, 0.99), eps=1.0e-8
        )
        torch.cuda.reset_peak_memory_stats()
        with self.context(), (base / "loss.jsonl").open("x") as log:
            for step, s in enumerate(plan, 1):
                start = time.monotonic()
                opt.zero_grad(set_to_none=True)
                loss, stat = self.loss(s)
                if not torch.isfinite(loss):
                    raise ValueError("Nonfinite loss")
                loss.backward()
                norms = []
                for group in self.groups:
                    norm = torch.nn.utils.clip_grad_norm_(
                        group["params"], 1.0, error_if_nonfinite=True
                    )
                    norms.append(float(norm))
                    if norm <= 0:
                        raise ValueError("Disconnected adapter")
                opt.step()
                stat.update(
                    step=step,
                    target=s["target"],
                    sigma=s["sigma"],
                    loss=float(loss.detach()),
                    grad=norms,
                    seconds=time.monotonic() - start,
                    gib=torch.cuda.max_memory_allocated() / 2**30,
                )
                log.write(json.dumps(stat) + "\n")
                log.flush()
                if step <= 3 or step % 5 == 0 or step in checkpoints:
                    print(
                        name,
                        step,
                        *(
                            f"{k}={v:.5f}"
                            for k, v in stat.items()
                            if isinstance(v, float)
                        ),
                        "grad",
                        norms,
                        flush=True,
                    )
                del loss
                if step in checkpoints:
                    self.save(base, step, plan)
                    self.ev.run(specs, f"{name}_{step:03d}", self.infer)
        if any(p.grad is not None for p in self.model.parameters()):
            raise RuntimeError("Base gradients")
        print("Finished", name, mem(), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("recipes", nargs="+", choices=sorted(RECIPES))
    parser.add_argument("--steps", type=int, nargs="+", default=[24, 60])
    parser.add_argument("--methods", nargs="+", default=["edit", "compact"])
    parser.add_argument(
        "--cases", nargs="+", default=["fire", "add", "balcony", "tree"]
    )
    parser.add_argument("--offsets", type=int, nargs="+", default=[0])
    parser.add_argument("--out", type=Path, default=DEFAULT)
    parser.add_argument("--suffix", default="")
    args = parser.parse_args()
    eng = Engine(args.out)
    ev = Eval(eng)
    rows = json.loads((eng.out / "train.json").read_text())
    validate(rows, ev)
    specs = list(ev.specs(args.cases, args.methods, args.offsets))
    from monitor import register

    runs = {key + args.suffix: RECIPES[key] for key in args.recipes}
    if any((args.out / "models" / key).exists() for key in runs):
        raise FileExistsError("Pilot already exists. Give a unique --suffix.")
    register(args.out, runs, args.steps, len(specs))
    eng.prepare_text(
        [r[k] for r in rows for k in ("single", "two")] + [s["caption"] for s in specs]
    )
    eng.load()
    layouts = Layouts(args.out)
    evidence = (
        FaceEvidence(eng, layouts)
        if any(RECIPES[k].extra or RECIPES[k].fusion for k in args.recipes)
        else None
    )
    for key in args.recipes:
        trial = Trial(ev, layouts, evidence, RECIPES[key])
        trial.train(rows, key + args.suffix, args.steps, specs)
        del trial
        gc.collect()
        torch.cuda.empty_cache()
    print("Clean base, hooks removed")


if __name__ == "__main__":
    main()
