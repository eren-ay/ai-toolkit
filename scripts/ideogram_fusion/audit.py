"""Read-only cross-check of marked inputs, training plans, gradients and checkpoints."""

from __future__ import annotations
import argparse
import hashlib
import json
import math
from pathlib import Path
from PIL import Image
from safetensors.torch import load_file
import torch

from snapshot import C, DEFAULT, read_choices
from pairs import check_view
from describe import GALLERY


def read(p):
    return json.loads(p.read_text())


def signature(rows):
    raw = json.dumps(rows, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(raw.encode()).hexdigest()


def audit(out):
    torch.set_num_threads(3)
    views = read(out / "views.json")
    cases = read(out / "cases.json")
    choices, _ = read_choices(C)
    protected = {
        task[k] for task in cases.values() for k in ("target", "ref", "anchor")
    }
    protected.update(
        f"{c}_{i:02}_ref" for c, indices in GALLERY.items() for i in indices
    )
    excluded = {views[k]["pixels"] for k in protected}
    excluded_names = {views[k]["name"] for k in protected}
    for k in protected:
        v = views[k]
        now = choices[v["name"]]
        if now["updated"] != v["updated"] or now["role"] not in (v["side"], "both"):
            raise ValueError(f"Test or gallery selection changed for {k}")
    all_used = set(protected)
    jobs = {}
    for root in sorted((out / "models").iterdir()):
        if not root.is_dir() or not (root / "recipe.json").exists():
            continue
        cfg = read(root / "recipe.json")
        plan = read(root / "plan.json")
        log = [
            json.loads(row)
            for row in (root / "loss.jsonl").read_text().splitlines()
            if row.strip()
        ]
        if len(log) != len(plan):
            raise ValueError(f"Incomplete trial {root.name}")
        files = []
        used = set()
        for i, (s, l) in enumerate(zip(plan, log, strict=True), 1):
            ident = int(s["target"][0])
            if ident not in cfg["chars"]:
                raise ValueError("Wrong character")
            if (
                l["step"] != i
                or l["target"] != s["target"]
                or not math.isfinite(l["loss"])
                or not l["grad"]
                or not all(g > 0 and math.isfinite(g) for g in l["grad"])
            ):
                raise ValueError(f"Failed training check {root.name} {i}")
            keys = [s["target"]] + [r[0] for r in s["refs"]]
            for ix, key in enumerate(keys):
                check_view(
                    key, "target" if ix == 0 else "ref", ident, views, choices, excluded
                )
                if views[key]["name"] in excluded_names:
                    raise ValueError(f"Reserved view {key}")
                if ix and views[key]["name"] == views[keys[0]]["name"]:
                    raise ValueError("Self-conditioning")
                used.add(key)
            if any(views[k]["pixels"] == views[keys[0]]["pixels"] for k in keys[1:]):
                raise ValueError("Exact duplicate condition")
        all_used.update(used)
        for doc in sorted(root.glob("[0-9]*.json")):
            saved = read(doc)
            if saved["cfg"] != cfg or saved["data_hash"] != signature(
                plan[: saved["step"]]
            ):
                raise ValueError("Checkpoint plan mismatch")
            if set(saved["files"]) != {key for key in ("lora", "fusion") if cfg[key]}:
                raise ValueError("Missing adapter")
            for kind, filename in saved["files"].items():
                path = root / filename
                tensors = load_file(path, device="cpu")
                if not tensors or not all(
                    torch.isfinite(t).all() for t in tensors.values()
                ):
                    raise ValueError("Invalid weights")
                files.append(
                    dict(
                        kind=kind,
                        step=saved["step"],
                        name=filename,
                        parameters=sum(t.numel() for t in tensors.values()),
                        sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                    )
                )
        jobs[root.name] = dict(
            chars=cfg["chars"],
            steps=len(log),
            targets=len({s["target"] for s in plan}),
            sources=len({views[k]["name"] for k in used}),
            identity_loss_steps=sum("identity" in l for l in log),
            peak_gib=max(l["gib"] for l in log),
            weights=files,
        )
    checked = set()
    for k in sorted(all_used):
        v = views[k]
        if v["pixels"] in checked:
            continue
        with Image.open(out / "data" / (v["pixels"] + ".png")) as f:
            img = f.convert("RGB")
            if (
                hashlib.sha256(f"{img.size}".encode() + img.tobytes()).hexdigest()
                != v["pixels"]
            ):
                raise ValueError(f"Source pixel mismatch {k}")
        checked.add(v["pixels"])
    return dict(
        steps=sum(r["steps"] for r in jobs.values()),
        runs=jobs,
        weight_files=sum(len(r["weights"]) for r in jobs.values()),
        verified_pixels=len(checked),
        test_and_gallery_sources=len(excluded_names),
        marked_training_sources=len({views[k]["name"] for k in all_used - protected}),
        input_overlap=0,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=DEFAULT)
    args = parser.parse_args()
    print(json.dumps(audit(args.out), indent=2))
