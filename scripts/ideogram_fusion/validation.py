"""Make and verify the reserved-seed protocol. Does not read any desired pixels when sampling."""

import argparse
import csv
import json
import math
import statistics
from pathlib import Path
from snapshot import DEFAULT
from generate import PRESETS

METHODS = ["compact", "edit"]
NAMES = ["fire", "add", "balcony", "cut", "street", "tree", "plain", "remove"]
OFFSETS = [104, 809]
VARIANTS = {
    "base": "Base model",
    "confirm": "Face guidance",
    "confirm_lora": "Guidance + standard LoRA",
    "confirm_fusion": "Guidance + Char 1 LoRA and fusion",
}
WEIGHTS = {"confirm_lora": ["uniform", 72], "confirm_fusion": ["transfer", 24]}


def design(preset):
    if preset == "off":
        raise ValueError("Select a guidance strength")
    return [
        dict(
            name=name,
            cases=NAMES,
            methods=METHODS,
            offsets=OFFSETS,
            guide=PRESETS[preset],
            **(dict(checkpoint=WEIGHTS[name]) if name in WEIGHTS else {}),
        )
        for name in list(VARIANTS)[1:]
    ]


def expected(tasks):
    for offset in OFFSETS:
        for method in METHODS:
            for case in NAMES:
                t = tasks[case]
                seed = t["seed"] + offset
                yield case, method, seed, f"{case}-{method}-{seed}.png"


def mean(values):
    vals = [x for x in values if x is not None]
    return round(statistics.fmean(vals), 6) if vals else None


def load_if(path):
    return json.loads(path.read_text()) if path.is_file() else {}


def split_records(out, strict):
    tasks = load_if(out / "cases.json")
    scores = load_if(out / "metrics.json")
    poses = load_if(out / "pose-scores.json")
    plans = load_if(out / "designs/confirm.json")
    if not plans:
        raise RuntimeError("Validation plan missing")
    if plans != design("balanced"):
        raise ValueError(
            "Validation design changed. This report requires the fixed 0.12 reference guidance protocol."
        )
    configs = {p["name"]: p for p in plans}
    results = []
    for case, method, seed, filename in expected(tasks):
        request = None
        for model in VARIANTS:
            key = f"eval/{model}/{filename}"
            img = out / key
            if not img.is_file() or key not in scores:
                if strict:
                    raise FileNotFoundError(key)
                continue
            s = scores[key]
            if s["stamp"] != img.stat().st_mtime_ns:
                raise ValueError("Outdated metric " + key)
            data = load_if(img.with_suffix(".json"))
            req = data["request"]
            task = tasks[case]

            def require(check, field):
                if not check:
                    raise ValueError(f"Invalid {field} for {key}")

            require(data.get("model") == model, "model label")
            require(
                req["seed"] == seed and req["method"] == method and req["case"] == case,
                "case, seed or input type",
            )
            require(
                req["width"] == task["width"] and req["height"] == task["height"],
                "evaluation resolution",
            )
            require(
                req["caption"] == task["two" if method == "compact" else "reviewed"],
                "caption",
            )
            require(
                [r[0] for r in req["refs"]]
                == [task["ref"]] + ([task["anchor"]] if method == "compact" else []),
                "reference list",
            )
            require(
                req["refs"][0][1:] == [req["width"] * req["height"], None],
                "main reference size",
            )
            if method == "compact":
                require(
                    req["refs"][1][1] == 384**2 and len(req["refs"][1][2]) == 4,
                    "portrait crop",
                )
            require(
                math.isfinite(data["seconds"]) and data["seconds"] > 0,
                "render duration",
            )
            if model == "base":
                request = req
                require(not data.get("settings"), "control settings")
            else:
                require(request == req, "paired prompt, crop, seed or dimensions")
                settings = data["settings"]
                require(settings.get("checkpoint") == WEIGHTS.get(model), "checkpoint")
                require(
                    settings.get("lora_strength", 1)
                    == settings.get("fusion_strength", 1)
                    == 1,
                    "weights",
                )
                require("focus" not in settings, "attention modifier")
                for k, v in configs[model]["guide"].items():
                    require(settings["guide"][k] == v, "guidance")
                require("trace" in data, "guidance trace")
            if strict and key not in poses:
                raise ValueError("Pose measurement missing for " + key)
            if key in poses and poses[key]["stamp"] != s["stamp"]:
                raise ValueError("Outdated pose measurement " + key)
            results.append(
                dict(
                    name=model,
                    case=case,
                    method=method,
                    char=int(task["ref"][0]),
                    seed=seed,
                    file=key,
                    sface=s["same"][0] if s["same"] else None,
                    ada=s["same"][1] if s["same"] else None,
                    source=s["ref"][0] if s["ref"] else None,
                    target=s["target"][0] if s["target"] else None,
                    other=s["other"][0] if s["other"] else None,
                    pose=poses.get(key, {}).get("pose"),
                    silhouette=poses.get(key, {}).get("silhouette"),
                    face_position=poses.get(key, {}).get("landmarks"),
                    eye_tilt_error=poses.get(key, {}).get("tilt_delta"),
                    visible_joints=poses.get(key, {}).get("visible"),
                    matched_joints=poses.get(key, {}).get("matched"),
                    seconds=round(data["seconds"], 3),
                    applied=sum(not r.get("skip") for r in data.get("trace", [])),
                )
            )
    if strict:
        if len(results) != len(NAMES) * len(METHODS) * len(OFFSETS) * len(VARIANTS):
            raise ValueError("Incomplete comparison matrix")
        for case, method, seed, filename in expected(tasks):
            settings = [
                load_if((out / f"eval/{k}" / filename).with_suffix(".json"))[
                    "settings"
                ]["guide"]
                for k in WEIGHTS
            ]
            control = load_if((out / "eval/confirm" / filename).with_suffix(".json"))[
                "settings"
            ]["guide"]
            if not all(s == control for s in settings):
                raise ValueError("Inconsistent face guidance configuration")
    return results


def paired(rows, prior, current):
    def group(m):
        return {(x["case"], x["method"], x["seed"]): x for x in rows if x["name"] == m}

    a, b = group(prior), group(current)
    joined = [(a[k], b[k]) for k in sorted(a.keys() & b.keys())]
    valid = [r for r in joined if all(x["sface"] is not None for x in r)]
    delta = [y["sface"] - x["sface"] for x, y in valid]

    def change(key, all_rows=valid):
        return mean(
            y[key] - x[key]
            for x, y in all_rows
            if x[key] is not None and y[key] is not None
        )

    return dict(
        total=len(joined),
        valid=len(valid),
        wins=sum(v > 0 for v in delta),
        target_valid=sum(
            x["target"] is not None and y["target"] is not None for x, y in valid
        ),
        target_wins=sum(
            y["target"] > x["target"]
            for x, y in valid
            if x["target"] is not None and y["target"] is not None
        ),
        ties=sum(v == 0 for v in delta),
        median=round(statistics.median(delta), 6) if delta else None,
        sface=mean(delta),
        prior_sface=mean(x["sface"] for x, y in valid),
        current_sface=mean(y["sface"] for x, y in valid),
        margin=mean(
            (y["sface"] - y["other"]) - (x["sface"] - x["other"])
            for x, y in valid
            if x["other"] is not None and y["other"] is not None
        ),
        ada=change("ada"),
        other=change("other"),
        source=change("source"),
        target=change("target"),
        pose=change("pose", joined),
        silhouette=change("silhouette", joined),
        seconds=change("seconds", joined),
    )


def compare_inputs(rows, model):
    overrides = []
    for row in rows:
        if row["name"] == model:
            overrides.append(dict(row, name=row["method"], method="paired_inputs"))
    return paired(overrides, "edit", "compact")


def summarize(rows):
    reports = {}
    for name, f in [
        ("all", lambda r: True),
        ("single", lambda r: r["method"] == "edit"),
        ("dual", lambda r: r["method"] == "compact"),
        ("char1", lambda r: r["char"] == 1),
        ("char5", lambda r: r["char"] == 5),
        ("fireside", lambda r: r["case"] in ("fire", "add")),
        *[(f"case_{k}", lambda r, case=k: r["case"] == case) for k in NAMES],
    ]:
        group = [r for r in rows if f(r)]
        data = {}
        for model, label in VARIANTS.items():
            selected = [r for r in group if r["name"] == model]
            data[model] = dict(
                label=label,
                n=len(selected),
                measured=sum(r["sface"] is not None for r in selected),
                skipped_guidance=sum(r["applied"] == 0 for r in selected)
                if model != "base"
                else None,
                **{
                    k: mean(r[k] for r in selected)
                    for k in (
                        "sface",
                        "ada",
                        "other",
                        "source",
                        "target",
                        "pose",
                        "silhouette",
                        "seconds",
                        "applied",
                    )
                },
                portrait=compare_inputs(group, model),
                against_base=paired(group, "base", model),
                against_guidance=paired(group, "confirm", model),
            )
        reports[name] = data
    return reports


def write(out, strict):
    rows = split_records(out, strict)
    if not rows:
        raise ValueError("No validation outputs yet")
    results = summarize(rows)
    with (out / "validation.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    (out / "validation.json").write_text(json.dumps(results, indent=2))
    for name, r in results["all"].items():
        print(
            name,
            r["n"],
            r["sface"],
            r["ada"],
            "vs base",
            r["against_base"]["sface"],
            "vs guided",
            r["against_guidance"]["sface"],
            "pose",
            r["pose"],
            "time",
            r["seconds"],
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=DEFAULT)
    p.add_argument(
        "--make", choices=["balanced"], help="Create the locked validation plan once"
    )
    p.add_argument("--strict", action="store_true")
    args = p.parse_args()
    if args.make:
        path = args.out / "designs/confirm.json"
        with path.open("x") as f:
            json.dump(design(args.make), f, indent=2)
    else:
        write(args.out, args.strict)
