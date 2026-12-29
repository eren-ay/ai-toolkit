"""Score the nine archived requests without modifying previous score archives."""

import json
import os
from pathlib import Path
from statistics import mean
from snapshot import DEFAULT
import audit
from refine_pilot import cases
import score
import pose_score

LABELS = {
    "base": "No LoRA",
    "uniform_072": "72 · 72 steps",
    "repeat72_432": "72 · 432 steps",
    "muse432_432": "432 · 432 steps",
}
METRICS = ["gallery", "ada", "reference", "target", "pose", "silhouette", "landmarks"]


def read(path):
    return json.loads(path.read_text())


def write(path, doc):
    path.write_text(json.dumps(doc, indent=2))


def avg(vals):
    good = [v for v in vals if v is not None]
    return round(mean(good), 5) if good else None


def compute(rows):
    result = {}
    for model in LABELS:
        data = [r["models"][model] for r in rows]
        result[model] = dict(
            detected=sum(x["box"] is not None for x in data),
            **{key: avg([x[key] for x in data]) for key in METRICS},
        )
        if model == "muse432_432":
            continue
        for key in METRICS:
            pairs = [
                (r["models"]["muse432_432"][key], x[key])
                for r, x in zip(rows, data, strict=True)
            ]
            delta = [a - b for a, b in pairs if a is not None and b is not None]
            direction = -1 if key in ("pose", "landmarks") else 1
            result[model][key + "_delta"] = dict(
                mean=avg(delta),
                wins=sum(d * direction > 0 for d in delta),
                ties=delta.count(0),
                total=len(delta),
            )
    return result


def setup(root, dest):
    out = dest / "measure"
    (out / "eval").mkdir(exist_ok=True, parents=True)
    for f in [
        "data",
        "views.json",
        "cases.json",
        *["eval/" + label for label in LABELS],
    ]:
        link = out / f
        if not link.is_symlink():
            link.symlink_to(os.path.relpath(root / f, link.parent))
        if link.resolve() != (root / f).resolve():
            raise ValueError("Wrong measurement inputs")
    return out


def run(root=DEFAULT):
    dest = root / "expand432"
    checks = audit.audit(root)
    write(dest / "audit.json", checks)
    out = setup(root, dest)
    views = read(root / "views.json")
    tasks = read(root / "cases.json")
    paths = []
    rows = []
    for old, req in cases(root):
        oldmeta = read(old.with_suffix(".json"))
        case, seed = req["case"], req["seed"]
        task = tasks[case]
        row = dict(
            case=case,
            seed=seed,
            width=req["width"],
            height=req["height"],
            prompt=req["caption"],
            models={},
        )
        rows.append(row)
        for k in ["ref", "target", "anchor"]:
            row[k] = "data/" + views[task[k]]["pixels"] + ".png"
        expected = dict(req, method="paired")
        for label in LABELS:
            path = out / "eval" / label / f"{case}-paired-{seed}.png"
            meta = read(path.with_suffix(".json"))
            settings = meta["settings"]
            ckpt = None
            if label != "base":
                model, step = label.rsplit("_", 1)
                ckpt = [model, int(step)]
            assert meta["request"] == expected and meta["model"] == label
            assert settings == dict(
                guide=oldmeta["settings"]["guide"], repeatable=True, checkpoint=ckpt
            )
            assert meta["grids"] == oldmeta["grids"]
            assert abs(meta["ref_energy"] - oldmeta["ref_energy"]) < 1e-5
            paths.append(path)
            row["models"][label] = {"file": str(path.relative_to(out))}
    assert len(set(paths)) == 36
    measures = score.measure(out, paths, full=True)
    poses = pose_score.run(out, paths)
    for row in rows:
        for k in ["ref", "target", "anchor"]:
            f = row[k]
            row[k] = dict(
                file=f,
                **{name: measures[f][name] for name in ["width", "height", "box"]},
            )
        for m, r in row["models"].items():
            f = r["file"]
            metrics = measures[f]
            assert (metrics["width"], metrics["height"]) == (
                row["width"],
                row["height"],
            )
            r.update({k: metrics[k] for k in ["width", "height", "box"]})
            for key, source, i in [
                ("gallery", "same", 0),
                ("ada", "same", 1),
                ("reference", "ref", 0),
                ("target", "target", 0),
            ]:
                r[key] = metrics[source][i] if metrics[source] is not None else None
            r.update(
                {
                    k: poses[f][k]
                    for k in ["pose", "landmarks", "silhouette", "matched", "visible"]
                }
            )
    summary = compute(rows)
    doc = dict(
        labels=LABELS,
        summary=summary,
        by_case={
            case: compute([r for r in rows if r["case"] == case])
            for case in sorted({r["case"] for r in rows})
        },
        rows=rows,
    )
    write(dest / "results.json", doc)
    publish(dest)
    for k, v in summary.items():
        print(k, {m: v[m] for m in ["detected", *METRICS]})


def publish(dest):
    template = Path(__file__).with_name("compare_pairs.html").read_text()
    (dest / "index.html").write_text(
        template.replace(
            "/*DATA*/", json.dumps(read(dest / "results.json")).replace("<", r"\u003c")
        )
    )


if __name__ == "__main__":
    run()
