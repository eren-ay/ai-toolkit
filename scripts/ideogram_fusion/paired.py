"""Summarize *matched* outputs. Never compare means over different prompts."""

from pathlib import Path
import argparse
import json
import numpy as np
from snapshot import DEFAULT


def mean(numbers):
    return float(np.mean(numbers)) if len(numbers) else None


def comparisons(metrics, control, label, methods=None, scenes=None, seeds=None):
    result = []
    for key, current in sorted(metrics.items()):
        if not key.startswith("eval/" + label + "/"):
            continue
        case, method, seed = Path(key).stem.split("-")
        if (
            scenes
            and case not in scenes
            or methods
            and method not in methods
            or seeds
            and int(seed) not in seeds
        ):
            continue
        compare_to = "eval/" + control + "/" + Path(key).name
        if compare_to not in metrics:
            continue
        prior = metrics[compare_to]
        record = dict(
            key=key,
            control=compare_to,
            scene=case,
            method=method,
            seed=int(seed),
            identical=current["sha"] == prior["sha"],
        )
        for col in ("same", "other", "target", "ref", "anchor"):
            record[col] = (
                np.subtract(current[col], prior[col]).tolist()
                if current[col] and prior[col]
                else None
            )
        result.append(record)
    return result


def summarize(rows):
    valid = [x for x in rows if x["same"] is not None]

    def delta(k):
        d = [x[k] for x in valid if x[k] is not None]
        return np.mean(d, axis=0).round(4).tolist() if d else [None, None]

    return dict(
        n=len(rows),
        valid=len(valid),
        same=delta("same"),
        other=delta("other"),
        target=delta("target"),
        ref=delta("ref"),
        sface_wins=sum(r["same"][0] > 0 for r in valid),
        identical=sum(r["identical"] for r in rows),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--models", nargs="+", default=["*"])
    p.add_argument("--methods", nargs="+")
    p.add_argument("--cases", nargs="+")
    p.add_argument("--seeds", nargs="+", type=int)
    p.add_argument("--against", default="base")
    p.add_argument("--out", type=Path, default=DEFAULT)
    a = p.parse_args()
    metrics = json.loads((a.out / "metrics.json").read_text())
    print(
        "                              Usable  Gains   ΔSFace  ΔAdaFace  ΔOther   ΔTarget   ΔRef"
    )
    for label in sorted(
        {
            p.name
            for model in a.models
            for p in (a.out / "eval").glob(model)
            if p.is_dir() and p.name != a.against
        }
    ):
        rows = comparisons(metrics, a.against, label, a.methods, a.cases, a.seeds)
        if not rows:
            continue
        stats = summarize(rows)
        fmt = lambda x: f"{x:+8.3f}" if x is not None else "      n/a"
        print(
            f"{label:>28}",
            f"{stats['valid']:>3}/{stats['n']:<3}",
            f"{stats['sface_wins']:>2}/{stats['valid']:<2}",
            *(
                fmt(x)
                for x in (
                    *stats["same"],
                    stats["other"][0],
                    stats["target"][0],
                    stats["ref"][0],
                )
            ),
        )
