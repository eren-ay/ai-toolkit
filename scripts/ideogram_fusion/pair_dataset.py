"""Self-contained navigation over the exact 432-row training schedule."""

from collections import defaultdict
import json
from pathlib import Path


def dataset(root, rows, plan):
    views = json.loads((root / "views.json").read_text())

    def image(k):
        v = views[k]
        return [v["name"], v["pixels"], k.endswith("_cut")]

    steps = {(s["target"], s["refs"][0][0]): (i, s) for i, s in enumerate(plan, 1)}
    groups = defaultdict(list)
    for row in sorted(rows, key=lambda r: (r["target"], r["rotation"])):
        i, s = steps[row["target"], row["ref"]]
        if s["caption"] != row["single" if s["kind"] == "single" else "two"]:
            raise ValueError("Unexpected caption")
        groups[row["target"]].append(
            dict(
                step=i,
                ref=image(row["ref"]),
                target=image(row["target"]),
                kind=s["kind"],
                detail=image(s["refs"][1][0]) if len(s["refs"]) > 1 else None,
                box=s["refs"][1][2] if len(s["refs"]) > 1 else None,
                json=s["caption"],
            )
        )
    template = Path(__file__).with_name("pair_dataset.html").read_text()
    (root / "expand432/dataset.html").write_text(
        template.replace(
            "/*DATA*/", json.dumps(groups, ensure_ascii=False).replace("<", r"\u003c")
        )
    )
