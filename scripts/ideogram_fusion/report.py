"""Self-contained comparison manifest + HTML viewer, with relative local assets."""

from __future__ import annotations
import argparse
import json
from pathlib import Path
import re
from snapshot import DEFAULT
from paired import comparisons, summarize

SCENES = {
    "fire": "Fireside · photo",
    "add": "Fireside · add scene",
    "plain": "Fireside · cutouts",
    "remove": "Fireside · remove scene",
    "tree": "Christmas tree",
    "street": "Night walk",
    "balcony": "Balcony · sunset",
    "cut": "Balcony · cutouts",
}
METHODS = {
    "edit": "Full reference",
    "compact": "Full + face",
    "original": "Original prompt",
    "dual": "Full + large face",
    "portrait": "Face only",
    "zoom": "Full + face from same photo",
}
NAMES = {
    "one": "Char 1 · face-weighted LoRA",
    "two": "Both · face-weighted LoRA",
    "uniform": "Both · standard LoRA",
    "joint": "Both · LoRA + fusion",
    "reference": "Both · fusion alone",
    "identity": "Both · fusion + identity loss",
    "transfer": "Char 1 · fusion + identity loss",
    "loraid": "Both · LoRA + identity loss",
    "base": "Base model",
    "repeat": "Repeat control",
    "restored": "Reloaded fusion · 24",
    "native": "Native reference size",
    "smallface": "256 px face",
    "midface": "512 px face",
    "sourceface": "Own face · 384 px",
    "larger": "Higher resolution",
    "newface": "Alternate portrait",
    "wide": "Reframed prompt",
    "confirm": "Validated · face guidance",
    "confirm_lora": "Guidance + LoRA · 72 steps",
    "confirm_fusion": "Guidance + Char 1 fusion · 24 steps",
    "hybriduniform": "0.12 + standard LoRA",
    "hybrididentity": "0.12 + fusion & identity loss",
    "larger_guided": "Higher resolution + guidance",
    "early": "Early face guidance",
    "soft": "Soft face guidance",
    "focus1": "Reference emphasis · 1",
    "focus2": "Reference emphasis · 2",
    "focuslate": "Later emphasis",
    "focusfull": "Emphasize main image",
    "focusdetail": "Emphasize second image",
}


def display(key):
    found = re.fullmatch(r"(\w+)_(\d{3,4})", key)
    if found:
        return NAMES.get(found[1], found[1]) + f" · {int(found[2])} steps"
    if re.fullmatch(r"g\d+", key):
        return f"Face guidance · {int(key[1:]) / 100:g}"
    return NAMES.get(key, key)


def read(path, fallback=None):
    return json.loads(path.read_text()) if path.exists() else fallback


def manifest(out):
    tasks = read(out / "cases.json")
    views = read(out / "views.json")
    metrics = read(out / "metrics.json", {})
    poses = read(out / "pose-scores.json", {})
    review = read(out / "review.json", {})
    results = []
    files = {}
    labels = set()
    refs = {}
    validation = read(out / "validation.json", {})
    for key, record in metrics.items():
        if not key.startswith("eval/") or not (out / key).is_file():
            continue
        label = Path(key).parent.name
        if label in ("repeat", "restored"):
            continue
        doc = read((out / key).with_suffix(".json"))
        if not doc:
            continue
        s = doc["request"]
        name = s["case"]
        if name not in tasks:
            continue
        label_name = label + "/" + s["method"]
        fields = {
            k: record.get(k) for k in ("same", "other", "ref", "target", "anchor")
        }
        labels.add(label)
        results.append(
            dict(
                file=key,
                scene=name,
                method=s["method"],
                model=label,
                combo=label_name,
                steps=sum(not item.get("skip") for item in doc["trace"])
                if "trace" in doc
                else None,
                seed=s["seed"],
                width=s["width"],
                height=s["height"],
                seconds=round(doc["seconds"], 2),
                refs=[a[0] for a in s["refs"]],
                boxes=[a[2] for a in s["refs"]],
                pose=poses.get(key, {}).get("pose"),
                silhouette=poses.get(key, {}).get("silhouette"),
                prompt=s["caption"]["instruction_caption"]["high_level_instruction"],
                **fields,
            )
        )
        for k in [tasks[name]["target"], tasks[name]["ref"]] + [
            a[0] for a in s["refs"]
        ]:
            view = views[k]
            refs[k] = dict(
                file="data/" + view["pixels"] + ".png",
                name=Path(view["name"]).name,
                kind="Cutout" if k.endswith("_cut") else "Photo",
                size=view["size"],
            )
    for file in {r["file"] for r in results} | {v["file"] for v in refs.values()}:
        q = metrics.get(file, {})
        sizes = next(
            (v["size"] for v in refs.values() if v["file"] == file), (None, None)
        )
        files[file] = dict(
            box=q.get("box"), w=q.get("width", sizes[0]), h=q.get("height", sizes[1])
        )
    summaries = []
    for name in sorted(labels):
        if name == "base":
            continue
        matched = comparisons(metrics, "base", name)
        if not matched:
            continue
        stats = summarize(matched)
        valid = [
            (poses[r["key"]]["pose"], poses[r["control"]]["pose"])
            for r in matched
            if poses.get(r["key"], {}).get("pose") is not None
            and poses.get(r["control"], {}).get("pose") is not None
        ]
        stats["pose"] = (
            round(sum(a - b for a, b in valid) / len(valid), 5) if valid else None
        )
        stats["label"] = name
        stats["short"] = display(name)
        summaries.append(stats)
    rows = sorted(
        results,
        key=lambda r: (
            r["scene"],
            r["seed"],
            r["model"] != "base",
            r["model"],
            r["method"],
        ),
    )
    return dict(
        samples=rows,
        sheets=all(
            (out / f"results-{label}{suffix}.jpg").is_file()
            for label in ["faces", "full"]
            for suffix in ["", "-2"]
        ),
        validation=validation,
        refs=refs,
        media=files,
        stats=summaries,
        methods=METHODS,
        scenes={
            k: {
                "title": v,
                **{f: tasks[k][f] for f in ("ref", "target", "anchor", "seed")},
            }
            for k, v in SCENES.items()
            if k in tasks
        },
        names={**{n: display(n) for n in labels}, **review.get("names", {})},
        review=review,
    )


def write(out):
    data = manifest(out)
    template = Path(__file__).with_name("viewer.html").read_text()
    serialized = json.dumps(data, ensure_ascii=False, separators=(",", ":")).replace(
        "<", "\\u003c"
    )
    marker = r"/\*DATA\*/\s*\{\}"
    if len(re.findall(marker, template)) != 1:
        raise ValueError("Missing or duplicated comparison data placeholder")
    page = re.sub(marker, lambda _: serialized, template, count=1)
    tmp = out / "index.tmp"
    tmp.write_text(page)
    tmp.replace(out / "index.html")
    print(
        "Published",
        len(data["samples"]),
        "renders",
        len(data["names"]),
        "models / inference settings",
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--out", type=Path, default=DEFAULT)
    write(cli.parse_args().out)
