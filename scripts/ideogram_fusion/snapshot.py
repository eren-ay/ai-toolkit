"""Read selected Pair Studio views into a separate, immutable experiment directory."""

import argparse
from contextlib import closing
import hashlib
import json
from pathlib import Path
import sqlite3
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/ideogram_pair_editor"))
import selection as sel
import sapiens_analysis as sa
import visual_checks as vc
from PIL import Image

C = ROOT / "datasets/character-consistency"
DEFAULT = C / "pilots/fusion-04"
SOURCE = Path("/hdd/dataset-syntetic-persons")
# The balcony sequence and the evaluation seeds' images can never occur in training.
PRIMARY = {
    "char-1/02_9736986.jpg",
    "char-1/02_9736991.jpg",
    "char-1/02_9736997.jpg",
} | {f"char-5/{i:03}.png" for i in [18, 25, 27, 28, 29]}


def read_choices(work):
    with closing(
        sqlite3.connect((work / "review.sqlite3").as_uri() + "?mode=ro", uri=True)
    ) as db:
        return sel.choices(db), dict(db.execute("select folder,holdout from splits"))


def snapshot(out, work, source):
    images = out / "data"
    images.mkdir(exist_ok=True, parents=True)
    choices, splits = read_choices(work)
    rows = {}
    if (out / "views.json").exists():
        raise FileExistsError("Existing snapshot. Use --analyze to reuse it.")
    for folder in ("char-1", "char-5"):
        for index, name in enumerate(
            sorted(n for n in choices if n.startswith(folder + "/"))
        ):
            number = int(Path(name).stem) if folder == "char-5" else index
            stem = f"{folder[-1]}_{number:02}"
            for side in ["ref", "target"]:
                if not sel.allowed(choices, name, side, manual=False):
                    continue
                opt = choices[name]
                for cut in sel.modes(opt, side):
                    k = f"{stem}_{side}" + ("_cut" if cut else "")
                    view = sel.view(opt, side, cut)
                    im = sel.crop(source / name, view).convert("RGB")
                    digest = hashlib.sha256(
                        f"{im.size}".encode() + im.tobytes()
                    ).hexdigest()
                    dest = images / (digest + ".png")
                    if not dest.exists():
                        im.save(dest, compress_level=2)
                    rows[k] = dict(
                        name=name,
                        role=opt["role"],
                        side=side,
                        view=view,
                        updated=opt["updated"],
                        pixels=digest,
                        size=list(im.size),
                        folder=folder,
                        marked_holdout=bool(splits[folder]),
                        reserved=name in PRIMARY,
                    )
    if not PRIMARY <= {v["name"] for v in rows.values()}:
        raise ValueError("Missing selected test view")
    (out / "views.json").write_text(json.dumps(rows, indent=2))
    return rows


def analyze(out, rows):
    if sa.SIZE != "0.4b":
        raise ValueError("This run expects PAIR_SAPIENS_SIZE=0.4b")
    unique = {v["pixels"]: k for k, v in rows.items()}
    files = list(unique)
    stats = {}
    for start in range(0, len(files), 40):
        group = files[start : start + 40]
        imgs = [
            Image.open(out / "data" / (sha + ".png")).convert("RGB") for sha in group
        ]
        parts = sa.analyze(imgs)
        for sha, im, (mask, joints) in zip(group, imgs, parts):
            person = vc.person(im, mask, joints)
            key = sa.key(im)
            face = person.regions["face"][0] if person else None
            stats[sha] = dict(
                cache=key,
                face=face,
                hands=person.hands if person else [],
                landmarks=len(joints),
            )
            print(unique[sha], im.size, face, len(joints), flush=True)
    (out / "regions.json").write_text(json.dumps(stats, indent=2))
    print(
        "Views",
        len(rows),
        "Distinct",
        len(stats),
        "Trusted faces",
        sum(bool(r["face"]) for r in stats.values()),
        sa.counts,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=DEFAULT)
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--analyze", action="store_true")
    args = parser.parse_args()
    rows = (
        json.loads((args.out / "views.json").read_text())
        if args.analyze
        else snapshot(args.out, C, args.source)
    )
    analyze(args.out, rows)
