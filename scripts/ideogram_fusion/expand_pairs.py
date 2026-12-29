"""Build a role-checked extension of the archived pilot, without editing reviews."""

import hashlib
import json
import random
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

from PIL import Image

# Import snapshot first to add the local Pair Studio modules to sys.path.
from snapshot import DEFAULT, C, read_choices

# isort: split
from pairs import check_view

import app
import muse

BASE = DEFAULT / "expand432"


def read(path):
    return json.loads(path.read_text())


def store(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False))
    tmp.replace(path)


def extend(root=DEFAULT):
    rows = read(root / "train.json")
    views = read(root / "views.json")
    cases = read(root / "cases.json")
    blocked = {
        views[t[k]]["pixels"]
        for t in cases.values()
        for k in ("ref", "anchor", "target")
    }
    choices, _ = read_choices(C)
    rng = random.Random(432)
    groups = {}
    regions = read(root / "regions.json")
    for row in rows:
        groups.setdefault(row["target"], []).append(row)
    assert len(groups) == 36 and len(rows) == 72

    def stem(k):
        return k[:4]

    for target, prior in sorted(groups.items()):
        char = prior[0]["char"]
        used = {stem(r["ref"]) for r in prior}
        used.add(stem(target))
        eligible = [
            stem(k) + "_ref"
            for k in sorted(groups)
            if k[0] == str(char) and k != target
        ]
        counts = {
            r: sum(stem(a["ref"]) == stem(r) for lst in groups.values() for a in lst)
            for r in eligible
        }
        remaining = [r for r in eligible if stem(r) not in used]
        rng.shuffle(remaining)
        remaining.sort(key=counts.get)
        new = remaining[:10]
        # Keep the same 36 targets. Char 5 has 11 distinct other photos,
        # so one additional example per target uses a different background view.
        if len(new) == 9:
            alts = [r for r in new if r + "_cut" in views]
            new.append(min(alts, key=counts.get) + "_cut")
        assert len(new) == 10
        for j, key in enumerate(new, 2):
            ref = key
            if char == 1 and ref + "_cut" in views and rng.random() < 0.5:
                ref += "_cut"
            anchor = (
                next(r["anchor"] for r in prior if r["anchor"][:4] != ref[:4])
                if any(r["anchor"][:4] != ref[:4] for r in prior)
                else next(
                    r
                    for r in eligible
                    if r[:4] != ref[:4] and regions[views[r]["pixels"]]["face"]
                )
            )
            prior.append(
                {
                    "char": char,
                    "ref": ref,
                    "target": target,
                    "anchor": anchor,
                    "rotation": j,
                }
            )
    seen = set()
    for group in groups.values():
        for row in group:
            for col in ("ref", "anchor", "target"):
                check_view(
                    row[col],
                    "target" if col == "target" else "ref",
                    row["char"],
                    views,
                    choices,
                    blocked,
                )
            assert (
                len({views[row[k]]["name"] for k in ["ref", "anchor", "target"]}) == 3
            )
            seen.add(tuple(views[row[k]]["pixels"] for k in ["ref", "target"]))
    assert len(seen) == 432
    return groups, views


def make_request(group, views, rows=None):
    first = group[0]

    def picture(key, size):
        p = DEFAULT / "data" / (views[key]["pixels"] + ".png")
        im = Image.open(p).convert("RGB")
        im.thumbnail((size, size), Image.Resampling.LANCZOS)
        return muse.photo(im)

    def msg(s):
        return {"type": "text", "text": s}

    facts = first["single"]["instruction_caption"]
    text = " ".join(item["desc"] for item in facts["content_change_instructions"])
    parts = [
        msg(
            "Desired final photo. All reference photos are of the SAME character. Final image notes: "
            + text
        ),
        picture(first["target"], 512),
    ]
    keys = {}
    for row in group[2:] if rows is None else rows:
        key = "edit_" + str(row["rotation"])
        keys[key] = muse.STRING
        state = (
            "isolated on gray, add the destination setting"
            if row["ref"].endswith("_cut")
            else "scene"
        )
        parts.extend([msg(f"Reference for {key} ({state})"), picture(row["ref"], 224)])
    parts.append(
        msg(
            """Compare each labeled reference to the ONE desired photo at the start. Write a distinct, short imperative high-level instruction for each edit telling an image editor how to turn THAT reference into the desired result. In each independent edit the reference is called image 1. Use 22-36 words per edit. Name the destination outfit and pose, setting and an important change specific to that starting photo, including new background if applicable. Describe the final state accurately, even when the source and destination are similar. Preserve identity. No invented details. Never mention the desired photo, labels, numbers other than image 1, multiple pictures, another person, or replacing the person. Use normal English. Output only the required JSON."""
        )
    )
    return parts, muse.schema_object(keys)


def complete_group(group, views):
    parts, schema = make_request(group, views)
    key = group[0]["target"]
    digest = hashlib.sha256(muse.compact([parts, schema]).encode()).hexdigest()
    dest = BASE / "muse" / f"{key}.json"
    if dest.is_file():
        if read(dest)["request"] != digest:
            raise ValueError("Changed inputs " + key)
        return
    t = time.monotonic()
    # A request must contain the target and no more than three references.
    # Retain the complete group digest so archived experiments stay immutable.
    result = {}
    size = muse.MAX_IMAGES - 1
    for start in range(2, len(group), size):
        subset = group[start : start + size]
        content, fields = make_request(group, views, subset)
        result.update(muse.complete(content, fields, "edit_batch", 456 * len(subset)))
    if not muse.valid_observation(result, schema):
        raise ValueError(key)
    store(
        dest,
        {
            "request": digest,
            "model": muse.MODEL,
            "refs": [row["ref"] for row in group[2:]],
            "answers": result,
        },
    )
    print(key, round(time.monotonic() - t, 1), result["edit_2"], flush=True)


def run():
    BASE.mkdir(exist_ok=True)
    (BASE / "muse").mkdir(exist_ok=True)
    groups, views = extend()
    store(BASE / "pairs.json", groups)
    with urllib.request.urlopen("http://127.0.0.1:8676/batch/status") as res:
        state = json.load(res)
    if state["running"] or state["stage"]:
        raise RuntimeError("Pair Studio busy")
    app.wake()
    items = list(groups.values())
    complete_group(items[0], views)
    with ThreadPoolExecutor(max_workers=3) as pool:
        list(pool.map(lambda g: complete_group(g, views), items[1:]))
    print("Complete", flush=True)


if __name__ == "__main__":
    run()
