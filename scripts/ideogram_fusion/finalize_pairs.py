"""Join per-pair Muse edits with reviewed single-image Muse observations."""

from copy import deepcopy
from collections import Counter
import re
from snapshot import DEFAULT
from expand_pairs import BASE, read, store, extend
import muse

# Visible overlays in the uncleaned source scene versions only.
OVERLAYS = {
    "1_00_ref": "Remove the small WILDSKIRTS.COM watermark at the lower left.",
    "1_01_ref": "Remove the small WILDSKIRTS.COM watermark at the upper left.",
    "1_06_ref": "Remove the small WILDSKIRTS.COM watermark at the upper left.",
    "5_02_ref": "Remove the thin playback line along the lower edge.",
}
# Manual visual corrections, restricted to the extension rows.
CORRECT = {
    "1_06": {
        0: "Stand in front of the ivy with feet apart. Raise the cap on the viewer's left and look up toward it with a slight smile."
    },
    "1_25": {
        3: "Frame the seated woman from head to bent knees, with the stairs behind her in subdued side light."
    },
    "1_27": {
        0: "Face the camera but turn her head and eyes toward the left of the picture. Bend the arm on the viewer's left behind her head and rest her other hand on her hip."
    },
    "1_28": {
        0: "Seat her with legs crossed, one hand on her shin and the other on the sofa. Look toward the camera."
    },
    "1_36": {
        1: "Dress her in a pale beige jacket over a black top with her hair in a short brown bob."
    },
    "5_02": {
        0: "Stand facing the camera with feet close together. Hold her arms slightly out to either side with elbows bent, lips slightly parted."
    },
    "5_03": {
        1: "Use a dark brown sleeveless dress with a plunging neckline, layered necklaces and long wavy hair swept to one side.",
        2: "Show a warmly lit room with a striped bedspread at the left and glass panels at the right.",
        3: "Frame her head and torso at eye level with a little space above her head.",
    },
    "5_10": {
        3: "Frame her from above the head to the knees in warm indoor light, facing the camera."
    },
    "5_33": {
        0: "Face the camera with a slight head tilt and relaxed lips. Keep her hands below the bottom edge."
    },
}
# Same outfit across nearby poses, including photos with tighter framing.
LOOKS = [
    {"1_00", "1_01"},
    {"1_12", "1_13"},
    {"1_22", "1_23"},
    {"1_24", "1_25"},
    {"1_26", "1_27"},
    {"1_35", "1_36"},
    {"1_38", "1_39", "1_40", "1_41"},
    {"5_03", "5_10", "5_11", "5_12", "5_13"},
    {"5_05", "5_07"},
    {"5_32", "5_33", "5_35"},
]
UNSAFE = re.compile(
    r"\b(?:different (?:person|woman|girl|identity)|another (?:woman|person|girl)|replace (?:the )?(?:woman|person|face)|(?:delete|remove|erase) (?:her |both |the |left |right )*(?:hands?|arms?(?! (?:band|wrap|warmer))|head|legs?|eyes?|face|body)\b|image\s*(?:[02-9]|1\d)|edit_\d+|target (?:photo|image)|desired (?:photo|image)|photo [2-9]|reference [2-9])|[?{}]",
    re.I,
)


def clean(text):
    text = re.sub(r"\s+", " ", text.strip())
    text = re.sub(r"^Update image 2\?\s*", "", text)
    text = re.sub(r"\bimage\s*1\b", "image 1", text, flags=re.I)
    text = re.sub(
        r"\bno hands(?! visible| shown)\b", "hands outside the frame", text, flags=re.I
    )
    text = re.sub(
        r"\bremove (?:the |her )?hands?\b",
        "frame her with hands out of view",
        text,
        flags=re.I,
    )
    text = re.sub(r"\bscan lines,?\s*", "", text, flags=re.I)
    return text.rstrip(" ,.;") + "."


def finish(row, base, answer, changes):
    target, src = row["target"][:4], row["ref"][:4]
    key = f"{row['target']}/{row['rotation']}"
    headline = clean(changes.get(key, answer))
    if UNSAFE.search(headline) or not 40 <= len(headline) <= 420:
        raise ValueError(f"Unexpected high-level instruction {key}: {headline}")
    out = deepcopy(row)
    for kind in ["single", "two"]:
        doc = deepcopy(base[kind])
        ic = doc["instruction_caption"]
        ic["high_level_instruction"] = headline
        edit = ic["content_change_instructions"]
        for i, v in CORRECT.get(target, {}).items():
            edit[i]["desc"] = v
        for entry in edit:
            entry["desc"] = (
                entry["desc"]
                .replace(", neck tattoo.", ".")
                .replace("with visible scan lines", "")
                .replace("with scan lines", "")
                .replace(" .", ".")
                .replace("earr’d", "earrings")
            )
        if row["ref"].endswith("_cut"):
            edit[2]["desc"] = (
                "Replace the flat gray backdrop with the following scene. "
                + edit[2]["desc"]
            )
        if any(src in group and target in group for group in LOOKS):
            outfit = edit.pop(1)
            ic["content_that_stay_the_same"].append(
                dict(
                    type="character_reference:character_same",
                    desc="Keep the outfit consistent. " + outfit["desc"],
                )
            )
        if row["ref"] in OVERLAYS:
            edit.append(
                dict(
                    type="text_remove" if src != "5_02" else "spot_change",
                    desc=OVERLAYS[row["ref"]],
                )
            )
        out[kind] = muse.normalize(doc)
    return out


def build(partial=False):
    groups, views = extend()
    if groups != read(BASE / "pairs.json"):
        raise ValueError("Selection changed")
    original = read(DEFAULT / "train.json")
    changes = read(BASE / "review.json") if (BASE / "review.json").exists() else {}
    rows = original.copy()
    errors = []
    missing = []
    for name, group in groups.items():
        dest = BASE / "muse" / f"{name}.json"
        if not dest.exists():
            missing.append(name)
            continue
        result = read(dest)
        if [s["ref"] for s in group[2:]] != result["refs"]:
            raise ValueError("Wrong sources")
        for r in group[2:]:
            try:
                rows.append(
                    finish(
                        r,
                        group[0],
                        result["answers"]["edit_" + str(r["rotation"])],
                        changes,
                    )
                )
            except ValueError as e:
                errors.append(str(e))
    counts = Counter(r["target"] for r in rows)
    summary = dict(
        pairs=len(rows),
        targets=len(counts),
        per_char=dict(Counter(r["char"] for r in rows)),
        views=len(
            {(views[r["ref"]]["pixels"], views[r["target"]]["pixels"]) for r in rows}
        ),
        underlying=len(
            {(views[r["ref"]]["name"], views[r["target"]]["name"]) for r in rows}
        ),
        cutouts=sum(r["ref"].endswith("_cut") for r in rows),
        single_captions=len({muse.compact(r["single"]) for r in rows}),
        reviewed_edits=len(changes),
        missing=missing,
        errors=errors,
    )
    store(BASE / "status.json", summary)
    print(
        {k: v if k not in ("missing", "errors") else len(v) for k, v in summary.items()}
    )
    for msg in errors[:4]:
        print(msg[:230])
    if partial:
        return
    if errors or missing or set(counts.values()) != {12} or summary["views"] != 432:
        raise ValueError("Incomplete pilot")
    for r in rows:
        for key in ("single", "two"):
            assert muse.normalize(r[key]) == r[key]
    store(BASE / "train.json", rows)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--partial", action="store_true")
    build(parser.parse_args().partial)
