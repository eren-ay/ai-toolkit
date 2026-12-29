"""Build an auditable role-limited pilot, leaving the review database unchanged."""

import json
from snapshot import DEFAULT, PRIMARY, read_choices, C
from cases import caption
from describe import TARGETS, RESERVED
import muse

# Extra pose cues and visibly incorrect descriptions flagged when reviewing Muse.
MANUAL = {
    "1_00": dict(
        pose="Seat her with legs crossed, one hand lifted under her chin and the other on her lap. Turn her eyes to the left edge of the frame and give her a slight smile.",
        outfit="Give her long wavy hair and a yellow floral wrap dress with short sleeves and beige slides.",
        shot="Use a full-length seated photograph in daylight with table and planter visible.",
    ),
    "1_01": dict(
        pose="Cross her legs on a black chair, tilt her head down and lower her gaze. Bend one elbow, keeping her fingers near her cheek. Rest the opposite hand on her dress.",
        shot="Include her legs and sandals in the seated portrait at street level, in daylight.",
    ),
    "1_08": dict(
        summary="Show the woman from image 1 looking over her shoulder at a café counter in light blue flared jeans, black crop top and loose denim jacket.",
        pose="Stand with her back partly toward the camera and look over her shoulder, one elbow bent behind her waist.",
        outfit="Dress her in light blue flared jeans and a black cropped top with a denim jacket hanging off her shoulders and black and white sneakers.",
    ),
    "1_09": dict(
        summary="Show the woman from image 1 at the gym beside a weight machine, wearing a black cropped top and blue tie-dye leggings.",
        pose="Stand facing the camera with one knee bent at the gym machine. Rest one hand on the knee and extend the other arm to the side.",
    ),
    "1_13": dict(
        outfit="Use a loose white shirt over a black cropped top, olive pants, a necklace and long, wavy brown hair."
    ),
    "1_21": dict(
        pose="Seat her on the bench with both knees drawn up and her hands lifted on either side of her head. Have her look straight ahead."
    ),
    "1_23": dict(
        summary="Show the woman from image 1 in a café wearing a graphic crop top with a short denim skirt and tall black boots.",
        pose="Stand side-on with one leg extended toward the left. Raise one hand in front of her and bend her other arm at the hip. Look down.",
    ),
    "1_24": dict(
        shot="Show her from head to upper legs against dark concrete with strong side lighting."
    ),
    "1_27": dict(
        shot="Crop from the head to the hips at eye level in dim night lighting."
    ),
    "1_31": dict(
        shot="Use an overhead selfie with her face close to the camera and her torso receding toward the bottom of the frame."
    ),
    "1_35": dict(
        outfit="Use a beige jacket over a black top and short brown hair.",
        shot="Frame her from her head to the restaurant table with warm ambient lighting.",
    ),
    "1_36": dict(
        outfit="Keep her outfit a pale beige jacket over a black top and her hair a short brown bob."
    ),
    "1_39": dict(
        shot="Use a close portrait including the head and upper torso in bright window light."
    ),
    "1_40": dict(
        outfit="Give her short brown hair and a fitted black dress with crisscross halter straps."
    ),
    "1_41": dict(
        pose="Turn her head toward the left edge of the picture and lift one hand to her upper chest. Look to the side."
    ),
    "5_09": dict(
        pose="Stand slightly turned towards the viewer with legs apart. Lift one hand toward her lower face, holding a green coconut in her other hand.",
        outfit="Give her light beachwear, a short white skirt and loose long hair.",
    ),
    "5_11": dict(
        pose="Have her stand facing the camera with a broad smile, arms at her sides."
    ),
    "5_12": dict(
        pose="Lean forward into a close-up with her mouth open in a smile, eyes looking into the lens."
    ),
    "5_13": dict(
        pose="Place both hands high on her chest with fingers spread, facing the camera with her lips parted."
    ),
}

# For each target choose one related view and one more challenging example.
# Each target receives equal sampling frequency regardless of its number of versions.
REFS = {
    1: {
        0: (1, 8),
        1: (0, 25),
        6: (9, 13),
        8: (6, 0),
        9: (6, 13),
        12: (13, 25),
        13: (12, 21),
        21: (22, 13),
        22: (23, 25),
        23: (22, 21),
        24: (25, 13),
        25: (24, 13),
        26: (27, 9),
        27: (26, 33),
        28: (26, 35),
        31: (33, 40),
        33: (31, 38),
        35: (36, 40),
        36: (35, 31),
        38: (39, 36),
        39: (38, 35),
        40: (41, 33),
        41: (40, 38),
        42: (35, 12),
    },
    5: {
        2: (5, 11),
        3: (10, 32),
        5: (7, 3),
        7: (5, 33),
        9: (2, 11),
        10: (11, 5),
        11: (10, 33),
        12: (13, 7),
        13: (12, 32),
        32: (33, 3),
        33: (35, 11),
        35: (32, 13),
    },
}


def clean(s):
    return (
        s.strip().replace("high-waised", "high-waisted").replace("。", ".").rstrip(". ")
        + "."
    )


def build(out=DEFAULT):
    views = json.loads((out / "views.json").read_text())
    cases = json.loads((out / "cases.json").read_text())
    choices, _ = read_choices(C)
    reserved = {
        views[t[k]]["pixels"]
        for t in cases.values()
        for k in ("ref", "anchor", "target")
    }
    rows = []
    for ident, targets in TARGETS.items():
        for n in targets:
            stem = f"{ident}_{n:02}"
            target = stem + "_target"
            facts = json.loads((out / "observations" / (target + ".json")).read_text())
            facts.update(MANUAL.get(stem, {}))
            for j, m in enumerate(REFS[ident][n]):
                ref = f"{ident}_{m:02}_ref"
                if ref + "_cut" in views and (j == 1 or ident == 1 and m in [0, 1]):
                    ref += "_cut"
                # Distinct close-up, when requested. Never use the target as its own condition.
                anchors = (
                    [13, 25, 12, 21, 22]
                    if ident == 1 and n <= 25
                    else [35, 36, 38, 31, 39]
                    if ident == 1
                    else [3, 11, 13, 32, 33]
                )
                anchor = next(
                    f"{ident}_{k:02}_ref" for k in anchors if k != n and k != m
                )
                for key, role in [(ref, "ref"), (target, "target"), (anchor, "ref")]:
                    check_view(key, role, ident, views, choices, reserved)
                if len({views[k]["name"] for k in [ref, target, anchor]}) != 3:
                    raise ValueError(stem)
                doc = caption(
                    *(
                        clean(facts[k])
                        for k in ["summary", "pose", "outfit", "scene", "shot"]
                    ),
                    "Preserve natural lighting.",
                )
                # Put framing in the perspective field and leave the source medium alone.
                ic = doc["instruction_caption"]
                ic["content_change_instructions"][3]["desc"] = clean(facts["shot"])
                ic["style_change_instructions"] = []
                ic["content_that_stay_the_same"][0]["desc"] = (
                    "Preserve her identity, facial proportions, eye shape, nose and lips."
                )
                two = json.loads(json.dumps(doc))
                two["instruction_caption"]["content_that_stay_the_same"][0]["desc"] += (
                    " Image 2 shows her face in detail. Use it only for her facial identity."
                )
                rows.append(
                    dict(
                        char=ident,
                        ref=ref,
                        target=target,
                        anchor=anchor,
                        rotation=j,
                        single=muse.normalize(doc),
                        two=muse.normalize(two),
                    )
                )
    (out / "train.json").write_text(json.dumps(rows, indent=2, ensure_ascii=False))
    return rows


def check_view(key, role, ident, views, choices, reserved):
    v = views[key]
    choice = choices[v["name"]]
    if (
        choice["updated"] != v["updated"]
        or choice["role"] not in (role, "both")
        or v["side"] != role
    ):
        raise ValueError(f"Changed or invalid role for {key}")
    if v["folder"] != f"char-{ident}" or ident not in (1, 5):
        raise ValueError(f"Unexpected training folder for {key}")
    if (
        v["name"] in PRIMARY
        or v["pixels"] in reserved
        or int(key.split("_")[1]) in RESERVED[ident]
    ):
        raise ValueError(f"Evaluation leak for {key}")


if __name__ == "__main__":
    r = build()
    print(len(r), "pairs", len({s["target"] for s in r}), "distinct targets")
