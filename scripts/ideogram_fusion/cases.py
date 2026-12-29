"""Held-out photo tasks. Targets are available to scoring, never to the generator."""

from copy import deepcopy
import json
from snapshot import DEFAULT
import muse

# Previously selected evaluation set. Use spot checks plus extra edit tasks.
IDS = {
    "cut": (0, "1_03_ref_cut", "1_05_target_cut", "1_15_ref"),
    "balcony": (1, "1_03_ref", "1_05_target", "1_15_ref"),
    "fire": (2, "5_25_ref", "5_27_target", "5_18_ref"),
    "plain": (3, "5_25_ref_cut", "5_27_target_cut", "5_18_ref"),
    "remove": (4, "5_25_ref", "5_27_target_cut", "5_18_ref"),
    "add": (5, "5_25_ref_cut", "5_27_target", "5_18_ref"),
    "street": (6, "5_27_ref", "5_28_target", "5_18_ref"),
    "tree": (7, "5_27_ref", "5_29_target", "5_18_ref"),
}


def item(t, d):
    return dict(type=t, desc=d)


def caption(
    summary, pose, look, scene, framing, light, keep="", second=False, remove=False
):
    change = [
        item("character_reference:character_move", pose),
        item("character_reference:character_modify", look),
        item("background_removal" if remove else "background_variation", scene),
        item("perspective_shift", framing),
    ]
    preserve = "Keep the woman from image 1 recognizable, with the same eye shape, brows, nose, lips, cheekbones and jawline."
    if second:
        preserve += (
            " Image 2 shows her face in detail. Use it only for her facial identity."
        )
    if keep:
        preserve += " " + keep
    return muse.normalize(
        dict(
            instruction_caption=dict(
                high_level_instruction=summary,
                content_change_instructions=change,
                content_that_stay_the_same=[
                    item("character_reference:character_same", preserve)
                ],
                style_change_instructions=[item("style_reference", light)],
                style_that_stay_the_same=[
                    item(
                        "style_reference",
                        "Keep a realistic photograph with natural skin texture.",
                    )
                ],
            )
        )
    )


def reviewed(name, old, second=False):
    if name in ("fire", "add", "plain", "remove"):
        gray = name in ("plain", "remove")
        doc = caption(
            "Seat the woman from image 1 on a chair with her legs crossed, holding a wineglass in one hand and touching her lips with the other."
            if gray
            else "Show the woman from image 1 sitting beside an outdoor fire pit at night, holding a wineglass and looking up at the camera.",
            "Cross her legs at the knee, boots extending toward the lower right. The hand on the viewer's left holds a single stemmed wineglass beside her waist. Two relaxed fingertips of the other hand lightly touch the corner of her mouth.",
            "Replace the mirror selfie outfit, phone and purse with a dark brown cropped top, open knit cardigan, fitted dark leggings and tall brown leather boots. Relax the pout into slightly parted lips. Tilt her head gently and look at the camera.",
            "Isolate her and the wineglass on uniform light gray, without furniture, shadows or any scene."
            if gray
            else "Place her on a chair with an ivory fleece seat beside a rustic wooden fire table. Flames glow behind her to the left, a lantern to the right. Replace the room entirely with an outdoor terrace at night.",
            "Shoot from above, looking down. Include her whole body, both feet and the boot tips with space below them.",
            "Use warm direct flash on the face and soft amber light from behind.",
            "Keep her long, loose highlighted brown hair.",
            second,
            gray,
        )
    elif name == "street":
        doc = caption(
            "Show the woman from image 1 walking toward the camera and laughing on a city street at night.",
            "Lean forward slightly as she walks. She holds a smartphone on the viewer's left and a white takeaway coffee cup on the viewer's right.",
            "Give her a broad open smile and a sideways glance. Dress her in a plush black coat over dark tights with black flats. Let her straight brown hair fall over both shoulders.",
            "Replace the entire fireside setting with a busy sidewalk under golden streetlamps, distant pedestrians and city lights.",
            "Capture a full-length vertical shot including both feet.",
            "Use direct flash against a much darker night background.",
            second=second,
        )
    elif name == "tree":
        doc = caption(
            "Take a waist-up portrait of the woman in image 1 standing in front of a lit Christmas tree with a white cup.",
            "Have her stand facing the camera, gaze directly at it with relaxed lips and cup both hands around a white mug at chest height.",
            "Dress her in a fluffy black winter coat. Give her one black leather glove, silver rings on the bare hand and smooth straight hair over her shoulders.",
            "Replace all furniture and fire with a Christmas tree bearing tiny warm lights and red ornaments.",
            "Move in for a close waist-up portrait. Place her face in the upper center.",
            "Use soft camera flash with a golden glow behind her.",
            second=second,
        )
    else:
        doc = deepcopy(old)
        if second:
            doc["instruction_caption"]["content_that_stay_the_same"][0]["desc"] += (
                " Image 2 is a close-up of the same woman. Use it only for her facial identity."
            )
    return muse.normalize(doc)


def cases(out=DEFAULT):
    rows = json.loads((out / "views.json").read_text())
    baseline = out.parent / "char1-r32-100/selected"
    samples = json.loads((baseline / "examples.json").read_text())
    tasks = {}
    from PIL import Image, ImageChops

    for name, (i, ref, target, anchor) in IDS.items():
        s = samples[i]
        for side, key in (("ref", ref), ("target", target)):
            row = rows[key]
            assert row["name"] == s[side] and row["side"] == side and row["reserved"]
            assert (
                ImageChops.difference(
                    Image.open(out / "data" / (row["pixels"] + ".png")).convert("RGB"),
                    Image.open(baseline / f"{i}-{side}.png").convert("RGB"),
                ).getbbox()
                is None
            )
        assert (
            rows[anchor]["side"] == "ref"
            and rows[anchor]["folder"] == rows[ref]["folder"]
        )
        tasks[name] = dict(
            name=name,
            ref=ref,
            target=target,
            anchor=anchor,
            seed=s["seed"],
            width=s["width"],
            height=s["height"],
            original=s["doc"],
            reviewed=reviewed(name, s["doc"]),
            two=reviewed(name, s["doc"], True),
        )
    return tasks


if __name__ == "__main__":
    tasks = cases()
    (DEFAULT / "cases.json").write_text(json.dumps(tasks, indent=2, ensure_ascii=False))
    print("Validated", len(tasks), "held-out requests against the archived images")
