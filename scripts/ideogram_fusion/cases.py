"""Held-out photo tasks. Targets are available to scoring, never to the generator."""

from copy import deepcopy
import json
from snapshot import DEFAULT
import muse

# Previously selected evaluation set. Use spot checks plus extra edit tasks.
IDS = {
    "cut": (0, "1_03_ref_cut", "1_05_target_cut", "1_15_ref"),
    "balcony": (1, "1_03_ref", "1_05_target", "1_15_ref"),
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
