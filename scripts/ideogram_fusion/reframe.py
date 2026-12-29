"""A separately labeled prompt-only crop correction for the sample set."""

from copy import deepcopy
import json
from snapshot import DEFAULT
import muse


def wide(tasks):
    docs = {}
    for name, c in tasks.items():
        docs[name] = {}
        for key in ["reviewed", "two"]:
            doc = deepcopy(c[key])
            cap = doc["instruction_caption"]
            if name in ("fire", "add", "plain", "remove"):
                cutout = name in ("plain", "remove")
                setting = (
                    "against flat light gray"
                    if cutout
                    else "beside an outdoor fire table at night"
                )
                cap["high_level_instruction"] = (
                    f"Take a wide, full-length photograph of the same woman from image 1 seated {setting}. Fit her entirely inside the photograph, from the top of her hair to both boot tips."
                )
                changes = cap["content_change_instructions"]
                changes[0]["desc"] = (
                    "Seat her on the left, legs crossed at the knee. Both feet point down and to the right, clear of the edges. The hand on the viewer's left holds a wineglass by the waist. Rest the opposite fingertips lightly against the lips."
                )
                changes[1]["desc"] = (
                    "Remove her phone and bag. Dress her in a chocolate brown cropped top and open knit cardigan, brown leggings and tall brown boots. Tilt her head as she looks up into the lens with parted lips."
                )
                changes[3]["desc"] = (
                    "Move the camera high above her and step back. Tilt the lens down at 40 degrees. Center the whole seated figure, leaving a broad margin on all four sides."
                )
                if not cutout:
                    changes[2]["desc"] = (
                        "Replace the room with a dark outdoor patio. She sits on a white fleece chair. A long wood table with flames and a glowing lantern fills the upper background. The lower third shows stone paving around her feet."
                    )
                cap["content_that_stay_the_same"][0]["desc"] += (
                    " Preserve her eye color and natural expression lines."
                )
            elif name in ("cut", "balcony"):
                cap["content_that_stay_the_same"][0]["desc"] += (
                    " Preserve the exact eye shape, brows, nose, lips and chin. Her face is clearly visible, with sharp eyes."
                )
                cap["content_change_instructions"][0]["desc"] = (
                    "Raise the hand on the viewer's right beside her hair and rest the opposite hand on her upper thigh. Tilt her head to the right of the image, eyes looking to that same side, lips slightly apart."
                )
            docs[name][key] = muse.normalize(doc)
    return docs


if __name__ == "__main__":
    doc = wide(json.loads((DEFAULT / "cases.json").read_text()))
    (DEFAULT / "wide.json").write_text(json.dumps(doc, indent=2))
