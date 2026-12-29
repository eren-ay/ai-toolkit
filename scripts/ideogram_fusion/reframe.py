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
            if name in ("cut", "balcony"):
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
