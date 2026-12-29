"""Prepare a single Muse observation per target. Never enqueue or change user drafts."""

import json
from concurrent.futures import ThreadPoolExecutor
import time
import urllib.request
from PIL import Image
from snapshot import DEFAULT, PRIMARY, read_choices, C
import muse, app

# Frozen design. Numbers are pairs of source and destination roles from views.json.
TARGETS = {
    1: [
        0,
        1,
        6,
        8,
        9,
        12,
        13,
        21,
        22,
        23,
        24,
        25,
        26,
        27,
        28,
        31,
        33,
        35,
        36,
        38,
        39,
        40,
        41,
        42,
    ],
    5: [2, 3, 5, 7, 9, 10, 11, 12, 13, 32, 33, 35],
}
GALLERY = {1: [20, 37, 44], 5: [1, 6, 15, 34]}
RESERVED = {
    1: [3, 4, 5, 15, 19, 20, 37, 44],
    5: [1, 6, 15, 17, 18, 19, 20, 21, 24, 25, 26, 27, 28, 29, 30, 31, 34],
}


def names():
    for ident, indices in TARGETS.items():
        if set(RESERVED[ident]).intersection(indices):
            raise ValueError("Training/gallery overlap")
        for idx in indices:
            yield f"{ident}_{idx:02}_target"


def describe(out=DEFAULT):
    dest = out / "observations"
    dest.mkdir(exist_ok=True)
    views = json.loads((out / "views.json").read_text())
    regions = json.loads((out / "regions.json").read_text())
    keys = [k for k in names() if not (dest / f"{k}.json").exists()]
    if not keys:
        return
    choices, _ = read_choices(C)
    for k in keys:
        v = views[k]
        if (
            v["name"] in PRIMARY
            or v["side"] != "target"
            or choices[v["name"]]["role"] not in ("target", "both")
        ):
            raise ValueError(f"Invalid training view {k}")

    def worker(k):
        v = views[k]
        im = Image.open(out / "data" / (v["pixels"] + ".png")).convert("RGB")
        face = regions[v["pixels"]]["face"]
        photos = [muse.photo(im)]
        if face:
            l, t, r, b = face
            margin = max(r - l, b - t) // 3
            photos.append(
                muse.photo(
                    im.crop(
                        (
                            max(0, l - margin),
                            max(0, t - margin),
                            min(im.width, r + margin),
                            min(im.height, b + margin),
                        )
                    )
                )
            )
        prompt = """Use this photograph as the desired result of an edit. Any second view is only a close-up to help read expression. Describe the FIRST full view as short instructions to reproduce it. Address only visible details. Use viewer's left or right. No inferred or invisible details. Do not describe the woman's identity, demographics or body shape. Return these five fields. summary: Start 'Show the woman from image 1' with pose, setting and outfit in 20 words. pose: Tell how to position body, head and each visible hand, eye gaze and expression in at most 34 words. outfit: Give clothing color, style, visible accessories and hairstyle in under 28 words. scene: Identify setting, key background objects and perspective, under 22 words. shot: Specify full image crop from visible top to bottom, angle, viewpoint and lighting in under 22 words. Use imperative sentences, do not refer to the close-up."""
        fields = ["summary", "pose", "outfit", "scene", "shot"]
        ans = muse.complete(
            [*photos, dict(type="text", text=prompt)],
            muse.schema_object({x: muse.STRING for x in fields}),
            "target_description",
            465,
        )
        if not all(isinstance(ans[x], str) and ans[x].strip() for x in fields):
            raise ValueError(k)
        (dest / f"{k}.json").write_text(json.dumps(ans, indent=2, ensure_ascii=False))
        print(time.strftime("%H:%M:%S"), k, ans["summary"], flush=True)

    def safe(k):
        try:
            worker(k)
        except Exception as e:
            print("failed", k, repr(e), flush=True)

    with urllib.request.urlopen("http://127.0.0.1:8676/batch/status") as res:
        status = json.load(res)
    if status["running"] or status["stage"]:
        raise RuntimeError("Pair Studio busy")
    was_running = app.running()
    app.wake()
    try:
        with ThreadPoolExecutor(max_workers=3) as pool:
            list(pool.map(safe, keys))
    finally:
        if not was_running:
            req = urllib.request.Request(
                "http://127.0.0.1:8676/unload",
                b"{}",
                headers={"x-pair-editor": "1", "Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req, timeout=30) as res:
                print(json.load(res))
    missing = [k for k in keys if not (dest / f"{k}.json").exists()]
    if missing:
        raise ValueError(missing)


if __name__ == "__main__":
    describe()
