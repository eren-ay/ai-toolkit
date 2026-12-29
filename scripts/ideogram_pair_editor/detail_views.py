"""Make matched close-ups from temporary SAM detections on the edited pair."""

import logging
import os
import re
import tempfile
from pathlib import Path

from PIL import Image, ImageOps

import analysis_cache
import subject

LOG = logging.getLogger("uvicorn.error")
CORE = ("person", "face", "hand", "arm", "clothing")
# User feedback can add a small number of text prompts. Never use predicted colors.
EXTRA = {
    "hair": r"hair|hairstyle|bangs",
    "shoes": r"shoes?|footwear|sneakers?|boots?|sandals?",
    "handbag": r"bags?|purses?|handbags?",
    "glasses": r"glasses|sunglasses|eyeglasses",
    "hat": r"hat|cap|beanie",
    "jacket": r"jacket|coat|blazer",
    "jeans": r"jeans|trousers|pants",
    "dress": r"dress|gown",
    "shirt": r"shirt|blouse|top",
    "necklace": r"necklace|pendant",
    "earrings": r"earrings?",
    "watch": r"wristwatch|watch",
}


def mentioned(key, note):
    return key in EXTRA and bool(
        re.search(
            r"\b(?:" + EXTRA[key] + r")\b",
            note.rpartition("User feedback takes priority over that suggestion. ")[-1],
            re.IGNORECASE,
        )
    )


def prompts(note, tool):
    extra = [name for name in EXTRA if mentioned(name, note)]
    if tool in ("pants", "dress", "top"):
        extra.append(tool)
    extra.extend(("hair", "shoes"))
    return (*CORE, *list(dict.fromkeys(extra))[:5])


def frame(source):
    if isinstance(source, Image.Image):
        image = source.convert("RGB")
    else:
        with Image.open(source) as im:
            image = ImageOps.exif_transpose(im).convert("RGB")
    image.thumbnail((1440, 1440))
    return image


def detect(image, queries):
    cache = analysis_cache.current
    key = analysis_cache.pixels(image) if cache.versions["sam"] else None
    hits = cache.read("sam", key, queries)
    missing = tuple(q for q in queries if q not in hits)
    if not missing:
        return hits
    with tempfile.TemporaryDirectory(prefix="pair-parts-") as tmp:
        source = Path(tmp) / "view.png"
        image.save(source)
        fresh = subject.locate(source, missing)
    if not all(isinstance(fresh.get(q), list) for q in missing):
        raise ValueError("Incomplete SAM detections")
    cache.write("sam", key, fresh)
    hits.update(fresh)
    return {q: hits[q] for q in queries}


def union(boxes):
    return tuple(fn(col) for fn, col in zip((min, min, max, max), zip(*boxes)))


def contains(box, x, y):
    l, t, r, b = box
    return l <= x < r and t <= y < b


def regions(image, hits, person=None):
    """Reject ambiguous subjects. Use the unmasked original for each close-up."""
    width, height = image.size
    people = hits.get("person", [])
    if len(people) != 1:
        return {}
    body = people[0]

    def inside(name):
        return [
            box
            for box in hits.get(name, [])
            if contains(body, (box[0] + box[2]) / 2, (box[1] + box[3]) / 2)
        ]

    faces = inside("face")
    if person:
        x, y = person.points[0]
        faces = [box for box in faces if contains(box, x * width, y * height)]
    if len(faces) != 1:
        return {}
    face = faces[0]
    scale = max(face[2] - face[0], face[3] - face[1])
    if scale < 18 or not person and len(hits["face"]) != 1:
        return {}

    def detail(boxes, pad):
        l, t, r, b = union(boxes)
        margin = round(pad * scale)
        crop = image.crop(
            (
                max(0, l - margin),
                max(0, t - margin),
                min(width, r + margin),
                min(height, b + margin),
            )
        )
        return ImageOps.contain(crop, (400, 400), Image.Resampling.LANCZOS)

    result = {"face": detail([face], 0.43)}
    hands = inside("hand")
    arms = inside("arm")
    # Including wrists even without a segmentation keeps occlusion visible.
    if person:
        for i in (15, 16):
            if i in person.points:
                x, y = person.points[i]
                arms.append((x * width, y * height, x * width + 1, y * height + 1))
    if hands or arms:
        result["hands"] = detail(hands + arms, 0.54)
    clothes = inside("clothing")
    if clothes:
        result["outfit"] = detail(clothes + inside("shoes"), 0.36)
    for noun in hits:
        if noun in CORE:
            continue
        boxes = hits[noun] if noun == "handbag" else inside(noun)
        if boxes:
            result[noun] = detail(boxes, 0.44)
    return result


def paired(sources, measured, note, tool, phase):
    if os.getenv("PAIR_SAM_GPU", "1") != "1":
        return {}
    images = (
        [p.frame for p in measured[:2]] if measured else [frame(s) for s in sources]
    )
    if any(min(im.size) < 256 for im in images):
        return {}
    phase("SAM 3.1 · Face, hands & outfit")
    queries = prompts(note, tool)
    rows = []
    for i, im in enumerate(images):
        try:
            hits = detect(im, queries)
        except (OSError, ValueError, KeyError):
            LOG.warning(
                "SAM detail check unavailable. Using the existing views.", exc_info=True
            )
            return {}
        views = regions(im, hits, measured[i] if measured else None)
        if not views:
            return {}
        rows.append(views)
        LOG.info(
            "SAM detail %s: %s",
            ("reference", "target")[i],
            {name: len(boxes) for name, boxes in hits.items()},
        )
    # A missing detection is never proof something is absent from the full image.
    return {key: (a, rows[1][key]) for key, a in rows[0].items() if key in rows[1]}
