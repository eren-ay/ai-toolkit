"""Body-part masks and color measurements on the actual edited pixels."""

import colorsys
import logging
import re
import tempfile
from itertools import pairwise
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

import analysis_cache
import sapiens_analysis
import subject

LOG = logging.getLogger(__name__)


def region(person, kind):
    p = person.points
    if not {11, 12, 23, 24} <= p.keys():
        return None
    shoulder = (p[11] + p[12]) / 2
    hip = (p[23] + p[24]) / 2
    torso = hip[1] - shoulder[1]
    if torso < 0.09:
        return None
    if kind == "pants":
        legs = [
            i
            for i in (25, 26)
            if i in p and i + 2 in p and p[i + 2][1] > p[i][1] > hip[1]
        ]
        if not legs:
            return None
        i = legs[0]
        center = 0.65 * p[i - 2] + 0.35 * p[i]
        x = [p[j][0] for j in (23, 24, 25, 26, 27, 28) if j in p]
        top = hip[1] - 0.48 * torso
        bottom = max(p[j + 2][1] for j in legs) - 0.06 * torso
    elif kind in ("top", "dress"):
        center = shoulder * 0.61 + hip * 0.39
        x = [p[j][0] for j in (11, 12, 23, 24)]
        top = shoulder[1] - 0.17 * torso
        bottom = (
            hip[1] - 0.1 * torso if kind == "top" else min(1.0, hip[1] + 0.92 * torso)
        )
    else:
        return None
    pad = torso * 0.37 / person.aspect
    return center, np.clip([min(x) - pad, top, max(x) + pad, bottom], 0, 1)


def describe(rgb):
    h, s, v = colorsys.rgb_to_hsv(*(rgb / 255.0))
    if v < 0.15:
        return "black"
    if s < 0.085:
        return "white" if v > 0.9 else "gray"
    names = (
        "red",
        "orange",
        "yellow",
        "green",
        "teal",
        "blue",
        "purple",
        "pink",
        "red",
    )
    name = names[int(np.searchsorted([15, 44, 73, 161, 190, 253, 290, 345], h * 360))]
    if name == "orange" and v < 0.7:
        name = "brown"
    return name + "-gray" if s < 0.26 else name


def measure(im, masks, point, box):
    """Reject masks leaking outside the requested region, trim edges and loose islands."""
    x, y = point
    l, t, r, b = box
    pixels = np.asarray(im)
    for prob in masks:
        if prob.shape != pixels.shape[:2] or prob[y, x] < 50:
            continue
        _, labels = cv2.connectedComponents((prob >= 50).astype("uint8"))
        area = labels == labels[y, x]
        if area[t:b, l:r].sum() < 0.87 * area.sum() or area.sum() < 0.055 * (r - l) * (
            b - t
        ):
            continue
        inside = np.zeros_like(area)
        inside[t:b, l:r] = area[t:b, l:r]
        inside = cv2.erode(inside.astype("uint8"), np.ones((5, 5), np.uint8)).astype(
            bool
        )
        if inside.sum() < 300:
            continue
        rgb = pixels[inside]
        # Summarize actual shadow, midtone and light pixels separately.
        lum = rgb @ np.array([0.299, 0.587, 0.114])
        cuts = np.percentile(lum, [15, 35, 65, 85])
        swatches = []
        for lo, hi in pairwise(cuts):
            subset = rgb[(lum >= lo) & (lum <= hi)]
            if not len(subset):
                subset = rgb
            swatches.append(np.median(subset, axis=0).round().astype(int))
        labels = [describe(s) for s in swatches]
        sample = Image.fromarray(
            np.where(inside[:, :, None], pixels, 128).astype("uint8")
        ).crop(tuple(box))
        return (
            sample,
            labels,
            ["#" + bytes(s.astype("uint8")).hex() for s in swatches],
            int(inside.sum()),
        )
    return None


def sample_stats(person, kind, query=None):
    bounds = region(person, kind)
    if bounds is None:
        return None
    center, box = bounds
    im = person.frame
    point = (center * im.size).round().astype(int).tolist()
    rect = (box * np.tile(im.size, 2)).round().astype(int).tolist()
    if not (rect[0] <= point[0] < rect[2] and rect[1] <= point[1] < rect[3]):
        return None
    if getattr(person, "mask", None) is not None:
        part = 13 if kind == "pants" else 23
        area = (person.mask == part).astype("uint8") * 100
        result = measure(im, [area], point, rect)
        return result[1:] if result is not None else None
    name = query or kind
    cache = analysis_cache.current
    key = analysis_cache.pixels(im) if cache.versions["sam"] else None
    tag = f"color:{name}:{point}:{rect}"
    hit = cache.read("sam", key, [tag])
    if tag in hit:
        return hit[tag]
    try:
        with tempfile.TemporaryDirectory(prefix="pair-color-") as tmp:
            source = Path(tmp) / "view.png"
            im.save(source)

            def read(count):
                for i in range(count):
                    with Image.open(Path(tmp) / f"{i}.png") as mask:
                        yield np.array(mask)

            count = subject.predict(source, [], tmp, query=name)
            result = measure(im, read(count), point, rect)
            # Retain measurements only, including valid inconclusive detections.
            stats = result[1:] if result is not None else None
            cache.write("sam", key, {tag: stats})
            if result is not None:
                logging.getLogger("uvicorn.error").info(
                    "SAM text query '%s' passed region checks", name
                )
                return stats
            logging.getLogger("uvicorn.error").info(
                "SAM text query '%s' inconclusive, skipping color", name
            )
            return None
    except (OSError, ValueError, RuntimeError, cv2.error):
        subject.stop()
        LOG.warning("SAM color check unavailable", exc_info=True)
        return None


# Accept only neutral object nouns. Never send a guessed color into segmentation.
ITEMS = {
    "jeans": "pants",
    "trousers": "pants",
    "pants": "pants",
    "dress": "dress",
    "shirt": "top",
    "jacket": "top",
    "top": "top",
}


def requested_item(tool, note, prompt):
    user = note.rpartition("User feedback takes priority over that suggestion. ")[-1]
    for name in ITEMS:
        if re.search(r"\b" + name + r"\b", user, re.IGNORECASE) and (
            name != "top"
            or re.search(r"shirt|garment|outfit|clothing|crop top", user, re.IGNORECASE)
        ):
            return name
    for name, region_name in ITEMS.items():
        if region_name == tool and re.search(
            r"\b" + name + r"\b", prompt, re.IGNORECASE
        ):
            return name
    if tool != "none":
        return tool
    # Prefer clothing in the requested result, skipping source descriptions.
    for match in re.finditer(
        r"\b(?:jeans|pants|trousers|jacket|shirt|dress)\b", prompt, re.IGNORECASE
    ):
        prefix = re.split(r"[.;]", prompt[: match.start()].lower())[-1]
        verbs = re.findall(
            r"\b(?:keep|same|preserv\w*|unchanged|retain|from|replace|wear|wearing|into|with|to|add|in|dressed)\b",
            prefix,
        )
        if verbs and verbs[-1] in {
            "wear",
            "wearing",
            "into",
            "with",
            "to",
            "add",
            "in",
            "dressed",
        }:
            return match.group().lower()
    return None


def verify(person, tool, note, prompt, phase):
    item = requested_item(tool, note, prompt)
    if not item:
        return None
    phase(f"{sapiens_analysis.LABEL} · Checking {item} color")
    sampled = sample_stats(person, ITEMS[item], item)
    if sampled is None:
        return None
    colors, swatches, count = sampled
    logging.getLogger("uvicorn.error").info(
        "Clothing color sample: %s %s %s pixels", item, swatches, count
    )
    if len(set(colors)) != 1:
        return None
    return colors[1], item


def refine_shade(doc, color, note):
    """Narrow a matching hue on an unambiguous target garment, never change its hue."""
    if not color:
        return
    shade, item = color
    user = note.rpartition("User feedback takes priority over that suggestion. ")[-1]
    if not shade.endswith("-gray") or re.search(
        r"\b(?:red|blue|yellow|purple|pink|green|brown|orange|teal|grey|gray|white|black|light|dark|keep|preserve)\b",
        user,
        re.IGNORECASE,
    ):
        return
    hue = shade.removesuffix("-gray")
    pattern = re.compile(
        r"\b(?:(?:light|dark|pale|muted)[ -])?"
        + re.escape(hue)
        + r"(?=(?: (?:high[- ](?:waisted|rise)|low[- ]rise|flared|denim|fitted|cropped|wide[- ]leg|slim|straight)){0,4} "
        + re.escape(item)
        + r"\b)",
        re.IGNORECASE,
    )
    caption = doc["instruction_caption"]

    def adjust(text):
        matches = list(pattern.finditer(text))
        if (
            len(matches) != 1
            or len(re.findall(r"\b" + item + r"\b", text, re.IGNORECASE)) != 1
        ):
            return text
        prefix = text[: matches[0].start()].lower()
        verbs = re.findall(
            r"\b(?:wearing|wear|in|from|into|with|to|replace|remove|keep|preserve|add|instead of)\b",
            prefix,
        )
        if not verbs or verbs[-1] not in {
            "wearing",
            "wear",
            "into",
            "with",
            "to",
            "add",
        }:
            return text
        return pattern.sub(shade, text)

    caption["high_level_instruction"] = adjust(caption["high_level_instruction"])
    for change in caption["content_change_instructions"]:
        if change["type"] == "character_reference:character_modify":
            change["desc"] = adjust(change["desc"])
