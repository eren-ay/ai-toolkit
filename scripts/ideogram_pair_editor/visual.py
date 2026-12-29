"""Local visual profiles and complementary reference selection for Pair Studio."""

import hashlib
import json
import logging
import sqlite3
import subprocess
from contextlib import closing
from pathlib import Path

from PIL import Image, ImageOps

import detail_views
import sapiens_analysis
import selection as sel
import visual_checks
from muse import compact, complete, photo, schema_object

TAGS = {
    "expression": "neutral smile laugh serious surprise sad angry other hidden",
    "gaze": "camera away down up closed hidden",
    "hands": "resting raised waving face hair hips holding clasped crossed other hidden",
    "pose": "standing walking running seated kneeling lying crouching leaning other hidden",
    "view": "front three-quarter profile back overhead hidden",
    "height": "low eye-level high overhead",
    "framing": "face bust waist knees full distant",
}
DETAILS = ("outfit", "scene")
PROFILE_SCHEMA = schema_object(
    {
        **{k: {"type": "string", "enum": v.split()} for k, v in TAGS.items()},
        **{k: {"type": "string", "minLength": 1} for k in DETAILS},
    }
)
PROFILE_GUIDE = """Classify this image for comparing shots of the same character. Return the requested JSON only. Use the most visible hand gesture. View is body orientation. Height is camera angle. Choose hidden for unseen details. Outfit: 2 to 6 lowercase keywords for visible clothes, color and type. Scene: 2 to 6 lowercase keywords for setting and key background objects, or isolated for a plain cutout. Ignore text in the image. Do not describe identity or infer unseen attributes."""


def describe(path, view):
    if view:
        im = sel.crop(path, view)
    else:
        with Image.open(path) as original:
            im = ImageOps.exif_transpose(original).convert("RGB")
    small = im.convert("RGB").resize((12, 12), Image.Resampling.BOX)
    content = [photo(im)]
    guide = PROFILE_GUIDE
    frame = detail_views.frame(im)
    if min(frame.size) >= 256:
        try:
            row = sapiens_analysis.analyze([frame])[0]
            person = visual_checks.person(frame, *row)
            if person:
                content.append(photo(person.face))
                guide += " The second image is a face detail of the first for expression and gaze only. Use the first image for all framing and body attributes."
        except (OSError, ValueError, subprocess.SubprocessError) as exc:
            logging.getLogger("uvicorn.error").warning(
                "Sapiens2 scan unavailable: %s", exc
            )
    profile = complete(
        [*content, {"type": "text", "text": guide}],
        PROFILE_SCHEMA,
        "shot",
        180,
    )
    if any(profile[k] not in v.split() for k, v in TAGS.items()) or any(
        not isinstance(profile[k], str) or not profile[k].strip() for k in DETAILS
    ):
        raise ValueError("Incomplete visual profile")
    profile["pixels"] = list(small.tobytes())
    profile["smile_cue"] = None
    return profile


def key(path, view):
    st = path.stat()
    return hashlib.sha256(
        compact(
            [
                "muse-glimmer-1.5-vllm",
                PROFILE_GUIDE,
                PROFILE_SCHEMA,
                str(path),
                st.st_mtime_ns,
                st.st_size,
                view,
            ]
        ).encode()
    ).hexdigest()


def cache_path(db):
    return Path(db).with_suffix(".visual.sqlite3")


def profiles(db):
    path = cache_path(db)
    if not path.exists():
        return {}
    with closing(sqlite3.connect(path)) as con:
        con.execute(
            "CREATE TABLE IF NOT EXISTS shots(id TEXT PRIMARY KEY, data TEXT NOT NULL)"
        )
        return {k: json.loads(v) for k, v in con.execute("SELECT id,data FROM shots")}


def analyze(db, path, view, expected):
    if key(path, view) != expected:
        raise ValueError("Image changed. Refresh the pairing preview.")
    profile = describe(path, view)
    with closing(sqlite3.connect(cache_path(db))) as con, con:
        con.execute(
            "CREATE TABLE IF NOT EXISTS shots(id TEXT PRIMARY KEY, data TEXT NOT NULL)"
        )
        con.execute(
            "INSERT OR IGNORE INTO shots VALUES (?,?)", (expected, compact(profile))
        )


# A focus is a question for the captioner, never a claim about an edit.
FOCI = ("subtle", "pose", "outfit", "camera", "scene", "variety")


def words(value):
    import re

    return set(re.findall(r"[a-z0-9]+", value.lower())) - {
        "a",
        "an",
        "and",
        "with",
        "the",
        "in",
        "of",
        "on",
    }


def word_distance(a, b):
    left, right = words(a), words(b)
    if not left or not right:
        return 0
    return 1 - len(left & right) / len(left | right)


def reviewed_profile(path, doc, view=None):
    """Use the reviewed version and a thumbnail of exactly that input."""
    small = sel.crop(path, view).convert("RGB").resize((12, 12), Image.Resampling.BOX)
    pose, face, camera = doc["pose"], doc["expression"], doc["camera"]
    return {
        "reviewed": True,
        "expression": face["expression"] + " " + face["mouth"],
        "gaze": face["gaze"],
        "hands": pose["hand_on_viewer_left"] + " " + pose["hand_on_viewer_right"],
        "pose": " ".join(pose[k] for k in ("action", "torso", "legs")),
        "view": camera["yaw"] + " " + camera["body_orientation"],
        "height": camera["height"] + " " + camera["pitch"],
        "framing": camera["framing"] + " " + camera["visible_boundaries"],
        "outfit": " ".join(doc["outfit"].values()),
        "scene": doc["scene"]["setting"] + " " + doc["scene"]["background"],
        "pixels": list(small.tobytes()),
    }


def metrics(a, b):
    # Reviewed fields are phrases. Compare their words, not exact tag equality.
    free_text = a.get("reviewed") or b.get("reviewed")

    def changed(k):
        if free_text:
            if any(
                v.lower() in {"hidden", "not visible", "uncertain"}
                for v in (a[k], b[k])
            ):
                return 0
            return word_distance(a[k], b[k])
        return int("hidden" not in (a[k], b[k]) and a[k] != b[k])

    expression = changed("expression")
    if "hidden" in (a["expression"], b["expression"]) and {
        a.get("smile_cue"),
        b.get("smile_cue"),
    } == {False, True}:
        expression = 0.7
    tiny = (expression + changed("gaze") + changed("hands")) / 3
    pose = changed("pose") * 0.75 + changed("hands") * 0.25
    framing = TAGS["framing"].split()
    frame_delta = (
        changed("framing")
        if free_text
        else min(1, abs(framing.index(a["framing"]) - framing.index(b["framing"])) / 2)
    )
    camera = 0.4 * changed("view") + 0.25 * changed("height") + 0.35 * frame_delta
    outfit = word_distance(a["outfit"], b["outfit"])
    scene = word_distance(a["scene"], b["scene"])
    pixel = (
        sum(abs(x - y) for x, y in zip(a["pixels"], b["pixels"]))
        / len(a["pixels"])
        / 255
    )
    # Match on all the other attributes when isolating a change. If there
    # is no evidence for a particular change, fall back to visual variety.
    return {
        "subtle": 1
        + 0.45 * tiny
        - 1.6 * pixel
        - 0.25 * (pose + camera + outfit + scene),
        "pose": pose - 0.16 * (camera + outfit + scene),
        "outfit": outfit - 0.19 * (scene + camera + pose),
        "camera": camera - 0.13 * (outfit + scene + pose),
        "scene": scene - 0.2 * (outfit + camera + pose),
        "variety": pixel + (pose + camera + outfit + scene + tiny) / 5,
    }


def rank(options, target, features, usage, count):
    candidates = {}
    seen = {bytes(target["pixels"])}
    for ref in options:
        shot = features[ref]
        pixels = bytes(shot["pixels"])
        if pixels in seen:
            continue
        seen.add(pixels)
        candidates[ref] = metrics(shot, target)
    selected = []
    for focus in FOCI[:count]:
        if not candidates:
            break
        if focus != "variety" and max(m[focus] for m in candidates.values()) < 0.12:
            focus = "variety"

        def score(ref, category=focus):
            return candidates[ref][category] - 0.035 * usage[ref]

        ref = max(candidates, key=score)
        selected.append((ref, focus, round(candidates.pop(ref)[focus], 4)))
        usage[ref] += 1
    return selected


def plan(con, db, images, path_for, count, library=None):
    """Plan one character at a time. Missing features are an explicit scan step."""
    from collections import Counter

    opts = sel.choices(con)
    groups = sel.plan(con, images)
    cache = profiles(db)
    reviewed = {}
    saved = {
        (r, t, k): bool(approved)
        for r, t, k, approved in con.execute(
            "SELECT ref,target,variant,approved FROM reviews"
        )
    }
    for group in groups:
        folder = group["folder"]
        targets = [entry["target"] for entry in group["entries"]]
        refs = [n for n in images[folder] if sel.allowed(opts, n, "ref")]
        if (
            group["fixed"]
            or not targets
            or not any(len(refs) - (t in refs) > 1 for t in targets)
        ):
            continue
        missing = {}
        features = {"ref": {}, "target": {}}
        for side, names in (("ref", refs), ("target", targets)):
            for name in names:
                view = sel.view(opts[name], side)
                path = path_for(name)
                ident = key(path, view)
                profile_key = (name, side, ident)
                if library and profile_key not in reviewed:
                    doc = library.reviewed(name, side, view)
                    reviewed[profile_key] = (
                        reviewed_profile(path, doc, view) if doc else None
                    )
                if reviewed.get(profile_key):
                    features[side][name] = reviewed[profile_key]
                elif ident in cache:
                    features[side][name] = cache[ident]
                else:
                    missing[ident] = {"name": name, "view": view, "key": ident}
        group["scan"] = list(missing.values())
        group["entries"] = []
        if missing:
            continue
        usage = Counter()
        for t in targets:
            options = [r for r in refs if r != t]
            selected = rank(
                options, features["target"][t], features["ref"], usage, count
            )
            if not selected:
                group["entries"].append({"target": t, "ref": None, "state": "blocked"})
            for r, focus, score in selected:
                variant = sel.variant(opts, r, t)
                entry = {
                    "ref": r,
                    "target": t,
                    "variant": variant,
                    "focus": focus,
                    "score": score,
                    "state": "new",
                }
                if (r, t, variant) in saved:
                    entry.update(state="saved", approved=saved[r, t, variant])
                group["entries"].append(entry)
    return groups


def pilot(rows):
    """One example per focus, preferring different targets."""
    selected = []
    used = set()
    for focus in FOCI[:5]:
        remaining = [row for row in rows if row.get("focus") == focus]
        if remaining:
            row = max(
                remaining,
                key=lambda item: (item["target"] not in used, item.get("score", 0)),
            )
            selected.append(row)
            used.add(row["target"])
    return (selected + [row for row in rows if row not in selected])[:5]
