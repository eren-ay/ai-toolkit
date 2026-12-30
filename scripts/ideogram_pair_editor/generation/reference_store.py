"""Local-only references. The client never supplies a filesystem path."""

import hashlib
import io
import os
import re
import tempfile
import threading
from functools import lru_cache
from pathlib import Path

from PIL import Image, ImageOps

PLAY = Path(os.environ["PAIR_TEST_WORK"]).resolve()
UPLOADS = PLAY / "uploads"
CUTOUTS = PLAY / "cutouts"
CUTOUT_KEY = re.compile(r"c[0-9]+-[a-zA-Z0-9_]+-[0-9a-f]{24}")
cutout_lock = threading.Lock()
SOURCE = Path(os.environ.get("PAIR_SOURCE", "/hdd/dataset-syntetic-persons")) / "char-5"
EVAL = PLAY.parents[2] / "eval/evaluation_refs"
LIBRARY = {f"{i:03}": SOURCE / f"{i:03}.jpg" for i in range(1, 30)}
# Keep exactly the same inputs and paths as the original evaluation presets.
for key in ("004", "005", "008", "023", "026"):
    LIBRARY[key] = EVAL / f"{key}.jpg"
MAX_REFS = 8
LIMIT = 20 * 1024**2
upload_lock = threading.Lock()


def uploaded():
    files = sorted(
        UPLOADS.glob("[ueb]*.png"), key=lambda p: p.stat().st_mtime, reverse=True
    )
    return [p.stem for p in files if re.fullmatch("[ueb][0-9a-f]{24}", p.stem)]


def cutouts():
    """Read saved reference masks without changing Pair Studio selections."""
    import analysis_cache
    import cleanup
    import description_views
    import selection
    from fastapi import HTTPException

    root = SOURCE.parent.resolve()
    choices = description_views.get_choices(cleanup.ROOT.parent)
    views = {}
    for name, choice in sorted(choices.items()):
        if not choice["subjects"].get("ref") or choice["role"] == "skip":
            continue
        match = re.fullmatch(r"char-([0-9]+)/([^/.][^/]*)", name)
        path = root / name
        if not match or path.suffix.lower() not in (".jpg", ".jpeg", ".png", ".webp"):
            continue
        if not path.is_file() or path.resolve() != path:
            continue
        try:
            view = description_views.make(
                root,
                name,
                "ref",
                selection.view(choice, "ref", True),
                lambda asset: analysis_cache.revision(root / asset),
            )
        except (HTTPException, OSError):
            continue  # A stale mask must never fall back to the unmasked original.
        stem = re.sub(r"[^a-zA-Z0-9_]", "_", path.stem)[:32]
        views[f"c{match[1]}-{stem}-{view.revision[:24]}"] = view
    return views


def render_cutout(key):
    from fastapi import HTTPException

    view = cutouts().get(key)
    if view:
        try:
            return view.render()
        except (HTTPException, OSError) as exc:
            raise ValueError("Check this reference mask in Select images.") from exc
    raise ValueError("Cutout changed. Reopen Choose / upload and select it again.")


def snapshot(key):
    # Pin the pixels used by a job so Use settings survives later mask edits.
    path = CUTOUTS / (key + ".png")
    with cutout_lock:
        if not path.exists():
            im = render_cutout(key)
            CUTOUTS.mkdir(mode=0o700, exist_ok=True)
            save_png(im, path)
    return path


def photo(key):
    if isinstance(key, str):
        path = LIBRARY.get(key)
        if re.fullmatch("[ueb][0-9a-f]{24}", key):
            path = UPLOADS / (key + ".png")
        elif CUTOUT_KEY.fullmatch(key):
            path = snapshot(key)
        if path and path.is_file() and not path.is_symlink():
            return path
    raise ValueError("Unknown or missing reference. Select a different photo.")


def ordered(keys, *, edit=False):
    if not isinstance(keys, list) or not 1 <= len(keys) <= MAX_REFS:
        raise ValueError(f"Choose 1–{MAX_REFS} photos.")
    paths = [str(photo(key)) for key in keys]
    if not edit and any(key.startswith("e") for key in keys):
        raise ValueError(
            "Use Edit photo 1 for edit uploads, or upload a portrait in New scene."
        )
    # The same uploaded pixels can be saved under different roles.
    if len({k[1:] if k.startswith(("b", "u", "e")) else k for k in keys}) != len(paths):
        raise ValueError("Select each reference only once.")
    return paths


@lru_cache(maxsize=96)
def thumbnail(key):
    if CUTOUT_KEY.fullmatch(key) and not (CUTOUTS / (key + ".png")).is_file():
        with cutout_lock, render_cutout(key) as im:
            return preview(im)
    with Image.open(photo(key)) as im:
        return preview(im)


def preview(im):
    im.draft("RGB", (320, 320))
    im.thumbnail((360, 360), Image.Resampling.LANCZOS)
    out = io.BytesIO()
    ImageOps.exif_transpose(im).convert("RGB").save(out, "JPEG", quality=89)
    return out.getvalue()


def has_face(im):
    import cv2 as cv
    import numpy as np

    from scripts.ideogram_fusion.face import Detector

    arr = cv.cvtColor(np.asarray(im), cv.COLOR_RGB2BGR)
    factor = min(1, 1600 / max(im.size))
    if factor < 1:
        arr = cv.resize(arr, None, fx=factor, fy=factor, interpolation=cv.INTER_AREA)
    return (
        Detector(with_sface=False).detect(arr, ignore_weak_distractors=True) is not None
    )


def identity_refs(case):
    """Preserve the original order while leaving scenery out of face guidance."""
    excluded = set(case.get("backgrounds", ())) | set(case.get("faceless", ()))
    return [path for i, path in enumerate(case["refs"], 1) if i not in excluded]


@lru_cache(maxsize=96)
def cutout_has_face(path):
    with Image.open(path) as image:
        return has_face(image)


def save_png(im, target):
    with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as tmp:
        try:
            im.save(tmp, "PNG")
            tmp.flush()
            os.replace(tmp.name, target)
        finally:
            Path(tmp.name).unlink(missing_ok=True)


def upload(body, *, edit=False, background=False):
    with upload_lock:
        try:
            with Image.open(
                io.BytesIO(body), formats=["PNG", "JPEG", "WEBP"]
            ) as source:
                w, h = source.size
                if min(w, h) < 96 or w * h > 32_000_000 or max(w, h) > 5 * min(w, h):
                    raise ValueError(
                        "Use a photo at least 96 px per side, up to 32 MP and at most 5:1."
                    )
                if getattr(source, "is_animated", False):
                    raise ValueError("Use a still photo.")
                im = ImageOps.exif_transpose(source).convert("RGB")
        except (OSError, SyntaxError, Image.DecompressionBombError) as exc:
            raise ValueError("Upload a readable JPEG, PNG or WebP photo.") from exc
        im.thumbnail((4096, 4096), Image.Resampling.LANCZOS)
        im.info.clear()
        digest = hashlib.sha256(str(im.size).encode() + im.tobytes()).hexdigest()[:24]
        UPLOADS.mkdir(mode=0o700, exist_ok=True)
        if not edit and not background and not (UPLOADS / f"u{digest}.png").exists():
            background = not has_face(im)
        key = ("e" if edit else "b" if background else "u") + digest
        target = UPLOADS / (key + ".png")
        if not target.exists():
            save_png(im, target)
        return key
