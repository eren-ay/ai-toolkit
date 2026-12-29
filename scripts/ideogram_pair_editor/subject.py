"""Local point and rectangle segmentation with an idle-expiring worker."""

import atexit
import json
import os
import select
import subprocess
import tempfile
import threading
import uuid
from pathlib import Path
from typing import Literal

from fastapi import HTTPException
from PIL import Image, ImageOps
from pydantic import BaseModel, Field, StrictInt

import cleanup

ROOT = cleanup.ROOT.parent / "subjects"
PYTHON = os.getenv(
    "PAIR_SAM_PYTHON", "/ssd1/projects/manga-analyze-translate/sam3/.venv/bin/python"
)
_worker = None
worker_lock = threading.RLock()


class Prompt(BaseModel, extra="forbid"):
    name: str
    side: Literal["ref", "target"]
    updated: int = 0
    from_original: bool = False
    points: list[tuple[StrictInt, StrictInt, Literal[0, 1]]] = Field(
        default_factory=list, max_length=64
    )
    box: tuple[StrictInt, StrictInt, StrictInt, StrictInt] | None = None


def stop():
    with worker_lock:
        _stop()


def _stop():
    global _worker
    if _worker:
        if _worker.poll() is None:
            _worker.kill()
        _worker.wait()
        _worker.stdin.close()
        _worker.stdout.close()
        _worker = None


atexit.register(stop)


def predict(source, points, dest, box=None, *, query=None):
    # Manual masks and Muse color checks share a single request/response pipe.
    with worker_lock:
        return _predict(source, points, dest, box, query)


def locate(source, parts):
    """Query several nouns using the same image features and SAM worker."""
    with worker_lock:
        try:
            return _predict(source, [], None, None, None, parts)
        except (OSError, ValueError, KeyError):
            _stop()
            raise


class SamMemoryError(ValueError):
    """The model loader refused to start before allocating weights."""


def _predict(source, points, dest, box, query, parts=None):
    global _worker
    if _worker is None or _worker.poll() is not None:
        stop()
        _worker = subprocess.Popen(
            [PYTHON, "-B", str(Path(__file__).with_name("sam_worker.py"))],
            env={
                **os.environ,
                "CUDA_VISIBLE_DEVICES": os.getenv("PAIR_SAM_GPU", "1"),
                "OMP_NUM_THREADS": "3",
            },
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
        )
    request = {"source": str(source), "points": points, "dest": str(dest), "box": box}
    if parts:
        request["parts"] = parts
    if query:
        request["query"] = query
    _worker.stdin.write(json.dumps(request) + "\n")
    _worker.stdin.flush()
    if not select.select([_worker.stdout], [], [], 150)[0]:
        raise TimeoutError
    reply = json.loads(_worker.stdout.readline())
    if reply.get("error") == "memory":
        gpu = os.getenv("PAIR_SAM_GPU", "1")
        free = reply["free"] / 2**30
        total = reply["total"] / 2**30
        raise SamMemoryError(
            f"SAM 3.1 requires 7 GiB free to start on GPU {gpu}. Only {free:.1f} of {total:.1f} GiB is free. Close another GPU job or wait for it to finish."
        )
    if reply.get("error"):
        raise ValueError
    if parts:
        return reply["parts"]
    return reply["count"] if query else reply["scores"]


def preview(item, path, clean):
    with Image.open(path) as im:
        w, h = ImageOps.exif_transpose(im).size
    if item.box is not None:
        left, top, right, bottom = item.box
        if not (0 <= left < right <= w and 0 <= top < bottom <= h):
            raise HTTPException(400, "Draw a rectangle inside the image.")
    elif not any(label for _, _, label in item.points):
        raise HTTPException(400, "Draw a box or click inside the area first.")
    if any(not (0 <= x < w and 0 <= y < h) for x, y, _ in item.points):
        raise HTTPException(400, "Keep points inside the image.")
    dest = ROOT / path.parent.name / path.name
    dest.mkdir(exist_ok=True, parents=True)
    source = cleanup.asset(path, clean)
    with tempfile.TemporaryDirectory(dir=dest) as tmp:
        try:
            scores = predict(source, item.points, tmp, item.box)
        except SamMemoryError as exc:
            stop()
            raise HTTPException(503, str(exc)) from exc
        except (OSError, ValueError, subprocess.SubprocessError) as exc:
            stop()
            raise HTTPException(
                503,
                "SAM 3.1 stopped before returning masks. Retry the selection or check the Pair Studio service log.",
            ) from exc
        if not scores:
            raise HTTPException(
                422, "No selection found. Draw a tighter box or add an Include point."
            )
        for old in sorted(
            dest.glob("*.preview.png"), key=lambda p: p.stat().st_mtime, reverse=True
        )[9:]:
            old.unlink(missing_ok=True)
        tokens = []
        for i in range(len(scores)):
            token = uuid.uuid4().hex
            (Path(tmp) / f"{i}.png").replace(dest / (token + ".preview.png"))
            tokens.append(token)
    return {"masks": tokens, "scores": scores}


def asset(source, token, *, preview=False):
    import re

    if not re.fullmatch("[0-9a-f]{32}", token):
        raise HTTPException(400, "Invalid character selection.")
    path = ROOT / source.parent.name / source.name / (token + ".png")
    if preview and not path.exists():
        path = path.with_suffix(".preview.png")
    if not path.is_file():
        raise HTTPException(
            409, "Character selection expired. Select the character again."
        )
    return path


def mask(path, token, box=None, *, commit=False, threshold=50, preview=False):
    file = asset(path, token, preview=preview or commit)
    with Image.open(file) as im:
        alpha = im.convert("L")
        if "sam_iou" in im.info:
            alpha = alpha.point(lambda p: 255 if p >= threshold else 0)
        elif threshold != 50:
            raise HTTPException(400, "Select the area again to adjust an older mask.")
    if commit:
        with Image.open(path) as src:
            if ImageOps.exif_transpose(src).size != alpha.size:
                raise HTTPException(
                    409, "Image size changed. Redo character selection."
                )
    if box:
        alpha = alpha.crop(box)
    if not alpha.getbbox():
        raise HTTPException(
            400,
            "The crop excludes the character. Adjust the crop or remove the selection.",
        )
    if commit and file.name.endswith(".preview.png"):
        file.replace(file.with_name(token + ".png"))
    return alpha
