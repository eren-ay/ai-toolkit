"""Local LaMa previews. A short-lived worker releases its CUDA context after each request."""

import base64
import io
import os
import re
import subprocess
import sys
import tempfile
import uuid
from pathlib import Path
from typing import Literal

from fastapi import HTTPException
from PIL import Image, ImageOps
from pydantic import BaseModel, Field

MODEL = Path(
    os.getenv(
        "PAIR_LAMA_MODEL",
        "/ssd1/projects/manga-translator-rust/models/local/lama/lama-half-square-512.pt",
    )
)
ROOT = (
    Path(
        os.getenv(
            "PAIR_WORK",
            Path(__file__).resolve().parents[2] / "datasets/character-consistency",
        )
    )
    / "cleanup"
)


class Mask(BaseModel):
    name: str
    side: Literal["ref", "target"] | None = None
    from_original: bool = False
    updated: int = 0
    png: str = Field(max_length=16_000_000)


def asset(source, token, *, allow_preview=False):
    if not token:
        return source
    if not re.fullmatch("[0-9a-f]{32}", token):
        raise HTTPException(400, "Invalid preview.")
    path = ROOT / source.parent.name / source.name / (token + ".png")
    if allow_preview and not path.is_file():
        path = path.with_suffix(".preview.png")
    if not path.is_file():
        raise HTTPException(409, "Cleanup preview is missing. Try again.")
    return path


def keep(source, token):
    if token:
        path = asset(source, token, allow_preview=True)
        if path.name.endswith(".preview.png"):
            path.replace(path.with_name(token + ".png"))


def lama_device():
    configured = os.getenv("PAIR_LAMA_DEVICE")
    if configured:
        return configured
    import torch

    return "cuda:1" if torch.cuda.device_count() > 1 else "cuda:0"


def preview(item, source, existing, *, device):
    with Image.open(source) as image:
        size = ImageOps.exif_transpose(image).size
    try:
        with Image.open(
            io.BytesIO(base64.b64decode(item.png, validate=True)), formats=["PNG"]
        ) as mask:
            if mask.size != size or "A" not in mask.getbands():
                raise ValueError
            alpha = mask.getchannel("A").point(lambda p: 255 if p >= 32 else 0)
            if not alpha.getbbox() or not alpha.histogram()[0]:
                raise ValueError
    except (OSError, ValueError, Image.DecompressionBombError) as exc:
        raise HTTPException(
            400, "Paint a smaller area and leave some surrounding detail."
        ) from exc
    if not MODEL.is_file():
        raise HTTPException(503, "Local LaMa model missing.")
    token = uuid.uuid4().hex
    dest = ROOT / source.parent.name / source.name
    dest.mkdir(parents=True, exist_ok=True)
    # Keep only recent unapplied previews. Never evict an applied version.
    for old in sorted(
        dest.glob("*.preview.png"), key=lambda f: f.stat().st_mtime, reverse=True
    )[3:]:
        old.unlink(missing_ok=True)
    with tempfile.TemporaryDirectory(dir=dest) as tmp:
        temp = Path(tmp)
        alpha.save(temp / "mask.png")
        try:
            subprocess.run(
                [sys.executable, __file__, str(asset(source, existing)), tmp],
                env={**os.environ, "PAIR_LAMA_DEVICE": device},
                check=True,
                timeout=100,
            )
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as exc:
            raise HTTPException(
                503, "LaMa could not finish. Check free GPU memory and try again."
            ) from exc
        (temp / "result.png").replace(dest / (token + ".preview.png"))
    return {"clean": token}


def inpaint(source, folder):
    import numpy as np
    import torch
    from PIL import ImageFilter

    device = lama_device()
    with Image.open(source) as src:
        original = ImageOps.exif_transpose(src).convert("RGBA")
    mask = Image.open(folder / "mask.png").convert("L")
    # Center a square context window around the brush. Mirror padding avoids stretching.
    x, y, r, b = mask.getbbox()
    side = min(max(original.size), max(256, 2 * max(r - x, b - y)))
    left = max(0, min((x + r - side) // 2, original.width - side))
    top = max(0, min((y + b - side) // 2, original.height - side))
    area = (
        left,
        top,
        min(left + side, original.width),
        min(top + side, original.height),
    )
    region = original.crop(area).convert("RGB")
    cut = mask.crop(area)

    def square(im):
        a = np.asarray(im)
        pad = [(0, side - im.height), (0, side - im.width)] + [(0, 0)] * (a.ndim - 2)
        return Image.fromarray(np.pad(a, pad, mode="reflect"))

    rgb = square(region).resize((512, 512), Image.Resampling.LANCZOS)
    m = (
        square(cut)
        .resize((512, 512), Image.Resampling.BOX)
        .point(lambda p: 255 if p else 0)
        .filter(ImageFilter.MaxFilter(5))
    )

    def tensor(im):
        return torch.from_numpy(np.array(im)).to(device, torch.float16) / 255

    with torch.inference_mode():
        model = torch.jit.load(str(MODEL), map_location=device).eval()
        out = model(
            tensor(rgb).permute(2, 0, 1)[None].contiguous(), tensor(m)[None, None]
        )
        fill = Image.fromarray(
            (out[0].permute(1, 2, 0).float().clamp(0, 1) * 255)
            .round()
            .byte()
            .cpu()
            .numpy()
        )
    fill = fill.resize((side, side), Image.Resampling.LANCZOS).crop(
        (0, 0, *region.size)
    )
    result = original.convert("RGB")
    result.paste(fill, (left, top), cut)
    result.putalpha(original.getchannel("A"))
    result.save(folder / "result.png")


if __name__ == "__main__":
    inpaint(sys.argv[1], Path(sys.argv[2]))
