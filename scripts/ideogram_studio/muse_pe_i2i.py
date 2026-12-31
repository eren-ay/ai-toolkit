"""Use the local Muse service with Qwen's official edit rewriter instructions."""

import base64
import io
import json
import math
import os
import re
import subprocess
from pathlib import Path
from urllib.request import ProxyHandler, Request, build_opener

from fastapi import HTTPException
from PIL import Image

from scripts.ideogram_pair_editor import muse_server as server

DEFAULT_PROMPT = (
    Path(__file__).resolve().parents[3]
    / "vllm/qwen-image-2.1/upstream/prompt_rewrite/prompts/system_prompt_edit.txt"
)
TAG = re.compile(r"<image(\d+)>", re.IGNORECASE)
# The extra Muse slot is reserved for the private caption target.
TARGET_ORDINALS = (
    "second", "third", "fourth", "fifth", "sixth", "seventh", "eighth", "ninth",
    "tenth", "eleventh", "twelfth", "thirteenth", "fourteenth", "fifteenth",
    "sixteenth", "seventeenth",
)
MAX_REFS = server.MAX_IMAGES - 1
SLOT = re.compile(r"(?<![\w@])(?:@(?:image[ \t]*)?|(?:image|picture)[ \t]+)(\d+)(?!\w)", re.IGNORECASE)
TARGET = re.compile(
    r"\b(?:target|ground[ -]truth|last|final|private|hidden)\s+"
    r"(?:image|photo(?:graph)?|picture|reference)\b", re.IGNORECASE
)


def validate_tags(text, count):
    for number in TAG.findall(text):
        if not 1 <= int(number) <= count:
            raise ValueError(f"Image {number} is unavailable. Check your references.")


def instruction_for(count, prompt, training):
    if not 1 <= count <= MAX_REFS:
        raise ValueError(f"Muse needs 1–{MAX_REFS} references for this task.")
    if not training:
        if not prompt.strip():
            raise ValueError("Describe the edit first.")
        text = SLOT.sub(r"<image\1>", prompt.strip())
        validate_tags(text, count)
        return text

    refs = [f"<image{i + 1}>" for i in range(count)]
    labels = " and ".join([", ".join(refs[:-1]), refs[-1]]) if count > 1 else refs[0]
    ordinal = TARGET_ORDINALS[count - 1]
    return (
        f"Write the edit instruction that would let someone recreate the {ordinal} photograph "
        f"given only {labels} as references for the same person. Describe the required scene, "
        "pose, clothing, camera, expression and lighting explicitly. "
        f"The {ordinal} photograph is a private target for your analysis. "
        "Do not mention it, refer to its number or ask to copy it. Write in English."
    )


def image_part(image, pixel_budget):
    w, h = image.size
    scale = math.sqrt(pixel_budget / (w * h))
    if scale < 1:
        image = image.resize((max(1, int(w * scale)), max(1, int(h * scale))), Image.Resampling.LANCZOS)
    data = io.BytesIO()
    image.save(data, format="PNG", compress_level=2)
    uri = "data:image/png;base64," + base64.b64encode(data.getvalue()).decode("ascii")
    return {"type": "image_url", "image_url": {"url": uri}}


def validate_caption(text, count, training):
    validate_tags(text, count)
    if training:
        ordinal = TARGET_ORDINALS[count - 1]
        mention = re.search(
            rf"\b(?:{ordinal}|{count + 1}(?:nd|rd|th))\s+(?:image|photo(?:graph)?|picture|reference)\b"
            rf"|\b(?:image|photo(?:graph)?|picture|reference)\s*#?\s*{count + 1}\b",
            text, re.IGNORECASE,
        )
        if (TARGET.search(text) or mention or "reference target" in text.lower()
                or any(int(n) > count for n in SLOT.findall(text))):
            raise ValueError("Muse mentioned the private target. Retry before using this caption.")


def parse_reply(response, count, training):
    try:
        choice = response["choices"][0]
        if choice["finish_reason"] != "stop":
            raise ValueError("Muse did not finish. Shorten your request and retry.")
        content = choice["message"]["content"].strip()
        if content.startswith("```json") and content.endswith("```"):
            content = content[7:-3].strip()
        result = json.loads(content)
        fields = ("rewritten_prompt", "wh_ratio", "ratio_follow")
        doc = {key: result[key].strip() for key in fields}
    except (KeyError, TypeError, IndexError, AttributeError, json.JSONDecodeError) as exc:
        raise ValueError("Muse returned invalid PE-I2I JSON. Please retry.") from exc

    text, ratio, follow = (doc[key] for key in fields)
    if not text or bool(ratio) == bool(follow) or (
        ratio and not re.fullmatch(r"[1-9]\d*:[1-9]\d*", ratio)
    ) or (follow and not TAG.fullmatch(follow)):
        raise ValueError("Muse returned an incomplete instruction or invalid ratio. Please retry.")
    validate_caption(text, count, training)
    validate_tags(follow, count)
    return doc


def payload_for(prompt, images, seed, *, target=None, emphasis=""):
    """Build one independent request. GPU ownership belongs to the caller."""
    instruction = instruction_for(len(images), prompt, target is not None)
    path = Path(os.environ.get("QWEN_PE_I2I_PROMPT", DEFAULT_PROMPT))
    try:
        system = path.read_text(encoding="utf-8").strip()
    except OSError as exc:
        raise ValueError("Set QWEN_PE_I2I_PROMPT to Qwen's system_prompt_edit.txt.") from exc
    if not system:
        raise ValueError("Qwen's PE-I2I system prompt is empty.")
    if emphasis:
        instruction += " " + emphasis
    # Muse uses about one token per 28×28 pixels. Keep the 1 MP per-image
    # ceiling and share 12 MP across large sets to leave room for the system
    # prompt, user instruction and 8K completion within the 32K context.
    views = [*images, target] if target is not None else images
    budget = min(1024**2, 12 * 1024**2 // len(views))
    content = [image_part(image, budget) for image in views]
    content.append({"type": "text", "text": instruction})
    return {
        "model": server.MODEL,
        "messages": [{"role": "system", "content": system}, {"role": "user", "content": content}],
        "seed": seed or 0, "temperature": 1.0, "top_k": 20, "top_p": 0.95,
        "presence_penalty": 0.0, "max_tokens": 8192,
        "chat_template_kwargs": {"reasoning_effort": "medium"},
    }


def complete(payload, count, training):
    request = Request(server.MUSE + "/v1/chat/completions", data=json.dumps(payload).encode(),
                      headers={"Content-Type": "application/json"})
    with build_opener(ProxyHandler({})).open(request, timeout=600) as response:
        raw = json.load(response)
    return parse_reply(raw, count, training), raw.get("usage", {})


def rewrite(prompt, images, seed, prepare_gpu, progress, *, target=None):
    progress(0.04, desc="Preparing Muse inputs")
    payload = payload_for(prompt, images, seed, target=target)

    def release():
        progress(0.10, desc="Freeing GPU memory for Muse")
        prepare_gpu()
        progress(0.23, desc="Loading Muse on GPU 0")

    try:
        with server.render_lock():
            if not server.running():
                server.start_muse(prepare_gpu=release)
            else:
                progress(0.23, desc="Waiting for Muse to be ready")
                server.wait_for_muse()
            if not server.idle():
                raise ValueError("Muse is busy. Wait for the current request to finish.")
            progress(0.36, desc="Muse · writing training caption" if target is not None
                     else "Muse · rewriting the edit with PE-I2I")
            return complete(payload, len(images), target is not None)[0]
    except HTTPException as exc:
        raise ValueError(exc.detail) from exc
    except (OSError, subprocess.SubprocessError, json.JSONDecodeError) as exc:
        raise ValueError("Muse request failed. Check the local Muse service and retry.") from exc
