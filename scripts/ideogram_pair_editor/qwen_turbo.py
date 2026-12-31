"""Qwen Image 2.1 Turbo on Image Studio's loopback ComfyUI worker."""

import hashlib
import json
import math
import time
from io import BytesIO

import requests
from PIL import Image, ImageOps

from qwen_pairs import read_rgb, require, save_json

URL = "http://127.0.0.1:8190"
MODEL = "qwen-image-2.1-turbo-fp8.safetensors"
# The released eight-step Turbo schedule, including the terminal zero.
SIGMAS = "1.0, 0.978453, 0.95418, 0.926626, 0.89508, 0.845148, 0.704534, 0.414568, 0"


def api(path, **kwargs):
    method = "POST" if "json" in kwargs or "files" in kwargs else "GET"
    response = requests.request(method, URL + path, timeout=(4, 60), **kwargs)
    response.raise_for_status()
    return response


def reference(path, size=None):
    """Match Image Studio's 1 MP reference grid and padding, including portrait crops."""
    im = read_rgb(path)
    if size is None:
        scale = min(1, 1024 / math.sqrt(im.width * im.height))
        size = tuple(max(32, int(v * scale / 32) * 32) for v in im.size)
    if abs((im.width / im.height) / (size[0] / size[1]) - 1) > 0.04:
        im = ImageOps.pad(im, size, method=Image.Resampling.LANCZOS, color="white")
    elif im.size != size:
        im = im.resize(size, Image.Resampling.LANCZOS)
    png = BytesIO()
    im.save(png, format="PNG", compress_level=2)
    return png.getvalue()


def upload(data):
    name = "ref-" + hashlib.sha256(data).hexdigest() + ".png"
    result = api(
        "/upload/image",
        data={"type": "temp", "subfolder": "studio"},
        files={"image": (name, data, "image/png")},
    ).json()
    require(result["name"] == name, "Unexpected reference upload name.")
    return f"studio/{name} [temp]"


def node(kind, **inputs):
    return {"class_type": kind, "inputs": inputs}


def graph(prompt, refs, size, seed):
    require(len(refs) in (2, 3), "Expected two or three references.")
    links = {f"images.image_{i}": [f"ref{i}", 0] for i in range(1, len(refs) + 1)}
    return {
        "model": node("UNETLoader", unet_name=MODEL, weight_dtype="default"),
        "clip": node(
            "CLIPLoader",
            clip_name="qwen3vl_8b_int8_convrot.safetensors",
            type="qwen_image",
            device="default",
        ),
        "vae": node("VAELoader", vae_name="qwen_image_2.1_vae_bf16.safetensors"),
        **{f"ref{i}": node("LoadImage", image=ref) for i, ref in enumerate(refs, 1)},
        "cond": node(
            "TextEncodeQwenImage21",
            clip=["clip", 0],
            vae=["vae", 0],
            prompt=prompt,
            negative_prompt="",
            resolution=0,
            **links,
        ),
        "cache": node(
            "QwenImage21Cache", model=["model", 0], device="auto", dtype="default"
        ),
        "canvas": node("EmptyLatentImage", width=size[0], height=size[1], batch_size=1),
        "noise": node("RandomNoise", noise_seed=seed),
        "sigmas": node("ManualSigmas", sigmas=SIGMAS),
        "guider": node(
            "CFGGuider",
            model=["cache", 0],
            positive=["cond", 0],
            negative=["cond", 1],
            cfg=1.0,
        ),
        "sampler": node("KSamplerSelect", sampler_name="euler"),
        "sample": node(
            "SamplerCustomAdvanced",
            noise=["noise", 0],
            guider=["guider", 0],
            sampler=["sampler", 0],
            sigmas=["sigmas", 0],
            latent_image=["canvas", 0],
        ),
        "decode": node("VAEDecode", samples=["sample", 0], vae=["vae", 0]),
        "save": node(
            "SaveImage",
            filename_prefix="Qwen21/BlindReview/candidate",
            images=["decode", 0],
        ),
    }


def render(prompt, refs, size, seed, dest):
    workflow = graph(prompt, refs, size, seed)
    # The worker may have finished while the editor was offline. The caller
    # checks that the queue is idle before resuming, so missing history here
    # means the worker lost the job (for example after a restart).
    receipt = dest.with_suffix(".pending.json")
    result = None
    if receipt.exists():
        job = json.loads(receipt.read_text())["id"]
        result = api("/history/" + job).json().get(job)
    if result is None:
        job = api("/prompt", json={"prompt": workflow}).json()["prompt_id"]
        save_json(receipt, {"id": job})
        for _ in range(1800):
            result = api("/history/" + job).json().get(job)
            if result is not None:
                break
            time.sleep(0.25)
        else:
            raise TimeoutError(job)
    if not result["status"]["completed"]:
        receipt.unlink(missing_ok=True)
    require(
        result["status"]["completed"], f"Qwen job {job} failed. Check ComfyUI.", 503
    )
    require(result["prompt"][2] == workflow, "Unexpected worker graph.", 503)
    events = result["status"]["messages"]
    seconds = (events[-1][1]["timestamp"] - events[0][1]["timestamp"]) / 1000
    info = result["outputs"]["save"]["images"][0]
    data = api("/view", params=info).content
    with Image.open(BytesIO(data)) as im:
        require(list(im.size) == list(size), "Wrong output dimensions.")
        # Drop embedded worker metadata so it cannot disclose the prompt.
        clean = im.convert("RGB")
        clean.info.clear()
        clean.save(dest.with_suffix(".tmp"), format="PNG")
    save_json(
        dest.with_suffix(".run.json"),
        {"id": job, "seconds": seconds, "graph": workflow},
    )
    dest.with_suffix(".tmp").replace(dest)
    receipt.unlink(missing_ok=True)
    return seconds
