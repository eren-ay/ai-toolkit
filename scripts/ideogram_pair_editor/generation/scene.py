"""Run a single Pair Studio scene with an ordered list of Ideogram inputs."""

import gc
import hashlib
import json
import sys
from functools import partial
from pathlib import Path

import render
from job_progress import report
from model_choice import configure_adapter
from PIL import Image
from reference_store import MAX_REFS


def signature(case, checkpoint):
    paths = case["refs"]
    if not 1 <= len(paths) <= MAX_REFS:
        raise ValueError(f"Choose 1–{MAX_REFS} images.")
    hashes = [render.checksum(path) for path in paths]
    if len(set(hashes)) != len(paths):
        raise ValueError("Select each photo only once.")
    recipe = {
        "base": render.BASE.name,
        "adapter_sha256": render.checksum(checkpoint) if checkpoint else None,
        "steps": render.STEPS,
        "guidance": render.GUIDANCE,
        "refs": hashes,
        "implementation": 1,
        **{key: case[key] for key in ("prompt", "width", "height", "seed")},
    }
    if case.get("backgrounds"):
        recipe["backgrounds"] = case["backgrounds"]
    return hashlib.sha256(json.dumps(recipe, sort_keys=True).encode()).hexdigest()


def verify(job, label, checkpoint, cases):
    for case in cases:
        path = job / "hi" / label / (render.safe_name(case["id"]) + ".png")
        with Image.open(path) as image:
            if image.info.get("recipe_sha256") != signature(
                case, checkpoint
            ) or image.size != (case["width"], case["height"]):
                raise ValueError("Scene settings or reference photos changed")
            image.verify()


def main(job):
    import torch

    ((label, checkpoint),) = json.loads((job / "models.json").read_text()).items()
    (case,) = json.loads((job / "scenes.json").read_text())
    out = job / "hi" / render.safe_name(label) / "custom.png"
    digest = signature(case, checkpoint)
    torch.set_num_threads(4)
    with torch.no_grad():
        report(job, "Loading Ideogram 4.6 and its text encoder…")
        sd = render.load_holder("cuda:0")
        sd.load_model()
        # The legacy ctrl_img fields only cover three images. Supply the full
        # ordered list separately, leaving the pretrained text path unchanged.
        cfg = render.config_for(dict(case, refs=[]), out)
        report(job, "Encoding the instruction…")
        pos = sd.encode_prompt(cfg.prompt).to("cpu")
        neg = sd.encode_prompt(cfg.negative_prompt).to("cpu")
        report(job, "Unloading the text encoder…")
        sd.text_encoder = sd.tokenizer = None
        gc.collect()
        torch.cuda.empty_cache()
        sd.model.to(sd.device_torch).eval().requires_grad_(False)
        sd.vae.to(sd.vae_device_torch).eval().requires_grad_(False)
        if checkpoint:
            report(job, "Loading the " + label.split("_")[0].upper() + " LoRA…")
        configure_adapter(render, sd, label, checkpoint)
        report(job, "Encoding the reference photos…")

        def step(index, total):
            stage = (
                "Editing the image"
                if case.get("task") == "edit"
                else "Generating the image"
            )
            report(job, stage, index, total)

        pipeline = partial(sd.get_generation_pipeline(), step_callback=step)
        print("Generating", label, "with", len(case["refs"]), "images", flush=True)
        image = sd.generate_single_image(
            pipeline,
            cfg,
            pos.to(sd.device_torch, dtype=sd.torch_dtype),
            neg.to(sd.device_torch, dtype=sd.torch_dtype),
            torch.manual_seed(cfg.seed),
            {"reference_paths": case["refs"]},
        )
        if all(a == b for a, b in image.getextrema()):
            raise ValueError("Empty scene output")
        report(job, "Saving the image…")
        render.publish(image, out, digest)
        verify(job, label, checkpoint, [case])
        report(job, "Releasing Ideogram from GPU memory…")


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())
