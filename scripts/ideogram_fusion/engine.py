"""Small training/evaluation backend using the local AI Toolkit Ideogram sampler."""

from __future__ import annotations
from pathlib import Path
import hashlib
import json
import gc
import os
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")
os.environ.setdefault("DISABLE_TELEMETRY", "YES")

import torch
from safetensors.torch import load_file, save_file
import numpy as np
from PIL import Image
from toolkit.config_modules import ModelConfig
from extensions_built_in.diffusion_models.ideogram4.ideogram46 import (
    Ideogram46Model,
    GENERATION_PROMPT,
)
from extensions_built_in.diffusion_models.ideogram4.src.latent_norm import (
    get_latent_norm,
)
from extensions_built_in.diffusion_models.ideogram4.src.pipeline import (
    predict_velocity,
    pad_text_features,
    get_ideogram4_sigmas,
)
from extensions_built_in.diffusion_models.ideogram4.src.pipeline46 import (
    patchify_reference_latents,
)

BASE = ROOT / "models/Ideogram-4.6-dev-nf4-Heretic"
DEFAULT = ROOT / "datasets/character-consistency/pilots/fusion-04"
torch.set_num_threads(4)


def compact(doc):
    return (
        doc
        if isinstance(doc, str)
        else json.dumps(doc, separators=(",", ":"), ensure_ascii=False)
    )


def signature(doc):
    return hashlib.sha256(compact(doc).encode()).hexdigest()


def mem():
    return f"{torch.cuda.memory_allocated() / 2**30:.2f} GiB allocated, {torch.cuda.mem_get_info()[0] / 2**30:.2f} GiB free"


def stamp(*dirs):
    return signature(
        [
            (str(p.resolve()), p.stat().st_mtime_ns, p.stat().st_size)
            for d in dirs
            for p in sorted(d.iterdir())
            if p.is_file()
        ]
    )[:16]


def cache(path, payload):
    tmp = path.with_name(f".{os.getpid()}.{path.name}")
    save_file({k: t.detach().contiguous().cpu() for k, t in payload.items()}, str(tmp))
    tmp.replace(path)


def tensor_rgb(image):
    return torch.from_numpy(
        np.array(image.convert("RGB"), dtype=np.float32) / 255.0
    ).permute(2, 0, 1)


class Engine:
    def __init__(self, out=DEFAULT, base=BASE):
        self.out = out
        self.cache = out / "encoded"
        self.cache.mkdir(exist_ok=True, parents=True)
        self.base = base
        self.text_id = stamp(base / "text_encoder", base / "tokenizer")
        self.vae_id = stamp(base / "vae")
        cfg = ModelConfig(
            name_or_path=str(base),
            dtype="bf16",
            te_dtype="bf16",
            vae_dtype="bf16",
            arch="ideogram4.6:nf4",
            model_kwargs={"local_nf4": True},
            low_vram=True,
            quantize=False,
            quantize_te=False,
        )
        self.sd = Ideogram46Model("cuda:0", cfg, dtype="bf16")
        self.dtype = torch.bfloat16
        self.device = "cuda:0"
        self.loaded = False
        self.views = json.loads((out / "views.json").read_text())
        self.image_cache = {}

    def textfile(self, caption):
        return self.cache / f"prompt-{self.text_id}-{signature(caption)}.safetensors"

    @torch.no_grad()
    def prepare_text(self, captions):
        docs = {
            self.textfile(c): compact(c)
            for c in captions
            if not self.textfile(c).exists()
        }
        if not docs:
            return
        print(f"Encoding {len(docs)} prompts. {mem()}", flush=True)
        sd = self.sd
        sd.tokenizer, sd.text_encoder = sd._load_text_encoder(str(self.base))
        sd.text_encoder.aitk_post_load(**sd.component_load_kwargs("te"))
        drop = len(
            sd.tokenizer(GENERATION_PROMPT, add_special_tokens=False)["input_ids"]
        )
        for idx, (path, caption) in enumerate(docs.items()):
            raw = sd.tokenizer.apply_chat_template(
                [{"role": "user", "content": [{"type": "text", "text": caption}]}],
                add_generation_prompt=True,
                tokenize=False,
            )
            if (
                len(sd.tokenizer(raw, add_special_tokens=False)["input_ids"])
                > sd.max_text_length
            ):
                raise ValueError("Prompt too long")
            if not raw.endswith(GENERATION_PROMPT):
                raise RuntimeError("Unexpected chat template")
            features = sd.get_prompt_embeds([caption]).text_embeds[0][:-drop]
            if not torch.isfinite(features).all() or not features.numel():
                raise ValueError("Invalid prompt embedding")
            cache(path, {"text": features})
            if idx % 10 == 0:
                print("encoded", idx + 1, len(docs), flush=True)
        del sd.text_encoder, sd.tokenizer
        gc.collect()
        torch.cuda.empty_cache()
        print("Text cached", mem(), flush=True)

    def load(self):
        if self.loaded:
            return
        sd = self.sd
        print("Loading local NF4 and VAE", mem(), flush=True)
        sd.model = sd._load_transformer(str(self.base))
        sd._post_load_transformer(sd.model)
        sd.model.to(sd.device_torch).eval().requires_grad_(False)
        sd.vae = sd._load_vae(str(self.base))
        sd.vae.to(sd.vae_device_torch).eval().requires_grad_(False)
        shift, scale = get_latent_norm()
        sd._latent_shift = shift.view(1, -1, 1, 1)
        sd._latent_scale = scale.view(1, -1, 1, 1)
        sd.noise_scheduler = sd.get_train_scheduler()
        sd.model.enable_gradient_checkpointing()
        self.loaded = True
        print("Ready", mem(), flush=True)

    def path(self, key):
        return self.out / "data" / (self.views[key]["pixels"] + ".png")

    def image(self, key, box=None):
        img = Image.open(self.path(key)).convert("RGB")
        return img.crop(box) if box else img

    @torch.no_grad()
    def latent(self, key, width, height, box=None):
        tag = (self.views[key]["pixels"], width, height, tuple(box) if box else ())
        if tag not in self.image_cache:
            path = self.cache / f"z-{self.vae_id}-{signature(tag)}.safetensors"
            if not path.exists():
                im = self.image(key, box)
                s = tensor_rgb(im)[None].to(self.device)
                if (width, height) != im.size:
                    s = torch.nn.functional.interpolate(
                        s.float(),
                        size=(height, width),
                        mode="bicubic",
                        align_corners=False,
                        antialias=True,
                    ).clamp(0.0, 1.0)
                z = self.sd.encode_images(s * 2 - 1)
                if not torch.isfinite(z).all():
                    raise ValueError(f"Bad VAE {key}")
                cache(path, {"z": z})
            self.image_cache[tag] = load_file(str(path))["z"]
        return self.image_cache[tag].to(self.device)

    def ref(self, key, area, box=None):
        w, h = (
            self.views[key]["size"]
            if box is None
            else (box[2] - box[0], box[3] - box[1])
        )
        scale = (area / (w * h)) ** 0.5
        width = max(32, int(w * scale) // 32 * 32)
        height = max(32, int(h * scale) // 32 * 32)
        return patchify_reference_latents(self.latent(key, width, height, box).float())

    def text(self, caption):
        embeds = load_file(str(self.textfile(caption)))["text"]
        features, mask = pad_text_features([embeds], self.sd.device_torch, self.dtype)
        # Only attention adapters are applied to this frozen backbone. Keep
        # projected features for the denoising loop, never in the disk cache.
        return self.sd.model.project_text(features), mask

    def velocity(self, x, t, text, refs, grids):
        return predict_velocity(
            self.sd.model,
            x.to(self.dtype),
            t,
            *text,
            ref_tokens=[refs],
            ref_grids=[grids],
            text_is_projected=True,
        )

    @torch.no_grad()
    def render(self, width, height, seed, text, refs, grids, steps=12, callback=None):
        gen = torch.Generator(device="cpu").manual_seed(seed)
        x = torch.randn(
            (1, 128, height // 16, width // 16),
            device="cpu",
            generator=gen,
            dtype=torch.float32,
        ).to(self.device)
        sigmas = get_ideogram4_sigmas(
            steps,
            width,
            height,
            mu=1.25,
            std=2.25,
            alpha=0.25,
            device=self.sd.device_torch,
        )
        x = x * sigmas[0]
        for i, (t, u) in enumerate(zip(sigmas[:-1], sigmas[1:])):
            v = self.velocity(x, t.view(1), text, refs, grids)
            if callback is not None:
                v = callback(i, x, t, u, v, text, refs, grids)
            x = x + v.float() * (u - t)
        return x

    @torch.no_grad()
    def image_out(self, x):
        im = self.sd.decode_latents(x).float()
        if not torch.isfinite(im).all():
            raise ValueError("Nonfinite output")
        return Image.fromarray(
            ((im[0].clamp(-1.0, 1.0) + 1) * 127.5)
            .round()
            .byte()
            .permute(1, 2, 0)
            .cpu()
            .numpy()
        )


def save_png(image, path):
    path.parent.mkdir(exist_ok=True, parents=True)
    tmp = path.with_suffix(".tmp")
    image.save(tmp, format="PNG")
    tmp.replace(path)


if __name__ == "__main__":
    eng = Engine()
    spec = json.loads(
        (DEFAULT.parent / "char1-r32-100/selected/examples.json").read_text()
    )[1]
    eng.prepare_text([spec["doc"]])
    eng.load()
    ref, grid = eng.ref("1_03_ref", 640 * 832)
    print(ref.shape, grid, ref.float().square().mean(), flush=True)
    z = eng.render(640, 832, 2705, eng.text(spec["doc"]), ref, [grid])
    save_png(eng.image_out(z), eng.out / "eval" / "control.png")
    print("baseline saved", mem())
