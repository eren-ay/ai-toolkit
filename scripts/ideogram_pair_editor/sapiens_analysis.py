"""Content-keyed cache of Sapiens2 segmentation and pose, without original photos."""

import json
import os
import subprocess
import tempfile
import threading
import zipfile
from contextlib import nullcontext
from pathlib import Path

import cv2
import numpy as np

from analysis_cache import digest, pixels, revision

ROOT = Path(
    os.getenv("PAIR_SAPIENS_ROOT", "/ssd1/projects/manga-analyze-translate/sapiens2")
)
WEIGHTS = Path(os.getenv("PAIR_SAPIENS_WEIGHTS", "/ssd1/models/sapiens2"))
WORKER = Path(__file__).with_name("sapiens_worker.py")
CACHE = (
    Path(
        os.getenv(
            "PAIR_WORK",
            Path(__file__).resolve().parents[2] / "datasets/character-consistency",
        )
    )
    / "sapiens2"
)
lock = threading.Lock()
counts = {"hits": 0, "misses": 0}


def model_size(value):
    size = value.strip().lower()
    if size not in ("0.4b", "0.8b", "1b"):
        raise ValueError("PAIR_SAPIENS_SIZE must be 0.4b, 0.8b or 1b")
    return size


SIZE = model_size(os.getenv("PAIR_SAPIENS_SIZE", "0.4b"))
LABEL = f"Sapiens2 {SIZE.upper()}"


def model_paths():
    base = ROOT / "sapiens"
    return {
        "SEG_CONFIG": base
        / "dense/configs/seg/shutterstock_goliath"
        / f"sapiens2_{SIZE}_seg_shutterstock_goliath-1024x768.py",
        "POSE_CONFIG": base
        / "pose/configs/keypoints308/shutterstock_goliath_3po"
        / f"sapiens2_{SIZE}_keypoints308_shutterstock_goliath_3po-1024x768.py",
        "SEG_WEIGHTS": WEIGHTS / "seg" / f"sapiens2_{SIZE}_seg.safetensors",
        "POSE_WEIGHTS": WEIGHTS / "pose" / f"sapiens2_{SIZE}_pose.safetensors",
    }


def key(image):
    version = revision(
        WORKER,
        ROOT / "sapiens/pose/configs/_base_/keypoints308.py",
        *model_paths().values(),
    )
    return digest((SIZE + version + pixels(image)).encode())


def analyze(images):
    with lock:
        keys = [key(im) for im in images]
        CACHE.mkdir(mode=0o700, parents=True, exist_ok=True)
        missing = {}
        results = {}
        for k, im in zip(keys, images):
            if k in results or k in missing:
                continue
            try:
                with np.load(CACHE / (k + ".npz"), allow_pickle=False) as data:
                    mask = cv2.imdecode(data["mask"], 0)
                    joints = json.loads(data["pose"].tobytes())
                    if mask is None or mask.shape != (im.height, im.width):
                        raise ValueError("Invalid cached shape")
                    results[k] = mask, joints
                    counts["hits"] += 1
            except (
                OSError,
                ValueError,
                KeyError,
                cv2.error,
                EOFError,
                zipfile.BadZipFile,
            ):
                missing[k] = im
                counts["misses"] += 1
        if missing:
            gpu = os.getenv("PAIR_SAPIENS_GPU", "0")
            import subject

            shared = gpu == os.getenv("PAIR_SAM_GPU", "1")
            gate = subject.worker_lock if shared else nullcontext()
            with gate, tempfile.TemporaryDirectory(prefix="sapiens-", dir=CACHE) as tmp:
                if shared:
                    subject.stop()
                for k, im in missing.items():
                    im.save(Path(tmp) / (k + ".png"))
                env = dict(
                    os.environ,
                    CUDA_VISIBLE_DEVICES=gpu,
                    PAIR_SAPIENS_ROOT=str(ROOT),
                    **{f"PAIR_SAPIENS_{k}": str(v) for k, v in model_paths().items()},
                )
                env.pop("PYTHONPATH", None)
                subprocess.run(
                    [str(ROOT / ".venv/bin/python"), str(WORKER), tmp],
                    env=env,
                    check=True,
                    timeout=180 + 10 * len(missing),
                )
                for k in missing:
                    mask = np.fromfile(Path(tmp) / (k + ".mask.png"), np.uint8)
                    pose = (Path(tmp) / (k + ".json")).read_bytes()
                    results[k] = cv2.imdecode(mask, 0), json.loads(pose)
                    name = Path(tmp) / (k + ".npz")
                    np.savez_compressed(
                        name, mask=mask, pose=np.frombuffer(pose, np.uint8)
                    )
                    name.replace(CACHE / name.name)
        return [results[k] for k in keys]
