"""Reproduce a marked comparison, with its base control, using the standalone edit path.

Only the reference photos and the text of a saved instruction go into the sampler.
The selected pair must already have a pilot render. The target is never opened.
"""

from datetime import datetime, timezone
import argparse
import json
import os
from pathlib import Path
import re
from generate import parse_args, generate
from snapshot import DEFAULT

CHOICES = {
    "guided": ("confirm", None),
    "lora": ("confirm_lora", "uniform/0072.json"),
    "fusion": ("confirm_fusion", "transfer/0024.json"),
    "initial": ("g12", None),
    "large": ("larger_guided", None),
}


def arguments(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--case",
        choices=["fire", "add", "tree", "street", "plain", "remove", "balcony", "cut"],
        default="fire",
    )
    p.add_argument("--mode", choices=list(CHOICES), default="guided")
    p.add_argument("--single", action="store_true", help="Use only the main image")
    p.add_argument(
        "--second-seed", action="store_true", help="Use the second reserved seed"
    )
    p.add_argument(
        "--output",
        type=Path,
        help="New PNG. A unique path inside replays is used if omitted.",
    )
    p.add_argument(
        "--inspect",
        action="store_true",
        help="Show the inputs and exit without loading a model",
    )
    p.add_argument(
        "--repeatable",
        action="store_true",
        help="Use repeatable face alignment and gradients",
    )
    p.add_argument("--refine-face", choices=("gentle", "detail", "portrait"))
    a = p.parse_args(argv)
    if a.second_seed and a.mode in ("initial", "large"):
        p.error("Only one development seed is available")
    if a.single and a.mode == "large":
        p.error("High-resolution examples have two input photos")
    return a


def edit_request(a, out=DEFAULT):
    label, checkpoint = CHOICES[a.mode]
    case = json.loads((out / "cases.json").read_text())[a.case]
    views = json.loads((out / "views.json").read_text())
    method = "edit" if a.single else "compact"
    seed = case["seed"] + (
        0 if a.mode in ("initial", "large") else (809 if a.second_seed else 104)
    )
    name = f"{a.case}-{method}-{seed}"
    manifest = out / "eval" / label / (name + ".json")
    if not manifest.exists():
        raise FileNotFoundError(f"No saved comparison at {manifest}")
    doc = json.loads(manifest.read_text())
    req = doc["request"]
    settings = doc["settings"]
    expected = [case["ref"]] + ([] if a.single else [case["anchor"]])
    if (
        req["case"] != a.case
        or req["method"] != method
        or req["seed"] != seed
        or [x[0] for x in req["refs"]] != expected
    ):
        raise ValueError("Unexpected reference or seed in the saved request")
    if settings["guide"]["strength"] != 0.12 or settings.get("checkpoint") != (
        {"lora": ["uniform", 72], "fusion": ["transfer", 24]}.get(a.mode)
    ):
        raise ValueError("The saved settings differ from the requested demo")

    def input_path(key):
        v = views[key]
        if (
            v["side"] != "ref"
            or v["role"] not in ("ref", "both")
            or v["name"] == views[case["target"]]["name"]
        ):
            raise ValueError("A target cannot condition the demo")
        if not re.fullmatch(r"[a-f0-9]{64}", v["pixels"]):
            raise ValueError("Bad reference path")
        src = out / "data" / (v["pixels"] + ".png")
        if not src.is_file():
            raise FileNotFoundError(src)
        return str(src)

    uid = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S-%f")
    dest = a.output or out / "replays" / f"{name}-{a.mode}-{uid}.png"
    args = [
        "--reference",
        input_path(expected[0]),
        "--json",
        str(manifest),
        "--seed",
        str(seed),
        "--width",
        str(req["width"]),
        "--height",
        str(req["height"]),
        "--output",
        str(dest),
        "--preset",
        "balanced",
        "--compare",
    ]
    if a.refine_face:
        args += ["--refine-face", a.refine_face]
    if a.repeatable:
        args += ["--repeatable"]
    if not a.single:
        args += ["--portrait", input_path(expected[1])]
    if checkpoint:
        args += ["--checkpoint", str(out / "models" / checkpoint)]
    return parse_args(args)


if __name__ == "__main__":
    os.umask(0o077)
    config = arguments()
    params = edit_request(config)
    if config.inspect:
        print(json.dumps(vars(params), default=str, indent=2))
    else:
        generate(params)
