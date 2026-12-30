import json
import os
import subprocess
import sys
from pathlib import Path
from urllib.request import urlopen

import muse_server as muse
import reference_store as store
import render
import scene
from PIL import Image
from studio_prompts import scene_roles

P = Path(os.environ["PAIR_TEST_WORK"]).resolve()
R = P.parent
E = R.parents[1] / "eval"
MODELS = {**json.loads((R / "models.json").read_text()), "base": None}
CASES = {c["id"]: c for c in json.loads((R / "scenes.json").read_text())}


def description(c):
    d = json.loads(c["prompt"])["instruction_caption"]
    return " ".join(
        [d["high_level_instruction"]]
        + [
            x["desc"]
            for x in d["content_change_instructions"] + d["style_change_instructions"]
        ]
    )


def recipe(data):
    m = data["model"]
    if m not in MODELS:
        raise ValueError("Choose Base, V1, V4 or V5.")
    if data["case"] not in CASES:
        raise ValueError("Choose a reference set.")
    c = CASES[data["case"]].copy()
    task = data.get("task", "scene")
    if task not in ("scene", "edit"):
        raise ValueError("Choose New scene or Edit photo 1.")
    if "refs" in data:
        c["refs"] = store.ordered(data["refs"], edit=task == "edit")
        if task == "scene":
            c["backgrounds"] = [
                i for i, key in enumerate(data["refs"], 1) if key.startswith("b")
            ]
    if task == "edit":
        c["task"] = task
        with Image.open(c["refs"][0]) as source:
            scale = (960 * 1344 / (source.width * source.height)) ** 0.5
            c["width"], c["height"] = [
                max(256, round(dim * scale / 16) * 16) for dim in source.size
            ]
    text = data["prompt"].strip()
    if not text or len(text) > 1800 or "--" in text:
        raise ValueError("Use 1 to 1800 characters without double hyphens.")
    seed = data["seed"]
    if type(seed) != int or not 0 <= seed <= 4294967295:
        raise ValueError("Use a whole number between 0 and 4294967295.")
    template = next(
        (item for item in CASES.values() if description(item) == text), None
    )
    if task == "edit":
        c["prompt"] = json.dumps(
            {
                "instruction_caption": {
                    "high_level_instruction": text,
                    "content_that_stay_the_same": [
                        {
                            "type": "layout_reference",
                            "desc": "Preserve everything in image 1 except the requested changes.",
                        }
                    ],
                }
            }
        )
    elif c.get("backgrounds"):
        c["prompt"] = json.dumps(
            {
                "instruction_caption": {
                    "high_level_instruction": text + " " + scene_roles(c)
                }
            },
            ensure_ascii=False,
        )
    elif template:
        c["prompt"] = template["prompt"]
    else:
        caption = {
            "high_level_instruction": text,
            "content_that_stay_the_same": [
                {
                    "type": "character_reference:character_same",
                    "desc": "Keep the facial structure, eye shape and identity of the same woman across the references.",
                }
            ],
            "style_that_stay_the_same": [
                {
                    "type": "style_reference",
                    "desc": "Keep the realistic color photograph style.",
                }
            ],
        }
        c["prompt"] = json.dumps(
            {"instruction_caption": caption}, separators=(",", ":"), ensure_ascii=False
        )
    c.update(id="custom", seed=seed)
    c.pop("note", None)
    c.pop("scene", None)
    return m, c


def check():
    def api(route):
        return json.load(urlopen("http://127.0.0.1:8675/api/" + route, timeout=5))

    if any(
        "0" in j["gpu_ids"].split(",") for j in api("jobs?only_active=true")["jobs"]
    ) or any(q["gpu_ids"] == "0" and q["is_running"] for q in api("queue")["queues"]):
        raise RuntimeError(
            "GPU 0 is reserved by the training queue. Try again after training."
        )


def running():
    return (
        subprocess.run(
            ["systemctl", "--user", "is-active", "--quiet", muse.UNIT], check=False
        ).returncode
        == 0
    )


def room():
    return int(
        subprocess.check_output(
            [
                "nvidia-smi",
                "-i",
                "0",
                "--query-gpu=memory.free",
                "--format=csv,noheader,nounits",
            ]
        )
    )


def execute(job, m, c, update):
    if c.get("task") != "edit":
        # A body-only mask can guide the scene without supplying a usable face.
        update("Checking references for face refinement…")
        c["faceless"] = [
            i
            for i, path in enumerate(c["refs"], 1)
            if store.CUTOUT_KEY.fullmatch(Path(path).stem)
            and not store.cutout_has_face(path)
        ]
    path = {m: MODELS[m]}
    (job / "models.json").write_text(json.dumps(path))
    (job / "scenes.json").write_text(json.dumps([c], indent=2))
    update("Checking images and model settings…")
    scene.signature(c, path[m])
    check()
    env = dict(os.environ, PAIR_WORK=str(job / "cache"), R=str(R), E=str(E))
    with (job / "run.log").open("a") as log:

        def run(*args, timeout=600):
            subprocess.run(
                args,
                env=env,
                stdout=log,
                stderr=subprocess.STDOUT,
                check=True,
                timeout=timeout,
            )

        from gpu import exclusive

        with exclusive(update):
            update("Starting Ideogram 4.6…", child=job)
            run(
                sys.executable,
                "-u",
                Path(__file__).with_name("scene.py"),
                job,
                timeout=1200,
            )
            if c.get("task") != "edit" and not store.identity_refs(c):
                # No usable portrait for refinement. Keep the
                # viewer's normal Before/Refined paths without another GPU pass.
                dst = job / "hi_detail" / m / "custom.png"
                dst.parent.mkdir(parents=True, exist_ok=True)
                os.link(job / "hi" / m / "custom.png", dst)
                (job / "done.json").write_text(
                    json.dumps(
                        {
                            "model": m,
                            "applied": False,
                            "crop": False,
                            "reason": "No reference face"
                            if c.get("faceless")
                            else "Background only",
                        }
                    )
                )
                return "Scene complete · No face pass"
            if c.get("task") == "edit":
                # Preserve deliberate edits, including edits to facial features.
                (job / "done.json").write_text(
                    json.dumps(
                        {
                            "model": m,
                            "applied": False,
                            "crop": False,
                            "reason": "Edit only",
                        }
                    )
                )
                return "Edit complete"
            (job / "progress.json").unlink(missing_ok=True)
            update("Starting face refinement…", child=job)
            run(
                sys.executable,
                "-u",
                Path(__file__).resolve().with_name("single.py"),
                job,
            )
            meta = json.loads((job / "hi_detail" / m / "custom.json").read_text())
            expected_adapter = render.checksum(path[m]) if path[m] is not None else None
            if meta["spec"]["model"] != expected_adapter:
                raise RuntimeError("Refinement used a different model.")
            for stage in ["hi", "hi_detail"]:
                f = job / stage / m / "custom.png"
                with Image.open(f) as im:
                    assert im.size == (960, 1344)
                    if "box" in meta:
                        im.crop(meta["box"]).save(job / (stage + ".png"))
                assert render.checksum(f) == (
                    meta["out"] if stage == "hi_detail" else meta["spec"]["source"]
                )
            (job / "done.json").write_text(
                json.dumps(
                    {
                        "model": m,
                        "applied": meta["applied"],
                        "reason": meta.get("reason"),
                        "crop": "box" in meta,
                    }
                )
            )
    return "Complete" if meta["applied"] else "Original kept. " + meta["reason"]
