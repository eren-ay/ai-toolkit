"""Local Qwen training pairs. Only the captioner and evaluator see the target."""

import hashlib
import json
import math
import re
import sys
import tempfile
import threading
import time
import uuid
from contextlib import closing
from pathlib import Path
from typing import Literal

from fastapi import HTTPException
from fastapi.responses import FileResponse
from PIL import Image, ImageOps
from pydantic import BaseModel, Field

# run.sh starts from the editor directory.
ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

from scripts.ideogram_studio import muse_pe_i2i as pe

from generation.job_progress import Activity

MODEL = "Qwen Image 2.1 · Uncensored FP8"
FOLDER = "char-5"


def require(ok, message, code=400):
    if not ok:
        raise HTTPException(code, message)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save_json(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=2))
    temp.replace(path)


def validate_caption(text, count):
    text = text.strip()
    require(0 < len(text) <= 12000, "Enter a caption of up to 12,000 characters.")
    try:
        pe.validate_caption(text, count, training=True)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    return text


class Pair(BaseModel, extra="forbid"):
    target: str
    refs: list[str] = Field(min_length=2, max_length=3)
    portrait: bool = False


def read_rgb(path):
    with Image.open(path) as im:
        return ImageOps.exif_transpose(im).convert("RGB")


def face_info(detector, image):
    import cv2
    import numpy as np

    bgr = cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR)
    scale = min(1.0, 1600 / max(image.size))
    small = (
        cv2.resize(bgr, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        if scale < 1
        else bgr
    )
    row = detector.detect(small, ignore_weak_distractors=True)
    if row is None:
        return None, None
    row[:14] /= scale
    box = [round(float(v)) for v in row[:4]]
    return box, detector.feature(bgr, row)[1]


def measure(target, result):
    """Single-face SFace cosine. Never write embeddings or invent a missing score."""
    try:
        from scripts.ideogram_fusion.face import Detector

        det = Detector()
        box_a, a = face_info(det, read_rgb(target))
        box_b, b = face_info(det, read_rgb(result))
        score = round(float(a @ b), 4) if a is not None and b is not None else None
        return {
            "target_box": box_a,
            "result_box": box_b,
            "score": score,
            "note": "No clear single face in both images"
            if score is None
            else "Small face · low detail"
            if min(box_a[2], box_b[2]) < 80
            else "",
        }
    except Exception as exc:  # noqa: BLE001 - optional model failures must keep the render
        return {"score": None, "note": "Face analysis unavailable: " + str(exc)[:160]}


def crop_portrait(source, dest):
    from scripts.ideogram_fusion.face import Detector

    im = read_rgb(source)
    box, _ = face_info(Detector(), im)
    require(
        box is not None, "Cannot isolate one face on reference 1. Use the full photo."
    )
    x, y, w, h = box
    side = min(min(im.size), round(max(w, h) * 2.7))
    left = max(0, min(x + w // 2 - side // 2, im.width - side))
    top = max(0, min(y + h // 2 - round(side * 0.41), im.height - side))
    im.crop((left, top, left + side, top + side)).save(dest)


def canvas(target, megapixels):
    with Image.open(target) as img:
        w, h = ImageOps.exif_transpose(img).size
    scale = math.sqrt(megapixels * 1024**2 / (w * h))
    return tuple(min(4096, max(256, round(n * scale / 32) * 32)) for n in (w, h))


class Studio:
    """Use the same serialized, on-demand GPU queue as the 7860 UI."""

    def __init__(self, report):
        self.report = report

    def invoke(self, api, refs, args, output=None):
        from gradio_client import Client, handle_file

        self.report("Connecting to Image Studio")
        with (
            tempfile.TemporaryDirectory() as tmp,
            closing(
                Client(
                    "http://127.0.0.1:7860/",
                    token=False,
                    verbose=False,
                    download_files=tmp,
                    httpx_kwargs={"timeout": 180, "trust_env": False},
                )
            ) as client,
        ):
            gallery = [{"image": handle_file(str(p)), "caption": None} for p in refs]
            inputs = args(gallery)
            job = client.submit(*inputs, api_name=api)
            self.report("Queued in Image Studio")
            while not job.done():
                status = job.status()
                if status.progress_data:
                    self.report(status.progress_data[-1].desc or "Processing")
                elif status.rank is not None:
                    self.report(f"Image Studio queue · position {status.rank + 1}")
                time.sleep(0.25)
            result = job.result()
            if output is None:
                return json.loads(result)
            path, extra = result
            require(not extra, "Unexpected extra rewrite in Image Studio")
            read_rgb(path).save(output)

    def draft(self, refs, target):
        from gradio_client import handle_file

        doc = self.invoke(
            "/muse_training_caption",
            refs,
            lambda gallery: [gallery, handle_file(str(target)), 0],
        )
        return doc

    def render(self, refs, caption, size, seed, output):
        self.invoke(
            "/generate_selected",
            refs,
            lambda gallery: [
                caption,
                gallery,
                *size,
                seed,
                False,
                "Heretic",
                False,
                MODEL,
            ],
            output,
        )


class Library:
    def __init__(self, work, source, inventory):
        self.root = work / "qwen-studio" / FOLDER
        self.source = source / FOLDER
        self.inventory = inventory
        self.lock = threading.RLock()
        self.activity = Activity()
        self.stop = threading.Event()

    def names(self):
        return [n.split("/", 1)[1] for n in self.inventory().get(FOLDER, [])]

    def get(self, key):
        require(re.fullmatch("[0-9a-f]{24}", key), "Invalid pair ID.")
        path = self.root / key / "pair.json"
        require(path.is_file(), "Pair not found.", 404)
        return json.loads(path.read_text())

    def pairs(self):
        return [self.get(p.parent.name) for p in self.root.glob("*/pair.json")]

    def store(self, row):
        row["version"] += 1
        save_json(self.root / row["id"] / "pair.json", row)
        return row

    def split(self):
        path = self.root / "evaluation.json"
        return json.loads(path.read_text()) if path.is_file() else []

    def create(self, pair):
        with self.lock:
            names = [pair.target, *pair.refs]
            require(set(names) <= set(self.names()), "Select original Char 5 photos.")
            require(
                len(set(names)) == len(names),
                "References and target must all be different.",
            )
            hashes = [digest(self.source / n) for n in names]
            require(
                len(set(hashes)) == len(names), "These photos include duplicate files."
            )
            key = hashlib.sha256(
                json.dumps([names, pair.portrait, hashes]).encode()
            ).hexdigest()[:24]
            folder = self.root / key
            if (folder / "pair.json").exists():
                return self.get(key)
            folder.mkdir(mode=0o700, parents=True, exist_ok=True)
            if pair.portrait:
                try:
                    crop_portrait(self.source / pair.refs[0], folder / "portrait.png")
                except (ImportError, OSError, RuntimeError) as exc:
                    raise HTTPException(
                        503, "Face analysis unavailable. Use the full photo."
                    ) from exc
            return self.store(
                dict(
                    **pair.model_dump(),
                    id=key,
                    hashes=hashes,
                    version=0,
                    caption="",
                    approved=False,
                    runs=[],
                    error="",
                )
            )

    def inputs(self, row):
        names = [row["target"], *row["refs"]]
        require(set(names) <= set(self.names()), "A source photo is missing.", 409)
        paths = [self.source / n for n in names]
        require(
            [digest(p) for p in paths] == row["hashes"],
            "A photo changed. Create a new pair.",
            409,
        )
        if row["portrait"]:
            paths[1] = self.root / row["id"] / "portrait.png"
        return paths[0], paths[1:]

    def draft(self, row, studio):
        target, refs = self.inputs(row)
        doc = studio.draft(refs, target)
        text = validate_caption(doc["rewritten_prompt"], len(refs))
        with self.lock:
            row.update(caption=text, muse=doc, approved=False, error="")
            self.store(row)

    def render(self, row, studio, seed, mp):
        target, refs = self.inputs(row)
        text = validate_caption(row["caption"], len(refs))
        size = canvas(target, mp)
        run_id = uuid.uuid4().hex
        output = self.root / row["id"] / (run_id + ".png")
        start = time.monotonic()
        studio.render(refs, text, size, seed, output)
        elapsed = round(time.monotonic() - start, 2)
        studio.report("Comparing faces with the original")
        metrics = measure(target, output)
        with self.lock:
            row["runs"].insert(
                0,
                dict(
                    id=run_id,
                    seed=seed,
                    size=size,
                    caption=text,
                    model=MODEL,
                    seconds=elapsed,
                    created=int(time.time()),
                    **metrics,
                ),
            )
            row["error"] = ""
            self.store(row)

    def held(self, row):
        return bool(set(self.split()).intersection([row["target"], *row["refs"]]))

    def export(self):
        """Publish one consistent snapshot. Only plain instructions go into .txt files."""
        with self.lock:
            rows = [r for r in self.pairs() if r["approved"]]
            require(rows, "Approve at least one caption before exporting.")
            base = self.root / "exports"
            base.mkdir(exist_ok=True)
            dest = base / (time.strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:6])
            configs = {}
            with tempfile.TemporaryDirectory(dir=base) as tmp:
                root = Path(tmp)
                manifest = []
                for row in rows:
                    require(not self.held(row), "Evaluation photos cannot be exported.")
                    target, refs = self.inputs(row)
                    n = len(refs)
                    text = validate_caption(row["caption"], n)
                    group = f"{n}ref"
                    dirs = ["targets", *[f"ref{i + 1}" for i in range(n)]]
                    for name, src in zip(dirs, [target, *refs]):
                        folder = root / group / name
                        folder.mkdir(parents=True, exist_ok=True)
                        read_rgb(src).save(folder / (row["id"] + ".png"))
                    (root / group / "targets" / (row["id"] + ".txt")).write_text(
                        text + "\n"
                    )
                    manifest.append(
                        {k: v for k, v in row.items() if k not in ("runs", "error")}
                    )
                    configs[n] = {
                        "folder_path": str(dest / group / "targets"),
                        "control_path": [str(dest / group / d) for d in dirs[1:]],
                        "caption_ext": "txt",
                        "caption_dropout_rate": 0,
                        "shuffle_tokens": False,
                    }
                save_json(root / "datasets.json", [configs[n] for n in sorted(configs)])
                save_json(root / "manifest.json", manifest)
                root.rename(dest)
            return {"path": str(dest), "count": len(rows)}

    def idle(self):
        require(
            not self.activity.snapshot()["busy"],
            "Pair Studio is busy. Wait for the current job.",
            409,
        )

    def current(self, key, version):
        row = self.get(key)
        require(
            row["version"] == version,
            "This pair changed in another window. Reload first.",
            409,
        )
        return row

    def launch(self, task):
        with self.lock:
            self.idle()
            if task.action == "batch":
                rows = sorted(
                    [r for r in self.pairs() if not r["caption"] and not self.held(r)],
                    key=lambda r: (r["target"], len(r["refs"])),
                )
                require(rows, "No missing training captions.")
            else:
                row = self.current(task.key, task.version)
                require(
                    not row["approved"] or task.action == "render",
                    "Unapprove before replacing a caption.",
                )
                if task.action == "render":
                    validate_caption(row["caption"], len(row["refs"]))
                rows = [row]
            self.stop.clear()
            self.activity.start("Preparing photos", task.action)
            threading.Thread(
                target=self.process, args=(rows, task), daemon=True
            ).start()
            return self.activity.snapshot()

    def process(self, rows, task):
        errors = []
        success = 0
        try:
            for i, row in enumerate(rows, 1):
                if self.stop.is_set():
                    break
                prefix = (
                    f"{i}/{len(rows)} · {row['target']} · {len(row['refs'])} refs · "
                )
                studio = Studio(
                    lambda stage, prefix=prefix: self.activity.update(prefix + stage)
                )
                try:
                    if task.action == "render":
                        self.render(row, studio, task.seed, task.mp)
                    else:
                        self.draft(row, studio)
                    success += 1
                except Exception as exc:  # noqa: BLE001 - surface worker errors to the browser
                    message = (
                        str(getattr(exc, "detail", exc))[:400] or type(exc).__name__
                    )
                    errors.append(message)
                    with self.lock:
                        row["error"] = message
                        self.store(row)
                    if len(errors) >= 3:
                        break
        finally:
            msg = (
                "Render saved"
                if task.action == "render" and success
                else f"{success} of {len(rows)} captions saved"
            )
            if self.stop.is_set():
                msg = "Paused · " + msg
            if errors:
                msg = (msg + " · " if task.action == "batch" else "") + errors[-1]
            self.activity.finish(msg, failed=bool(errors))


class Action(BaseModel, extra="forbid"):
    action: Literal["draft", "render", "batch"]
    key: str = ""
    version: int = 0
    seed: int = Field(default=0, ge=0, le=2147483647)
    mp: Literal[1, 2] = 1


class Caption(BaseModel, extra="forbid"):
    version: int
    caption: str = Field(max_length=12000)
    approved: bool = False


def install(app, work, source, inventory):
    lib = Library(work, source, inventory)
    import qwen_review

    qwen_review.install(app, lib)
    here = Path(__file__).parent

    @app.get("/qwen.js")
    def script():
        return FileResponse(here / "qwen.js")

    @app.get("/qwen.css")
    def css():
        return FileResponse(here / "qwen.css")

    @app.get("/qwen/library")
    def library():
        with lib.lock:
            return {
                "photos": lib.names(),
                "evaluation": lib.split(),
                "pairs": lib.pairs(),
                "status": lib.activity.snapshot(),
            }

    @app.get("/qwen/status")
    def status():
        return lib.activity.snapshot()

    @app.get("/qwen/{key}/asset/{name}")
    def asset(key: str, name: str):
        row = lib.get(key)
        require(
            (name == "portrait" and row["portrait"])
            or any(r["id"] == name for r in row["runs"]),
            "No such photo.",
            404,
        )
        return FileResponse(lib.root / key / (name + ".png"))

    @app.post("/qwen/pairs")
    def create(pair: Pair):
        return lib.create(pair)

    @app.post("/qwen/{key}/caption")
    def edit(key: str, change: Caption):
        with lib.lock:
            lib.idle()
            row = lib.current(key, change.version)
            lib.inputs(row)
            if change.approved:
                require(
                    not lib.held(row), "Evaluation photos are excluded from training."
                )
                require(
                    change.caption.strip() == row["caption"],
                    "Save the draft before approving it.",
                )
            row.update(
                caption=validate_caption(change.caption, len(row["refs"])),
                approved=change.approved,
                error="",
            )
            return lib.store(row)

    @app.post("/qwen/job")
    def launch(task: Action):
        return lib.launch(task)

    @app.post("/qwen/pause")
    def pause():
        lib.stop.set()
        return lib.activity.snapshot()

    @app.post("/qwen/export")
    def export():
        with lib.lock:
            lib.idle()
            return lib.export()
