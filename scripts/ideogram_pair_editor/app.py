"""Local reference/target caption review. Only exports explicitly approved pairs."""

import io
import json
import os
import shutil
import sqlite3
import subprocess
import tempfile
import threading
import time
from contextlib import closing
from pathlib import Path

import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, PlainTextResponse, Response
from PIL import Image
from pydantic import BaseModel, Field

import analysis_cache
import cleanup
import descriptions
import muse_server
import selection as sel
import subject
from batch import Queue
from muse import (
    FOCUS,
    MUSE,
    ROOT,
    MagicError,
    compact,
    comparison_note,
    normalize,
    suggest,
)

HERE = Path(__file__).resolve().parent
SOURCE = Path(os.getenv("PAIR_SOURCE", "/hdd/dataset-syntetic-persons")).resolve()
WORK = Path(os.getenv("PAIR_WORK", ROOT / "datasets/character-consistency")).resolve()
WORK.mkdir(mode=0o700, parents=True, exist_ok=True)
DB = WORK / "review.sqlite3"
STYLES = {
    "char-1": "Photo",
    "char-2": "3D render",
    "char-3": "Illustration",
    "char-4": "Illustration",
    "char-5": "Photo",
}
UNIT = muse_server.UNIT
PORT = 8676
lock = threading.Lock()
app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
with closing(sqlite3.connect(DB)) as db:
    db.execute("""CREATE TABLE IF NOT EXISTS pairs
               (ref TEXT, target TEXT, doc TEXT, approved INTEGER, updated INTEGER, PRIMARY KEY(ref,target))""")
    db.execute(
        "CREATE TABLE IF NOT EXISTS splits (folder TEXT PRIMARY KEY, holdout INTEGER)"
    )
    db.executemany(
        "INSERT OR IGNORE INTO splits VALUES (?,?)",
        [(d, int(d == "char-3")) for d in STYLES],
    )
    sel.init(db)
    db.commit()


@app.middleware("http")
async def local_only(request: Request, call_next):
    host = request.headers.get("host")
    if (
        host not in (f"localhost:{PORT}", f"127.0.0.1:{PORT}")
        or request.headers.get("origin", "http://" + host) != "http://" + host
    ):
        return PlainTextResponse("Local requests only", 403)
    if request.method == "POST" and request.headers.get("x-pair-editor") != "1":
        return PlainTextResponse("Use the local editor", 403)
    response = await call_next(request)
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Referrer-Policy"] = "no-referrer"
    response.headers["Content-Security-Policy"] = (
        "default-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self'; frame-ancestors 'none'"
    )
    if request.url.path in ("/editor", "/descriptions", "/generation"):
        response.headers["Content-Security-Policy"] += "; frame-src http://127.0.0.1:8678"
    response.headers["Cache-Control"] = (
        "private, max-age=600"
        if (
            request.url.path.startswith(("/image/", "/clean/"))
            or (request.url.path.startswith("/crop/") and "v" in request.query_params)
            or (
                request.url.path == "/descriptions/pixels"
                and "::" in request.query_params.get("name", "")
            )
        )
        else "no-store"
    )
    return response


@app.get("/clean/{token}/{folder}/{name}")
def cleaned(token: str, folder: str, name: str):
    return FileResponse(
        cleanup.asset(file(folder + "/" + name), token, allow_preview=True)
    )


@app.post("/subject")
def segment(item: subject.Prompt):
    gate = subject.worker_lock if os.getenv("PAIR_SAM_GPU", "1") == "1" else lock
    if not gate.acquire(blocking=gate is not lock):
        raise HTTPException(
            409,
            "SAM and Muse are configured on the same GPU. Wait for the current edit.",
        )
    try:
        with closing(sqlite3.connect(DB)) as db:
            choice = sel.choices(db).get(item.name, {})
        if item.updated != choice.get("updated", 0):
            raise HTTPException(409, "Selection changed. Reload before editing.")
        return subject.preview(
            item,
            file(item.name),
            None if item.from_original else choice.get("clean_" + item.side),
        )
    finally:
        gate.release()


@app.get("/subject/{token}/{folder}/{name}")
def subject_image(token: str, folder: str, name: str):
    buf = io.BytesIO()
    subject.mask(file(folder + "/" + name), token, preview=True).save(buf, format="PNG")
    return Response(buf.getvalue(), media_type="image/png")


@app.get("/subject-map/{token}/{folder}/{name}")
def subject_map(token: str, folder: str, name: str):
    # One byte per pixel avoids canvas color management changing a threshold.
    path = subject.asset(file(folder + "/" + name), token, preview=True)
    with Image.open(path) as image:
        headers = {"X-Mask-Size": f"{image.width}x{image.height}"}
        if "sam_iou" in image.info:
            headers["X-SAM-IoU"] = image.info["sam_iou"]
        return Response(
            image.convert("L").tobytes(),
            headers=headers,
            media_type="application/octet-stream",
        )


@app.post("/erase")
def erase(item: cleanup.Mask):
    device = cleanup.lama_device()
    # Serialize GPU 1 work with individual SAM calls, not the entire Muse batch.
    gate = subject.worker_lock if device == "cuda:1" else lock
    if not gate.acquire(blocking=gate is not lock):
        raise HTTPException(409, "LaMa shares Muse's GPU. Wait for drafting to finish.")
    try:
        with closing(sqlite3.connect(DB)) as db:
            choice = sel.choices(db).get(item.name, {})
        if item.updated != choice.get("updated", 0):
            raise HTTPException(409, "Selection changed. Reload before editing.")
        if item.side is None:
            # Legacy single-cleanup editor. Never mix two independent versions.
            tokens = {choice.get("clean_ref"), choice.get("clean_target")} - {None}
            if len(tokens) > 1:
                raise HTTPException(
                    409, "Reload the editor to choose which role to erase."
                )
            base = next(iter(tokens), None)
        else:
            base = None if item.from_original else choice.get("clean_" + item.side)
        return cleanup.preview(item, file(item.name), base, device=device)
    finally:
        gate.release()


@app.get("/editor")
def index():
    return FileResponse(HERE / "index.html")


@app.get("/generation")
def generation():
    return FileResponse(HERE / "generation.html")


@app.get("/test_panel.js")
def test_panel_script():
    return FileResponse(HERE / "test_panel.js")


@app.get("/ui.js")
def script():
    return FileResponse(HERE / "ui.js")


@app.get("/ui.css")
def css():
    return FileResponse(HERE / "ui.css")


def inventory():
    return {
        folder: [
            f"{folder}/{p.name}"
            for p in sorted((SOURCE / folder).glob("*"))
            if p.suffix.lower() in (".jpg", ".jpeg", ".webp", ".png")
            and p.is_file()
            and not p.name.startswith(".")
            and p.resolve() == p
        ]
        for folder in STYLES
    }


def file(name):
    if name not in inventory().get(name.partition("/")[0], []):
        raise HTTPException(404, "Select an existing source image.")
    return SOURCE / name


@app.get("/image/{folder}/{name}")
def image(folder: str, name: str):
    return FileResponse(file(folder + "/" + name))


@app.get("/")
def select_images():
    return FileResponse(HERE / "select.html")


@app.get("/favicon.ico")
def icon():
    return FileResponse(HERE / "icon.svg", media_type="image/svg+xml")


@app.get("/select.js")
def selection_js():
    return FileResponse(HERE / "select.js")


@app.get("/subject.js")
def subject_js():
    return FileResponse(HERE / "subject.js")


@app.get("/select.css")
def selection_css():
    return FileResponse(HERE / "select.css")


@app.get("/crop/{side}/{folder}/{name}")
def view_crop(
    side: str,
    folder: str,
    name: str,
    v: int | None = None,
    full: bool = False,
    cutout: bool | None = None,
):
    if side not in ("ref", "target"):
        raise HTTPException(404)
    key = folder + "/" + name
    path = file(key)
    with closing(sqlite3.connect(DB)) as db:
        choice = sel.choices(db).get(key, {})
        if v is not None and v != choice.get("updated", 0):
            raise HTTPException(409, "Image changed. Refresh this page.")
        box = sel.view(choice, side, cutout)
        if full and isinstance(box, dict):
            box["box"] = None
    if not box:
        return FileResponse(path)
    buf = io.BytesIO()
    sel.crop(path, box).save(buf, format="PNG")
    return Response(buf.getvalue(), media_type="image/png")


def running():
    return (
        subprocess.run(
            ["systemctl", "--user", "is-active", "--quiet", UNIT], check=False
        ).returncode
        == 0
    )


def records(db):
    options = sel.choices(db)
    return [
        {
            "ref": r,
            "variant": key,
            "focus": "auto" if protected else focus or "auto",
            "selected": sel.allowed(options, r, "ref")
            and sel.allowed(options, t, "target"),
            "target": t,
            "doc": json.loads(doc),
            "protected": bool(protected),
            "approved": bool(a),
            "updated": u,
        }
        for r, t, key, doc, a, u, focus, protected in db.execute(
            """SELECT ref,target,variant,doc,approved,updated,focus,original_doc IS NOT NULL
               FROM reviews LEFT JOIN draft_focus USING(ref,target,variant)
               LEFT JOIN protected_drafts USING(ref,target,variant) ORDER BY updated DESC"""
        )
        if key in sel.variants(options, r, t)
        and sel.allowed(options, r, "ref", True)
        and sel.allowed(options, t, "target", True)
    ]


@app.get("/state")
def state():
    with closing(sqlite3.connect(DB)) as db:
        return {
            "images": inventory(),
            "styles": STYLES,
            "pairs": records(db),
            "choices": sel.choices(db),
            "fixed": dict(db.execute("SELECT folder,name FROM fixed_refs")),
            "running": running(),
            "muse_backend": "vLLM · Muse Glimmer 1.5 NVFP4 · DFlash-2",
            "splits": dict(db.execute("SELECT * FROM splits")),
        }


class Edit(BaseModel):
    ref: str
    target: str
    doc: dict | None = None
    note: str = Field(default="", max_length=1500)
    approved: bool = False
    updated: int = 0
    variant: str = sel.FULL
    focus: str = "auto"
    magic_prompt: bool = True
    confirm_manual_edit: bool = False

    def paths(self):
        if self.focus not in FOCUS:
            raise HTTPException(400, "Choose a valid comparison focus.")
        a, b = file(self.ref), file(self.target)
        if a.parent != b.parent:
            raise HTTPException(400, "Choose images of the same character.")
        return a, b


@app.post("/save")
def save(edit: Edit):
    edit.paths()
    try:
        doc = normalize(edit.doc)
    except ValueError as exc:
        raise HTTPException(400, str(exc))
    with closing(sqlite3.connect(DB)) as db, db:
        db.execute("BEGIN IMMEDIATE")
        opts = sel.choices(db)
        sel.check_pair(opts, edit.ref, edit.target, edit.variant)
        key = (edit.ref, edit.target, edit.variant)
        old = db.execute(
            "SELECT updated,doc FROM reviews WHERE ref=? AND target=? AND variant=?",
            key,
        ).fetchone()
        if (old[0] if old else 0) != edit.updated:
            raise HTTPException(
                409, "This pair changed in another tab. Copy your edits and reload."
            )
        protected = sel.protected(db, *key)
        if (
            protected
            and (not old or json.loads(old[1]) != doc)
            and not edit.confirm_manual_edit
        ):
            raise HTTPException(
                409, "Confirm the manual changes to this protected draft."
            )
        version = time.time_ns() // 1000
        if old:
            db.execute(
                "UPDATE reviews SET doc=?,approved=?,updated=? WHERE ref=? AND target=? AND variant=?",
                (compact(doc), edit.approved, version, *key),
            )
        else:
            db.execute(
                "INSERT INTO reviews VALUES (?,?,?,?,?,?)",
                (*key, compact(doc), edit.approved, version),
            )
        if not protected:
            db.execute(
                "INSERT OR REPLACE INTO draft_focus VALUES (?,?,?,?)",
                (*key, edit.focus),
            )
    return {
        "ref": edit.ref,
        "variant": edit.variant,
        "focus": "auto" if protected else edit.focus,
        "selected": sel.allowed(opts, edit.ref, "ref")
        and sel.allowed(opts, edit.target, "target"),
        "target": edit.target,
        "doc": doc,
        "protected": protected,
        "approved": edit.approved,
        "updated": version,
    }


@app.post("/split/{folder}/{holdout}")
def split(folder: str, holdout: bool):
    if folder not in STYLES:
        raise HTTPException(400, "Unknown folder")
    with closing(sqlite3.connect(DB)) as db, db:
        db.execute("UPDATE splits SET holdout=? WHERE folder=?", (holdout, folder))
    return {"ok": True}


def prepare_muse_gpu():
    """Run after earlier Image Studio jobs, before reserving GPU 0 for Muse."""
    from gradio_client import Client

    try:
        with closing(
            Client(
                "http://127.0.0.1:7860/",
                token=False,
                verbose=False,
                download_files=False,
                httpx_kwargs={"timeout": 180, "trust_env": False},
            )
        ) as studio:
            if studio.predict(api_name="/prepare_pairs") != "ready":
                raise RuntimeError("Unexpected Image Studio response")
    except Exception as exc:
        raise HTTPException(
            503,
            "Image Studio could not release GPU 0. Check port 7860 and any active generation.",
        ) from exc


def wake():
    ensure_muse()
    analysis_cache.configure(WORK, MUSE)


def ensure_muse():
    if os.getenv("PAIR_SAM_GPU", "1") != "1":
        subject.stop()
    if not running():
        if muse_server.port_busy():
            raise HTTPException(
                503,
                "Port 8000 is already occupied outside muse15-dflash. Check the local server before starting Muse.",
            )
        prepare_muse_gpu()
        subprocess.run(
            [
                "systemd-run",
                "--user",
                "--collect",
                "--unit=" + UNIT,
                "--working-directory=" + str(HERE),
                str(HERE / "start-muse.sh"),
            ],
            check=True,
        )
    # vLLM's systemd unit becomes active before model loading and CUDA graph
    # capture finish. Also wait when reconnecting after a Pair Studio restart.
    deadline = time.monotonic() + 600
    while time.monotonic() < deadline:
        try:
            muse_server.metadata(MUSE)
            return
        except (TypeError, KeyError, ValueError) as exc:
            raise HTTPException(
                503,
                "Expected Muse Glimmer 1.5 NVFP4 at port 8000. Check the model and context.",
            ) from exc
        except OSError:
            if not running():
                break
            time.sleep(1)
    raise HTTPException(
        503, "Muse vLLM could not start. Check GPU 0 and the muse15-dflash service log."
    )


@app.post("/suggest")
def propose(edit: Edit):
    a, b = edit.paths()
    with closing(sqlite3.connect(DB)) as db:
        sel.check_pair(sel.choices(db), edit.ref, edit.target, edit.variant)
        if sel.protected(db, edit.ref, edit.target, edit.variant):
            raise HTTPException(409, "This manual draft is protected from Muse.")
    if not lock.acquire(False):
        raise HTTPException(409, "Muse is working on another revision.")
    try:
        wake()
        return suggest(
            *sel.prepare(a, b, edit.variant),
            edit.doc,
            comparison_note(
                edit.note, edit.focus, edit.variant, edit.ref == edit.target
            ),
            on_stage=batch.set_stage,
            **library.hints(edit.ref, edit.target, edit.variant),
            **({} if edit.magic_prompt else {"magic_prompt": False}),
        )
    except MagicError as exc:
        raise HTTPException(503, str(exc)) from exc
    except (ValueError, KeyError, TypeError, IndexError) as exc:
        raise HTTPException(
            422,
            f"Muse returned an invalid caption. Your draft is unchanged. {str(exc)[:130]}",
        )
    except (OSError, subprocess.SubprocessError):
        raise HTTPException(
            503,
            "Muse could not process this request. Check GPU memory or shorten the prompt and retry.",
        )
    finally:
        batch.set_stage("")
        lock.release()


@app.get("/draft/status")
def draft_status():
    return {"stage": batch.stage}


@app.post("/unload")
def unload():
    if not lock.acquire(False):
        raise HTTPException(409, "Wait for the current edit to finish.")
    try:
        if running():
            try:
                muse_server.metadata()
                idle = muse_server.idle()
            except (OSError, KeyError, ValueError, TypeError, IndexError) as exc:
                raise HTTPException(
                    409,
                    "Cannot verify that the shared Muse server is idle. Retry after startup.",
                ) from exc
            if not idle:
                raise HTTPException(409, "Muse is serving another request. Wait for it to finish.")
            subprocess.run(["systemctl", "--user", "stop", UNIT], check=True)
        return {"ok": True}
    finally:
        lock.release()


@app.post("/export")
def export():
    with closing(sqlite3.connect(DB)) as db:
        db.execute("BEGIN")
        splits = dict(db.execute("SELECT * FROM splits"))
        approved = [r for r in records(db) if r["approved"]]
    if not approved:
        raise HTTPException(400, "Approve a pair before exporting.")
    rows = []
    for row in approved:
        target = json.loads(row["variant"])[1]
        # A cutout caption describes a different result. Do not silently
        # substitute the scene or alter the saved approval.
        if (
            not splits[row["ref"].split("/")[0]]
            and isinstance(target, dict)
            and "cutout" in target
        ):
            continue
        rows.append(row)
    if not rows:
        raise HTTPException(400, "Training needs an approved pair with a scene target.")
    dest = WORK / "exports"
    dest.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest) as tmp:
        out = Path(tmp) / "data"
        manifest = []
        for i, row in enumerate(rows, 1):
            a, b = Edit(**row).paths()
            folder = a.parent.name
            group = "holdout" if splits[folder] else "train"
            base = out / group / folder
            stem = f"{folder}-{i:04d}"
            for (p, sub), box in zip(
                [(a, "references"), (b, "targets")], json.loads(row["variant"])
            ):
                (base / sub).mkdir(exist_ok=True, parents=True)
                if box:
                    sel.crop(p, box).save(base / sub / (stem + ".png"))
                else:
                    shutil.copyfile(p, base / sub / (stem + p.suffix))
                if isinstance(box, dict) and "cutout" in box:
                    extras = base / "cutouts" / sub
                    extras.mkdir(exist_ok=True, parents=True)
                    sel.crop(p, box, transparent=True).save(extras / (stem + ".png"))
            (base / "targets" / (stem + ".txt")).write_text(
                compact(normalize(row["doc"]))
            )
            manifest.append(
                {**row, "id": stem, "split": group, "style": STYLES[folder]}
            )
        final = dest / (time.strftime("%Y%m%d-%H%M%S") + "-" + Path(tmp).name[-5:])
        (out / "manifest.json").write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False)
        )
        datasets = [
            {
                "folder_path": str(final / "train" / d.name / "targets"),
                "control_path_1": str(final / "train" / d.name / "references"),
                "caption_ext": "txt",
                "shuffle_tokens": False,
                "caption_dropout_rate": 0,
                "token_dropout_rate": 0,
            }
            for d in sorted((out / "train").glob("char-*"))
        ]
        (out / "datasets.json").write_text(json.dumps(datasets, indent=2))
        out.rename(final)
    return {
        "path": str(final),
        "count": len(rows),
        "skipped": len(approved) - len(rows),
    }


batch = Queue(DB, inventory, file, wake, lock)
library = descriptions.install(app, WORK, SOURCE, inventory, wake, lock)
batch.library = library


class FixedReference(BaseModel):
    name: str
    enabled: bool


@app.post("/fixed")
def fixed_reference(item: FixedReference):
    folder = file(item.name).parent.name
    with batch.mutex, closing(sqlite3.connect(DB)) as db, db:
        if batch.active:
            raise HTTPException(409, "Pause the batch before changing references.")
        db.execute("BEGIN IMMEDIATE")
        if item.enabled:
            if not sel.allowed(sel.choices(db), item.name, "ref"):
                raise HTTPException(409, "Select the Reference role first.")
            db.execute(
                "INSERT OR REPLACE INTO fixed_refs VALUES(?,?)", (folder, item.name)
            )
        else:
            db.execute("DELETE FROM fixed_refs WHERE name=?", (item.name,))
        return dict(db.execute("SELECT folder,name FROM fixed_refs"))


@app.post("/selection")
def assign(item: sel.Selection | sel.SharedSelection):
    if isinstance(item, sel.SharedSelection):
        saved = batch.assign(item.split())
        return item.model_copy(update={"updated": saved.updated})
    saved = batch.assign(item)
    if not ({"clean_ref", "clean_target"} & item.model_fields_set):
        return saved.model_dump(exclude={"clean_ref", "clean_target"})
    return saved


app.get("/batch/preview")(batch.preview)
app.post("/batch/start")(batch.start)
app.get("/batch/status")(batch.status)
app.post("/batch/pause")(batch.pause)


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=PORT, access_log=False)
