"""Local blind review API. No metrics, caption approvals or training exports."""

import threading
from pathlib import Path
from typing import Literal

from fastapi import HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

import muse_server
from qwen_candidates import FOLDER, load, run
from qwen_pairs import digest, require, save_json


class Vote(BaseModel, extra="forbid"):
    stars: int = Field(default=0, ge=0, le=5)
    decision: Literal["", "accept", "reject"] = ""
    note: str = Field(default="", max_length=1500)


class Review(BaseModel, extra="forbid"):
    version: int = Field(ge=0)
    votes: list[Vote] = Field(min_length=3, max_length=3)
    finished: bool = False


def review(folder):
    path = folder / "review.json"
    if path.exists():
        return load(path)
    return Review(version=0, votes=[Vote() for _ in range(3)]).model_dump()


def ready(folder):
    return all(
        (folder / (s + ".png")).is_file() for s in load(folder / "set.json")["order"]
    )


def worker_busy():
    # A batch can outlive a browser session or run in a separate local process.
    try:
        with muse_server.render_lock():
            return False
    except HTTPException as exc:
        if exc.status_code != 409:
            raise
        return True


def install(app, lib):
    here = Path(__file__).parent
    base = lib.root / FOLDER

    def lookup(key):
        row = lib.get(key)
        folder = base / key
        require(
            (folder / "set.json").is_file() and ready(folder), "Set is not ready.", 404
        )
        require(not lib.held(row), "Holdout photo.", 409)
        target, refs = lib.inputs(row)
        config = load(folder / "set.json")
        require(
            [digest(p) for p in [target, *refs]] == config["hashes"],
            "Inputs changed.",
            409,
        )
        return folder, config["order"]

    @app.get("/qwen/review")
    def page():
        return FileResponse(here / "qwen_review.html")

    @app.get("/qwen_review.js")
    def script():
        return FileResponse(here / "qwen_review.js")

    @app.get("/qwen_review.css")
    def css():
        return FileResponse(here / "qwen_review.css")

    @app.get("/qwen/review/list")
    def queue():
        eligible = {r["id"] for r in lib.pairs() if not lib.held(r)}
        items = []
        if (base / "queue.json").exists():
            for key in load(base / "queue.json"):
                if key not in eligible:
                    continue
                folder = base / key
                s = load(folder / "set.json")
                items.append(
                    {
                        "key": key,
                        "target": s["target"],
                        "refs": s["refs"],
                        "portrait": s["portrait"],
                        "seed": s["seed"],
                        "size": s["size"],
                        "ready": ready(folder),
                        "finished": review(folder)["finished"],
                    }
                )
        progress = (
            load(base / "progress.json") if (base / "progress.json").exists() else {}
        )
        activity = lib.activity.snapshot()
        busy = activity["busy"] or worker_busy()
        if activity.get("action") == "candidates" and activity["failed"]:
            progress = {"status": activity["status"]}
        if not busy and progress.get("status", "").startswith(
            ("Loading", "Qwen Turbo", "Muse ·", "Switching", "Preparing")
        ):
            progress = {"status": "Interrupted · Resume to continue"}
        return {
            "items": items,
            "progress": progress,
            "busy": busy,
            "more": len(items) < len(eligible),
        }

    @app.post("/qwen/review/run")
    def launch():
        with lib.lock:
            lib.idle()
            require(not worker_busy(), "GPU 0 is already busy.", 409)
            rows = [r for r in lib.pairs() if not lib.held(r)]
            require(rows, "Create a training pair first.")
            old = load(base / "queue.json") if (base / "queue.json").exists() else []
            rows.sort(
                key=lambda r: (
                    old.index(r["id"]) if r["id"] in old else len(old),
                    r["target"],
                    len(r["refs"]),
                )
            )
            lib.activity.start("Preparing blind review", "candidates")

            def worker():
                try:
                    run(lib, rows)
                    lib.activity.finish("Blind review ready")
                except Exception as exc:  # noqa: BLE001 - report background failures to the UI
                    lib.activity.finish(
                        str(getattr(exc, "detail", exc))[:240], failed=True
                    )

            threading.Thread(target=worker, daemon=True).start()
            return lib.activity.snapshot()

    @app.get("/qwen/review/{key}")
    def get(key: str):
        folder, _ = lookup(key)
        return review(folder)

    @app.get("/qwen/review/{key}/image/{slot}")
    def image(key: str, slot: int):
        require(0 <= slot < 3, "Invalid slot.", 404)
        folder, order = lookup(key)
        return FileResponse(
            folder / (order[slot] + ".png"), headers={"Content-Disposition": "inline"}
        )

    @app.get("/qwen/review/{key}/prompts")
    def reveal(key: str):
        folder, order = lookup(key)
        require(review(folder)["finished"], "Finish rating all three first.", 409)
        return [
            {"strategy": n, "caption": load(folder / (n + ".json"))["caption"]}
            for n in order
        ]

    @app.post("/qwen/review/{key}")
    def save(key: str, change: Review):
        with lib.lock:
            folder, _ = lookup(key)
            current = review(folder)
            require(
                change.version == current["version"],
                "Ratings changed in another tab. Reload first.",
                409,
            )
            if change.finished:
                require(
                    all(v.decision for v in change.votes),
                    "Accept or reject each candidate.",
                )
            change.version += 1
            save_json(folder / "review.json", change.model_dump())
            return change
