"""One local inference stream, with durable per-pair checkpoints in reviews."""

import json
import logging
import sqlite3
import subprocess
import threading
import time
from contextlib import closing
from typing import Literal

from fastapi import HTTPException
from pydantic import BaseModel, Field

import analysis_cache
import detail_views
import sapiens_analysis
import selection as sel
import visual
from muse import compact, comparison_note, normalize, suggest


class RequestBatch(BaseModel):
    preview: list[dict]
    count: Literal[1, 4, 5, 6] = 1
    folder: str = ""
    action: Literal["scan", "drafts", "pilot"] = "drafts"
    note: str = Field(default="", max_length=1000)
    magic_prompt: bool = True


class Queue:
    def __init__(self, database, inventory, file, wake, inference_lock):
        self.db = database
        self.library = None
        self.inventory = inventory
        self.file = file
        self.wake = wake
        self.gpu = inference_lock
        self.mutex = threading.RLock()
        self.cancel = threading.Event()
        self.active = False
        self.entries = []
        self.action = "drafts"
        self.folder = ""
        self.count = 1
        self.magic_prompt = True
        self.error = ""
        self.stage = ""

    def set_stage(self, label):
        with self.mutex:
            self.stage = label

    def status(self):
        with self.mutex:
            return {
                "running": self.active,
                "sapiens_size": sapiens_analysis.SIZE,
                "stage": self.stage,
                "action": self.action,
                "folder": self.folder,
                "count": self.count,
                "magic_prompt": self.magic_prompt,
                "analysis_cache": {
                    **analysis_cache.current.stats(),
                    "sapiens": dict(sapiens_analysis.counts),
                },
                "detail_slots": analysis_cache.current.detail_slots,
                "stopping": self.active and self.cancel.is_set(),
                "entries": [dict(row) for row in self.entries],
                "error": self.error,
            }

    def preview(self, count: int = 1, folder: str = ""):
        with closing(sqlite3.connect(self.db)) as db:
            db.execute("BEGIN")
            images = self.inventory()
            if folder:
                if folder not in images:
                    raise HTTPException(400, "Choose an existing character.")
                images = {folder: images[folder]}
            if count == 1:
                groups = sel.plan(db, images)
            elif count not in (4, 5, 6):
                raise HTTPException(400, "Choose 4, 5 or 6 visual matches.")
            else:
                groups = visual.plan(
                    db, self.db, images, self.file, count, self.library
                )
            return sel.expand_versions(db, groups, images)

    def assign(self, item: sel.Selection):
        with self.mutex:
            if self.active and any(
                row["state"] in ("working", "pending")
                and item.name in (row.get("ref"), row.get("target"), row.get("name"))
                for row in self.entries
            ):
                raise HTTPException(
                    409,
                    "This image is queued for drafting. Wait for its last pair or pause the batch before applying changes.",
                )
            with closing(sqlite3.connect(self.db)) as db, db:
                return sel.change(db, item, self.file(item.name))

    def start(self, request: RequestBatch):
        with self.mutex:
            if self.active:
                raise HTTPException(409, "A batch is already running.")
            groups = self.preview(request.count, request.folder)
            if groups != request.preview:
                raise HTTPException(
                    409, "Images or drafts changed. Reopen the batch preview."
                )
            rows = [
                dict(row, state="pending")
                for group in groups
                for row in group["entries"]
                if row["state"] == "new"
            ]
            missing = [
                dict(item, state="pending", target=item["name"])
                for g in groups
                for item in g.get("scan", [])
            ]
            if request.action == "scan":
                rows = missing
            elif missing:
                raise HTTPException(409, "Analyze the selected images before drafting.")
            elif request.action == "pilot":
                rows = visual.pilot(rows)
            if not rows:
                raise HTTPException(400, "No new images or pairs to process.")
            if not self.gpu.acquire(False):
                raise HTTPException(
                    409, "Muse is busy. Wait for the current request to finish."
                )
            self.action = request.action
            self.count = request.count
            self.folder = request.folder
            self.magic_prompt = request.magic_prompt
            self.entries = rows
            self.active = True
            self.error = ""
            self.cancel.clear()
            threading.Thread(target=self.run, args=(request.note,), daemon=True).start()
            return self.status()

    def pause(self):
        with self.mutex:
            self.cancel.set()
            return self.status()

    def generate(self, row, note):
        r, t, k = row["ref"], row["target"], row["variant"]
        # A manual draft may have arrived while the row was queued.
        with closing(sqlite3.connect(self.db)) as db:
            if sel.protected(db, r, t, k):
                return "saved"
        note = comparison_note(note, row.get("focus", "auto"), k, r == t)
        a, b = sel.prepare(self.file(r), self.file(t), k)
        options = {} if self.magic_prompt else {"magic_prompt": False}
        if self.library:
            options.update(self.library.hints(r, t, k))
        try:
            result = normalize(
                suggest(a, b, None, note, on_stage=self.set_stage, **options)
            )
        except (ValueError, TypeError, KeyError, IndexError):
            result = normalize(
                suggest(
                    a,
                    b,
                    None,
                    note + " Use short entries and concise JSON.",
                    on_stage=self.set_stage,
                    **options,
                )
            )
        with closing(sqlite3.connect(self.db)) as db, db:
            db.execute("BEGIN IMMEDIATE")
            sel.check_pair(sel.choices(db), r, t, k, manual=False)
            cursor = db.execute(
                "INSERT OR IGNORE INTO reviews VALUES(?,?,?,?,0,?)",
                (r, t, k, compact(result), time.time_ns() // 1000),
            )
            if cursor.rowcount:
                db.execute(
                    "INSERT OR REPLACE INTO draft_focus VALUES(?,?,?,?)",
                    (r, t, k, row.get("focus", "auto")),
                )
                return "draft"
            return "saved"

    def prefetch(self):
        """Analyze each role-specific edit once, at most 32 frames in RAM."""
        seen = set()
        pending = []
        for row in self.entries:
            if self.cancel.is_set():
                return
            if self.action == "scan":
                views = [(row["name"], row["view"])]
            else:
                views = zip([row["ref"], row["target"]], json.loads(row["variant"]))
            for name, view in views:
                key = (name, compact(view))
                if key in seen:
                    continue
                seen.add(key)
                frame = detail_views.frame(sel.crop(self.file(name), view))
                if min(frame.size) >= 256:
                    pending.append(frame)
                if len(pending) == 32:
                    sapiens_analysis.analyze(pending)
                    pending.clear()
        if pending and not self.cancel.is_set():
            sapiens_analysis.analyze(pending)

    def run(self, note):
        try:
            self.wake()
            self.set_stage(f"{sapiens_analysis.LABEL} · Preparing image analysis")
            try:
                self.prefetch()
            except (
                OSError,
                ValueError,
                KeyError,
                subprocess.SubprocessError,
                HTTPException,
            ) as exc:
                logging.getLogger("uvicorn.error").warning("Skipping prefetch: %s", exc)
            consecutive = 0
            for row in self.entries:
                with self.mutex:
                    if self.cancel.is_set():
                        break
                    row["state"] = "working"
                try:
                    if consecutive and self.magic_prompt and self.action != "scan":
                        # A failed expansion may have left Magic Prompt resident.
                        self.wake()
                    if self.action == "scan":
                        visual.analyze(
                            self.db, self.file(row["name"]), row["view"], row["key"]
                        )
                        result = "analyzed"
                    else:
                        result = self.generate(row, note)
                    consecutive = 0
                except Exception as exc:  # noqa: BLE001 - surface worker failures in the UI
                    result = "failed"
                    consecutive += 1
                    with self.mutex:
                        row["error"] = str(exc)[:160] or "No response from Muse."
                with self.mutex:
                    self.stage = ""
                    row["state"] = result
                    if consecutive >= 3:
                        self.error = "Paused after three consecutive errors. Check Muse and retry."
                        break
        except Exception as exc:  # noqa: BLE001 - surface worker failures in the UI
            with self.mutex:
                self.error = str(exc)[:180] or "Muse failed to start."
        finally:
            with self.mutex:
                self.active = False
                self.gpu.release()
