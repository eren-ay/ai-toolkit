"""Local, rebuildable observations only. Never store pixels or pair instructions."""

import hashlib
import json
import logging
import os
import sqlite3
import urllib.request
from collections import Counter
from contextlib import closing
from pathlib import Path

import muse_server

LOG = logging.getLogger("uvicorn.error")
HERE = Path(__file__).resolve().parent


def digest(data):
    return hashlib.sha256(data).hexdigest()


def pixels(image):
    return f"{image.mode}:{image.width}x{image.height}:{digest(image.tobytes())}"


def revision(*paths):
    """Pin deployed files without reading gigabytes of model weights."""
    stamps = []
    for path in paths:
        path = path.resolve()
        info = path.stat()
        stamps.append((str(path), info.st_size, info.st_mtime_ns, info.st_ino))
    return digest(json.dumps(stamps).encode())


class Cache:
    def __init__(self, path=None, muse=None, sam=None):
        self.path = path
        self.detail_slots = 1
        self.versions = {"muse": muse, "sam": sam}
        self.hits = Counter()
        self.misses = Counter()
        if path:
            with closing(sqlite3.connect(path)) as db:
                db.execute(
                    "CREATE TABLE IF NOT EXISTS observations "
                    "(model TEXT, version TEXT, view TEXT, tag TEXT, value TEXT, "
                    "PRIMARY KEY(model,version,view,tag)) WITHOUT ROWID"
                )

    def stats(self):
        return {
            model: {"hits": self.hits[model], "misses": self.misses[model]}
            for model in self.versions
        }

    def read(self, model, view, tags):
        if not self.versions[model]:
            return {}
        try:
            with closing(sqlite3.connect(self.path, timeout=1)) as db:
                found = {
                    tag: json.loads(value)
                    for tag, value in db.execute(
                        "SELECT tag,value FROM observations WHERE model=? AND version=? AND view=?",
                        (model, self.versions[model], view),
                    )
                    if tag in tags
                }
        except (sqlite3.Error, ValueError):
            LOG.warning("Could not read cached %s checks. Recomputing.", model)
            found = {}
        self.hits[model] += len(found)
        self.misses[model] += len(tags) - len(found)
        return found

    def write(self, model, view, values):
        if not self.versions[model]:
            return
        try:
            with closing(sqlite3.connect(self.path, timeout=1)) as db, db:
                db.executemany(
                    "INSERT OR REPLACE INTO observations VALUES(?,?,?,?,?)",
                    [
                        (
                            model,
                            self.versions[model],
                            view,
                            key,
                            json.dumps(value, allow_nan=False),
                        )
                        for key, value in values.items()
                    ],
                )
        except (sqlite3.Error, ValueError, TypeError):
            LOG.warning(
                "Could not cache %s checks. Continuing without saving them.", model
            )


# Only the Pair Studio service opts in. Standalone tests and comparisons stay cold.
current = Cache()


def configure(work, endpoint):
    """Called under the inference lock once at the start of a batch or revision."""
    global current
    current = Cache()
    import sapiens_analysis

    sapiens_analysis.counts.update(hits=0, misses=0)
    muse = None
    slots = 1
    try:
        model = muse_server.metadata(endpoint)
        root = Path(model["root"])
        with urllib.request.urlopen(endpoint + "/version", timeout=3) as response:
            version = json.load(response)["version"]
        files = [
            muse_server.LAUNCHER,
            HERE / "start-muse.sh",
            root / "config.json",
            root / "chat_template.jinja",
            root / "tokenizer.json",
            *sorted(root.glob("*.safetensors")),
        ]
        muse = digest(
            json.dumps(
                [endpoint, model["id"], str(root), version, revision(*files)]
            ).encode()
        )
        # Four server sequences, with up to three concurrent detail requests.
        slots = min(3, max(1, int(os.getenv("PAIR_MUSE_SLOTS", "3"))))
    except (OSError, ValueError, KeyError, TypeError):
        LOG.warning("Muse configuration unavailable. Skipping Muse cache.")
    try:
        current = Cache(work / "review.analysis.sqlite3", muse)
        current.detail_slots = slots
    except sqlite3.Error:
        LOG.warning("Analysis cache unavailable. Running without it.")
