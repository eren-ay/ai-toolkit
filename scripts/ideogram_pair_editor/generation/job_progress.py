"""Report child-process stages without polling CUDA or parsing console logs."""

import json
import time
from threading import Lock


def report(job, status, step=None, total=None):
    # Each job has only one child at a time. Never let a failed UI update
    # interrupt an otherwise usable render.
    dest = job / "progress.json"
    tmp = dest.with_suffix(".tmp")
    try:
        tmp.write_text(json.dumps({"status": status, "step": step, "total": total}))
        tmp.replace(dest)
    except OSError:
        pass


class Activity:
    def __init__(self):
        self.lock = Lock()
        self.started = None
        self.child = None
        self.state = {"busy": False, "status": "Ready", "id": None, "failed": False}

    def start(self, status, action, job=None):
        with self.lock:
            self.started = time.monotonic()
            self.child = None
            self.state = {
                "busy": True,
                "status": status,
                "action": action,
                "failed": False,
                "id": job.name if job else None,
            }

    def update(self, status, *, child=None):
        with self.lock:
            self.state["status"] = status
            self.child = child

    def finish(self, status, *, failed=False):
        with self.lock:
            self.state.update(
                busy=False, status=status, failed=failed, elapsed=self.elapsed()
            )
            self.started = self.child = None

    def elapsed(self):
        return (
            round(time.monotonic() - self.started, 2) if self.started is not None else 0
        )

    def snapshot(self):
        with self.lock:
            data = dict(self.state)
            child = self.child
            if data["busy"]:
                data["elapsed"] = self.elapsed()
        if child is not None:
            try:
                phase = json.loads((child / "progress.json").read_text())
                data.update(
                    status=phase["status"], step=phase["step"], total=phase["total"]
                )
            except (OSError, ValueError, KeyError, TypeError):
                pass
        return data
