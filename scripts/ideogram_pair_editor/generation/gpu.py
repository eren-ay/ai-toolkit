"""Switch GPU 0 on demand. No model is restarted at the end of a job."""

import json
import subprocess
import time
from contextlib import contextmanager
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from fastapi import HTTPException

import muse_server as muse


def check():
    def api(route):
        return json.load(urlopen("http://127.0.0.1:8675/api/" + route, timeout=5))

    if any(
        "0" in j["gpu_ids"].split(",") for j in api("jobs?only_active=true")["jobs"]
    ) or any(q["gpu_ids"] == "0" and q["is_running"] for q in api("queue")["queues"]):
        raise RuntimeError(
            "GPU 0 is reserved by the training queue. Try again after training."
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


def handoff(action):
    request = Request(
        "http://127.0.0.1:8676/" + action,
        data=b"{}",
        headers={"X-Pair-Editor": "1"},
    )
    try:
        with urlopen(request, timeout=820 if action == "wake" else 110) as response:
            if not json.load(response).get("ok"):
                raise RuntimeError("Pair Studio could not switch GPU models.")
    except HTTPError as exc:
        raise RuntimeError(
            json.load(exc).get("detail", "Model switch failed.")
        ) from exc
    except OSError as exc:
        raise RuntimeError("Could not reach Pair Studio to switch GPU models.") from exc


def request_muse(update):
    check()
    update("Starting Muse…" if not muse.running() else "Checking Muse…")
    handoff("wake")


@contextmanager
def exclusive(update):
    check()
    try:
        with muse.render_lock():
            if muse.running():
                update("Unloading idle Muse…")
            handoff("unload")
            if room() <= 27500:
                update("Releasing Image Studio models…")
                muse.prepare_muse_gpu()
            update("Waiting for free GPU memory…")
            for _ in range(15):
                if room() > 27500:
                    break
                time.sleep(1)
            else:
                raise RuntimeError("GPU 0 is busy. Free the 5090 and retry.")
            check()
            yield
    except HTTPException as exc:
        raise RuntimeError(exc.detail) from exc
