import json
import subprocess
import time
from contextlib import contextmanager
from urllib.request import Request, urlopen

from backend import R, check, muse, room, running


def restore():
    subprocess.run(["bash", R / "restore.sh"], check=True, timeout=350)


@contextmanager
def exclusive(update):
    check()
    resume = False
    try:
        if running():
            muse.metadata()
            if not muse.idle():
                raise RuntimeError("Muse is busy. Try again when idle.")
            update("Unloading Muse to free GPU memory…")
            request = Request(
                "http://127.0.0.1:8676/unload",
                data=b"{}",
                headers={"X-Pair-Editor": "1"},
            )
            try:
                if not json.load(urlopen(request, timeout=110))["ok"]:
                    raise RuntimeError("Muse is still busy.")
            except OSError as exc:
                raise RuntimeError(
                    "Pair Studio could not release Muse. Check active jobs."
                ) from exc
            resume = True
        update("Waiting for free GPU memory…")
        for _ in range(15):
            if room() > 27500:
                break
            time.sleep(1)
        else:
            raise RuntimeError("GPU 0 is busy. Free the 5090 and retry.")
        check()
        yield
    finally:
        if resume:
            update("Reloading Muse and waiting for it to start…")
            restore()
