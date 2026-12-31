"""The shared, loopback-only Muse Glimmer 1.5 service on GPU 0."""

import fcntl
import json
import os
import subprocess
import time
import urllib.request
from contextlib import closing, contextmanager
from pathlib import Path

from fastapi import HTTPException

HERE = Path(__file__).resolve().parent

MUSE = "http://127.0.0.1:8000"
UNIT = "muse15-dflash"
MODEL = "muse"
CONTEXT = 32768
MAX_IMAGES = 17  # 16 Qwen references plus an optional private caption target.
LAUNCHER = Path("/ssd1/projects/vllm/serve_muse15_nightly.sh")
SNAPSHOTS = Path(
    "/ssd1/.cache/huggingface/hub/models--Bzzimmy--Muse-Glimmer-1.5-30B-NVFP4-Uncensored/snapshots"
)


def metadata(endpoint=MUSE):
    with urllib.request.urlopen(endpoint + "/v1/models", timeout=3) as response:
        models = json.load(response)["data"]
    model = next((m for m in models if m.get("id") == MODEL), None)
    if (
        not model
        or model.get("owned_by") != "vllm"
        or Path(model["root"]).parent != SNAPSHOTS
    ):
        raise ValueError("Port 8000 does not serve the expected Muse 1.5 NVFP4 model.")
    if int(model["max_model_len"]) < CONTEXT:
        raise ValueError("Expected the 32K Muse context on port 8000.")
    return model


def idle():
    """Reject handoff if another client has queued or active requests."""
    required = {"vllm:num_requests_running", "vllm:num_requests_waiting"}
    seen = set()
    with urllib.request.urlopen(MUSE + "/metrics", timeout=3) as response:
        for line in response.read().decode().splitlines():
            metric = line.partition("{")[0]
            if metric in required:
                if float(line.split("}", 1)[1].split()[0]) != 0:
                    return False
                seen.add(metric)
    return seen == required


def port_busy():
    """Never launch a second engine over an unrelated local server."""
    import socket

    with socket.socket() as sock:
        sock.settimeout(1)
        return sock.connect_ex(("127.0.0.1", 8000)) == 0


@contextmanager
def render_lock():
    """Reserve the 5090 for a renderer process or a cold Muse start."""
    runtime = Path(os.environ.get("XDG_RUNTIME_DIR", f"/run/user/{os.getuid()}"))
    with (runtime / "pair-studio-render.lock").open("a") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise HTTPException(
                409, "GPU 0 is busy with Pair Studio. Wait for the current request."
            ) from exc
        yield


def running():
    return (
        subprocess.run(
            ["systemctl", "--user", "is-active", "--quiet", UNIT], check=False
        ).returncode
        == 0
    )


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


def ensure_muse():
    if not running():
        with render_lock():
            return start_muse()
    wait_for_muse()


def start_muse(*, prepare_gpu=None):
    """Called under render_lock. Image Studio already owns its Gradio queue
    and must release its models locally instead of waiting on /prepare_pairs.
    """
    if port_busy():
        raise HTTPException(
            503,
            "Port 8000 is already occupied outside muse15-dflash. Check the local server before starting Muse.",
        )
    if prepare_gpu is None:
        prepare_muse_gpu()
    else:
        prepare_gpu()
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
    wait_for_muse()


def wait_for_muse():
    # vLLM's systemd unit becomes active before model loading and CUDA graph
    # capture finish. Also wait when reconnecting after a Pair Studio restart.
    deadline = time.monotonic() + 600
    while time.monotonic() < deadline:
        try:
            metadata(MUSE)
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


def stop_idle():
    if running():
        try:
            metadata()
            available = idle()
        except (OSError, KeyError, ValueError, TypeError, IndexError) as exc:
            raise HTTPException(
                409,
                "Cannot verify that the shared Muse server is idle. Retry after startup.",
            ) from exc
        if not available:
            raise HTTPException(
                409, "Muse is serving another request. Wait for it to finish."
            )
        subprocess.run(["systemctl", "--user", "stop", UNIT], check=True)
