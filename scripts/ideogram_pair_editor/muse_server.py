"""The shared, loopback-only Muse Glimmer 1.5 service on GPU 0."""

import json
import urllib.request
from pathlib import Path

MUSE = "http://127.0.0.1:8000"
UNIT = "muse15-dflash"
MODEL = "muse"
CONTEXT = 32768
MAX_IMAGES = 4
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
