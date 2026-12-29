"""Register local pilots for the AI Toolkit read-only monitor, outside the queue."""

from dataclasses import asdict
import json
import os
from pathlib import Path
import re


def register(out, runs, steps, num_samples, pid=None):
    if not runs or not all(re.fullmatch(r"[A-Za-z0-9_-]{1,60}", name) for name in runs):
        raise ValueError("Use a safe run name")
    pid = pid or os.getpid()
    stat = Path(f"/proc/{pid}/stat").read_text()
    ticks = stat.rsplit(")", 1)[-1].split()[19]
    root = out / "monitor"
    root.mkdir(parents=True, exist_ok=True)
    doc = dict(
        pid=pid,
        ticks=ticks,
        steps=sorted(set(steps)),
        samples=num_samples,
        runs=[dict(name=name, recipe=asdict(cfg)) for name, cfg in runs.items()],
    )
    target = root / f"{pid}-{ticks}.json"
    temp = target.with_suffix(".tmp")
    temp.write_text(json.dumps(doc, indent=2))
    temp.replace(target)
    return target
