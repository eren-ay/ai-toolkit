"""Run the benchmark face pass with a single case in an isolated output directory."""

import json
import os
import sys
from pathlib import Path

root = Path(os.environ["R"])
sys.path.insert(0, str(root))
import second as s

job = Path(sys.argv[1]).resolve()
s.R = job
s.cases = json.loads((job / "scenes.json").read_text())
s.models = json.loads((job / "models.json").read_text())
assert len(s.cases) == len(s.models) == 1
model = next(iter(s.models))
src = job / "hi" / model / "custom.png"


def verify():
    assert not s.render.plan(s.models, s.cases, job / "hi")


def tasks():
    yield model, s.cases[0], src, job / "hi_detail" / model / "custom.png"


s.verify = verify
s.tasks = tasks
s.scan()
s.main()
