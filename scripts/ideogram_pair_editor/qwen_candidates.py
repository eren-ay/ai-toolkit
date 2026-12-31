"""Resumable blind review. Keep drafts, renders and human votes separate from training pairs."""

import hashlib
import json
import secrets
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import muse_server
from qwen_pairs import (
    canvas,
    digest,
    pe,
    read_rgb,
    require,
    save_json,
    validate_caption,
)
from qwen_turbo import MODEL, api, reference, render, upload

FOLDER = "turbo-review-v1"
STRATEGIES = {
    "Balanced": "",
    "Identity": (
        "Prioritize identity. State which visible facial features remain consistent across "
        "the references and which expression, gaze and head angle should change. Keep the "
        "person recognizable without copying the reference backgrounds or outfits. "
        "Do not invent obscured details."
    ),
    "Composition": (
        "Prioritize photographic composition. Specify the camera height, viewing direction, "
        "framing, relative subject size, body orientation, limb positions, spatial relationships "
        "and lighting direction. Preserve identity using the references without a long facial description."
    ),
}


def load(path):
    return json.loads(path.read_text())


def prepare(lib, row):
    require(not lib.held(row), "Holdout photo in candidate set.")
    target, refs = lib.inputs(row)
    folder = lib.root / FOLDER / row["id"]
    folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    path = folder / "set.json"
    config = {
        "key": row["id"],
        "target": row["target"],
        "refs": row["refs"],
        "portrait": row["portrait"],
        "hashes": [digest(p) for p in [target, *refs]],
        "seed": 0,
        "model": MODEL,
        "size": list(canvas(target, 1)),
        "strategies": STRATEGIES,
    }
    if path.exists():
        saved = load(path)
        require(
            all(saved[k] == v for k, v in config.items()), "Review inputs changed.", 409
        )
    else:
        order = list(STRATEGIES)
        secrets.SystemRandom().shuffle(order)
        save_json(path, dict(config, order=order))
    return folder, target, refs


def draft(folder, target, refs, name):
    start = time.monotonic()
    payload = pe.payload_for(
        "",
        [read_rgb(p) for p in refs],
        0,
        target=read_rgb(target),
        emphasis=STRATEGIES[name],
    )
    for attempt in range(3):
        try:
            doc, usage = pe.complete(payload, len(refs), True)
            text = validate_caption(doc["rewritten_prompt"], len(refs))
            break
        except ValueError:
            if attempt == 2:
                raise
            instruction = payload["messages"][1]["content"][-1]
            instruction["text"] += (
                " Only mention the supplied identity tags. Describe the new photograph "
                "directly without naming the source of its composition. Return valid JSON."
                if attempt == 0
                else " Keep the instruction under 250 words."
            )
    system, user = payload.pop("messages")
    save_json(
        folder / f"{name}.json",
        {
            "caption": text,
            "muse": doc,
            "instruction": user["content"][-1]["text"],
            "system_sha256": hashlib.sha256(system["content"].encode()).hexdigest(),
            "settings": payload,
            "usage": usage,
            "seconds": round(time.monotonic() - start, 3),
        },
    )


def draft_all(sets, report):
    todo = [
        (*item, name)
        for item in sets
        for name in STRATEGIES
        if not (item[0] / f"{name}.json").exists()
    ]
    if todo:
        report("Loading Muse")
        if muse_server.running():
            muse_server.wait_for_muse()
        else:
            muse_server.start_muse()
        require(muse_server.idle(), "Muse is busy.", 409)
        start = time.monotonic()
        total = len(sets) * len(STRATEGIES)
        with ThreadPoolExecutor(max_workers=16) as pool:
            jobs = {pool.submit(draft, *args): args for args in todo}
            for done, future in enumerate(as_completed(jobs), total - len(todo) + 1):
                future.result()
                report(
                    f"Muse · {done}/{total} prompts",
                    muse_seconds=round(time.monotonic() - start, 2),
                )
    for folder, _, _ in sets:
        texts = {
            load(folder / f"{n}.json")["caption"].strip().casefold() for n in STRATEGIES
        }
        require(len(texts) == 3, "Duplicate captions. Check the draft set.", 409)


def render_all(sets, report):
    total = len(sets) * len(STRATEGIES)
    count = sum(
        (folder / f"{name}.png").exists()
        for folder, _, _ in sets
        for name in STRATEGIES
    )
    if count == total:
        report("Complete")
        return
    require(not any(api("/queue").json().values()), "Image worker busy.", 409)
    report(
        "Switching from Muse to Qwen Turbo"
        if muse_server.running()
        else "Preparing Qwen Turbo"
    )
    muse_server.stop_idle()
    start = time.monotonic()
    for folder, _, refs in sets:
        pending = [n for n in STRATEGIES if not (folder / f"{n}.png").exists()]
        if not pending:
            continue
        config = load(folder / "set.json")
        size = tuple(config["size"])
        require([digest(p) for p in refs] == config["hashes"][1:], "Reference changed.")
        names = [
            upload(reference(p, size if i == 0 else None)) for i, p in enumerate(refs)
        ]
        for name in pending:
            report(f"Qwen Turbo · Rendering {count + 1}/{total}")
            caption = validate_caption(
                load(folder / f"{name}.json")["caption"], len(refs)
            )
            seconds = render(
                caption, names, size, config["seed"], folder / f"{name}.png"
            )
            count += 1
            report(
                f"Qwen Turbo · {count}/{total} images",
                seconds=seconds,
                render_seconds=round(time.monotonic() - start, 2),
            )
    report("Complete")


def run(lib, rows):
    """Hold one lease for both phases. A restart skips every completed artifact."""
    with muse_server.render_lock():
        sets = [prepare(lib, row) for row in rows]
        base = lib.root / FOLDER
        keys = [p.name for p, _, _ in sets]
        path = base / "progress.json"
        state = load(path) if path.exists() else {}
        previous = {
            key: state.get(key, 0) for key in ("muse_seconds", "render_seconds")
        }

        def report(stage, **kw):
            for key in previous.keys() & kw.keys():
                kw[key] = round(kw[key] + previous[key], 2)
            lib.activity.update(stage)
            state.update(status=stage, **kw)
            save_json(path, state)
            print(time.strftime("%T"), state, flush=True)

        save_json(base / "queue.json", keys)
        try:
            draft_all(sets, report)
            render_all(sets, report)
        except Exception as error:
            report("Stopped · " + str(getattr(error, "detail", error))[:180])
            raise
