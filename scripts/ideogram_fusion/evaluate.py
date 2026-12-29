"""Matched inference. Reviewed captions are local copies, never sent to Pair Studio."""

from pathlib import Path
import time
import json
import argparse
from engine import Engine, DEFAULT, save_png, signature, mem


def facebox(view, face):
    if not face:
        raise ValueError(f"No face for {view['name']}")
    l, t, r, b = face
    w, h = view["size"]
    span = round(min(min(w, h), max((r - l) * 1.85, (b - t) * 1.4)))
    x = max(0, min(w - span, round((l + r - span) * 0.5)))
    y = max(0, min(h - span, round((t + b - span) * 0.5)))
    return (x, y, x + span, y + span)


class Eval:
    def __init__(self, eng):
        self.eng = eng
        self.views = eng.views
        self.regions = json.loads((eng.out / "regions.json").read_text())
        self.tasks = json.loads((eng.out / "cases.json").read_text())

    def box(self, key):
        v = self.views[key]
        return facebox(v, self.regions[v["pixels"]]["face"])

    def specs(self, names, methods, seeds=(0,)):
        for offset in seeds:
            for method in methods:
                for name in names:
                    c = self.tasks[name]
                    seed = c["seed"] + offset
                    area = c["width"] * c["height"]
                    prompt = "reviewed"
                    refs = [(c["ref"], area, None)]
                    if method == "original":
                        prompt = "original"
                    elif method == "edit":
                        pass
                    elif method in ("zoom", "portrait", "dual", "compact"):
                        key = c["ref"] if method == "zoom" else c["anchor"]
                        ref = (
                            key,
                            384**2 if method == "compact" else area,
                            self.box(key),
                        )
                        if method == "portrait":
                            refs = [ref]
                        else:
                            refs.append(ref)
                            prompt = "two"
                    else:
                        raise KeyError(method)
                    for k, _, _ in refs:
                        assert self.views[k]["side"] == "ref"
                        assert self.views[k]["name"] != self.views[c["target"]]["name"]
                    yield dict(
                        case=name,
                        method=method,
                        refs=refs,
                        caption=c[prompt],
                        seed=seed,
                        width=c["width"],
                        height=c["height"],
                    )

    def inputs(self, spec):
        import torch

        refs, grids = zip(
            *(self.eng.ref(k, area, box) for k, area, box in spec["refs"])
        )
        return torch.cat(refs), list(grids)

    def run(self, specs, label="base", adapter=None, guide=None, settings=None):
        prefix = self.eng.out / "eval" / label
        prefix.mkdir(parents=True, exist_ok=True)
        for i, s in enumerate(specs):
            started = time.monotonic()
            name = s["case"] + "-" + s["method"] + "-" + str(s["seed"])
            path = prefix / (name + ".png")
            manifest = path.with_suffix(".json")
            if path.is_file() and manifest.is_file():
                previous = json.loads(manifest.read_text())
                if (
                    signature(previous["request"]) != signature(s)
                    or previous.get("settings") != settings
                ):
                    raise FileExistsError(f"Another request used {name} in {prefix}")
                continue
            refs, grids = self.inputs(s)
            if adapter is not None:
                refs = adapter(s, refs, grids)
            callback = guide(s) if guide is not None else None
            z = self.eng.render(
                s["width"],
                s["height"],
                s["seed"],
                self.eng.text(s["caption"]),
                refs,
                grids,
                callback=callback,
            )
            save_png(self.eng.image_out(z), path)
            sec = time.monotonic() - started
            meta = dict(
                request=s,
                model=label,
                grids=grids,
                seconds=sec,
                ref_energy=float(refs.float().square().mean()),
            )
            if settings is not None:
                meta["settings"] = settings
            if callback is not None:
                meta["trace"] = callback.trace
            tmp = manifest.with_suffix(".json.tmp")
            tmp.write_text(json.dumps(meta, indent=2))
            tmp.replace(manifest)
            print(f"{i + 1}/{len(specs)} {label}/{name} {sec:.2f}s", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--cases",
        nargs="+",
        default=["fire", "add", "balcony", "cut", "street", "tree"],
    )
    parser.add_argument(
        "--methods",
        nargs="+",
        default=["original", "edit", "zoom", "dual", "compact", "portrait"],
    )
    parser.add_argument("--offsets", nargs="+", type=int, default=[0])
    parser.add_argument("--out", type=Path, default=DEFAULT)
    args = parser.parse_args()
    eng = Engine(args.out)
    ev = Eval(eng)
    specs = list(ev.specs(args.cases, args.methods, args.offsets))
    eng.prepare_text(
        [s[k] for s in ev.tasks.values() for k in ["original", "reviewed", "two"]]
    )
    eng.load()
    ev.run(specs)
    print("Finished", mem())
