import fcntl
import json
import re
import secrets
import threading
import traceback
from hmac import compare_digest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

import studio_prompts as prompts
from backend import CASES, MODELS, P, description, execute, recipe, running, store
from gpu import exclusive
from job_progress import Activity


def expand(case, brief):
    with exclusive(progress):
        progress("Loading Magic Prompt and expanding the instruction…")
        try:
            return prompts.magic(case, brief)
        finally:
            progress("Unloading Magic Prompt…")
            with prompts.client() as client:
                if client.predict(api_name="/prepare_pairs") != "ready":
                    raise RuntimeError("Image Studio could not release the GPU.")


STATIC = Path(__file__).resolve().parent
HOST = "127.0.0.1:8678"
token = secrets.token_urlsafe(28)
activity = Activity()
progress = activity.update


def reserve():
    handle = (P / "gpu.lock").open("a")
    try:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        handle.close()
        return None
    return handle


def worker(j, m, c, handle, instruction=None):
    failed = False
    s = "Generation interrupted."
    try:
        if instruction is not None:
            doc = ask_muse(c, instruction, allow_start=True)
            c["prompt"] = prompts.muse.compact(doc)
        s = execute(j, m, c, progress)
    except Exception as ex:  # noqa: BLE001 - isolate job failures from the local HTTP loop
        failed = True
        (j / "error.log").write_text(traceback.format_exc())
        s = (
            str(ex)
            if isinstance(ex, (ValueError, RuntimeError))
            else "Generation failed. See the local log for " + j.name + "."
        )
        if (j / "done.json").is_file():
            s = "Image saved, but Muse could not restart. Check the local Muse service."
    finally:
        activity.finish(s, failed=failed)
        handle.close()


def records():
    rows = []
    for dest in sorted(
        (P / "runs").glob("*/done.json"), key=lambda p: p.stat().st_mtime, reverse=True
    ):
        try:
            if len(rows) >= 50 and not (dest.parent / "benchmark").exists():
                continue
            meta = json.loads(dest.read_text())
            case = json.loads((dest.parent / "scenes.json").read_text())[0]
            origin = dest.parent / "request.json"
            settings = json.loads(origin.read_text()) if origin.exists() else {}
            refs = [Path(f).stem for f in case["refs"]]
            src = next(
                (k for k, c in CASES.items() if c["refs"] == case["refs"]), "garden_r3"
            )
            template = next(
                (c for c in CASES.values() if case["prompt"] == c["prompt"]), None
            )
            text = (
                description(template)
                if template
                else json.loads(case["prompt"])["instruction_caption"][
                    "high_level_instruction"
                ]
            )
            rows.append(
                dict(
                    id=dest.parent.name,
                    seed=case["seed"],
                    prompt=settings.get("prompt", text),
                    case=settings.get("case", src),
                    refs=refs,
                    mode=settings.get("mode", "direct"),
                    task=case.get("task", "scene"),
                    caption=prompts.direct(case),
                    scene=settings.get("scene"),
                    edited=settings.get("edited", False),
                    score=settings.get("score"),
                    **meta,
                )
            )
        except (OSError, ValueError, KeyError, IndexError, TypeError):
            continue
    return rows


def ask_muse(case, brief, allow_start, mode="muse", expansion=None):
    if not running():
        if not allow_start:
            raise RuntimeError("Allow GPU access to start Muse.")
        from gpu import restore

        progress("Starting Muse and loading its weights…")
        restore()
    progress("Muse is writing the prompt from your images…")
    return prompts.draft(mode, case, brief, expansion)


def preview(mode, c, d):
    if mode == "direct":
        return prompts.direct(c)
    if mode in ("magic", "combined") and d.get("pause") is not True:
        raise ValueError("Allow an idle Muse pause for Magic Prompt.")
    handle = reserve()
    if not handle:
        raise RuntimeError("GPU busy. Wait for the current job.")
    with handle:
        try:
            activity.start("Preparing prompt…", "draft")
            expansion = None
            if mode in ("magic", "combined"):
                expansion = expand(c, d["prompt"])
            if mode == "magic":
                result = expansion
            else:
                result = ask_muse(
                    c, d["prompt"], d.get("pause") is True, mode, expansion
                )
        except Exception:
            activity.finish("Prompt creation failed.", failed=True)
            raise
        else:
            activity.finish("Prompt ready")
            return result


class Page(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def allowed(self):
        return self.headers.get("Host") == HOST and (
            self.headers.get("Sec-Fetch-Site", "none") in ("same-origin", "none")
            or self.headers.get("Sec-Fetch-Mode") == "navigate"
        )

    def send(self, body, kind="application/json", status=200):
        if not isinstance(body, bytes):
            body = json.dumps(body).encode()
        self.send_response(status)
        for k, v in [
            ("Content-Type", kind),
            ("Cache-Control", "private, no-store"),
            ("Content-Length", str(len(body))),
            ("Cross-Origin-Resource-Policy", "same-origin"),
            ("Referrer-Policy", "no-referrer"),
            ("X-Content-Type-Options", "nosniff"),
            (
                "Content-Security-Policy",
                "default-src 'self'; frame-ancestors http://127.0.0.1:8676 http://localhost:8676; base-uri 'none'; object-src 'none'",
            ),
        ]:
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if not self.allowed():
            return self.send_error(403)
        p = urlsplit(self.path).path
        if p == "/":
            return self.send(
                (STATIC / "index.html").read_bytes(), "text/html; charset=utf-8"
            )
        if p in ["/ui.js", "/ui.css", "/picker.js", "/references.js"]:
            return self.send(
                (STATIC / p[1:]).read_bytes(),
                "text/javascript" if p.endswith("js") else "text/css",
            )
        if p == "/cutouts":
            return self.send(list(store.cutouts()))
        if p == "/init":
            return self.send(
                {
                    "token": token,
                    "maxRefs": store.MAX_REFS,
                    "library": list(store.LIBRARY),
                    "uploads": store.uploaded(),
                    "presets": {
                        k: {
                            "prompt": description(c),
                            "seed": c["seed"],
                            "refs": [Path(f).stem for f in c["refs"]],
                        }
                        for k, c in CASES.items()
                    },
                }
            )
        if p in ("/status", "/progress"):
            s = activity.snapshot()
            if s["id"]:
                s["resultReady"] = (P / "runs" / s["id"] / "done.json").is_file()
            if not s["busy"]:
                handle = reserve()
                if handle:
                    handle.close()
                else:
                    s = {
                        "busy": True,
                        "id": None,
                        "status": "Model comparison running…",
                    }
            if p == "/progress":
                return self.send(s)
            return self.send(dict(**s, results=records(), muse=running()))
        if p.startswith("/photo/"):
            try:
                photo = store.photo(p[7:])
                return self.send(
                    photo.read_bytes(),
                    "image/png" if photo.suffix == ".png" else "image/jpeg",
                )
            except (ValueError, OSError):
                return self.send_error(404)
        if p.startswith("/ref/"):
            try:
                thumb = store.thumbnail(p[5:])
            except (ValueError, OSError):
                return self.send_error(404)
            return self.send(thumb, "image/jpeg")
        m = re.fullmatch("/image/([a-f0-9]{16})/(hi|hi_detail|source)(-face)?", p)
        if m:
            j = P / "runs" / m[1]
            if (j / "done.json").is_file():
                model = json.loads((j / "done.json").read_text())["model"]
                if m[2] == "source" and not m[3]:
                    case = json.loads((j / "scenes.json").read_text())[0]
                    if case.get("task") == "edit":
                        try:
                            photo = store.photo(Path(case["refs"][0]).stem)
                            return self.send(
                                photo.read_bytes(),
                                "image/png" if photo.suffix == ".png" else "image/jpeg",
                            )
                        except (ValueError, OSError):
                            pass
                    return self.send_error(404)
                file = j / (m[2] + ".png") if m[3] else j / m[2] / model / "custom.png"
                if model in MODELS and file.is_file():
                    return self.send(file.read_bytes(), "image/png")
        return self.send_error(404)

    def do_POST(self):
        if (
            self.path
            not in (
                "/draft",
                "/validate",
                "/generate",
                "/instruct",
                "/upload",
                "/edit-upload",
                "/background-upload",
            )
            or not self.allowed()
            or self.headers.get("Origin") != "http://" + HOST
            or not compare_digest(self.headers.get("X-Local", ""), token)
        ):
            return self.send_error(403)
        try:
            n = int(self.headers.get("Content-Length", "0"))
            if self.path in ("/upload", "/edit-upload", "/background-upload"):
                if not 0 < n <= store.LIMIT:
                    raise ValueError("Choose a photo up to 20 MB.")
                body = self.rfile.read(n)
                if len(body) != n:
                    raise ValueError("Incomplete upload.")
                return self.send(
                    {
                        "key": store.upload(
                            body,
                            edit=self.path == "/edit-upload",
                            background=self.path == "/background-upload",
                        )
                    }
                )
            if not 0 < n <= 65536:
                raise ValueError("Check prompt length.")
            d = json.loads(self.rfile.read(n))
            auto = self.path == "/instruct"
            mode = "muse" if auto else d["mode"]
            if mode not in prompts.MODES:
                raise ValueError("Choose a mode.")
            if "refs" not in d:
                raise ValueError("Choose your reference images.")
            m, c = recipe(d)
            d["prompt"] = d["prompt"].strip()
            brief = prompts.resolve_mentions(d["prompt"], len(c["refs"]))
            if self.path == "/draft":
                return self.send({"caption": preview(mode, c, dict(d, prompt=brief))})
            if not auto:
                doc = prompts.validate(d["caption"], len(c["refs"]))
                if self.path == "/validate":
                    return self.send({"caption": doc})
                c["prompt"] = prompts.muse.compact(doc)
            if d["pause"] is not True:
                raise ValueError("Confirm GPU access before generating.")
        except (KeyError, ValueError, TypeError, AttributeError) as ex:
            return self.send({"error": str(ex)}, status=400)
        except Exception as ex:  # noqa: BLE001 - isolate job failures from the local HTTP loop
            traceback.print_exc()
            return self.send(
                {"error": str(ex)[:320] or "Check the local studio and Muse services."},
                status=503,
            )
        handle = reserve()
        if not handle:
            return self.send({"error": "A job is already running."}, status=409)
        try:
            j = P / "runs" / secrets.token_hex(8)
            j.mkdir(mode=0o700)
            (j / "request.json").write_text(
                json.dumps(
                    {
                        "mode": mode,
                        "prompt": d["prompt"],
                        "case": d["case"],
                        "edited": not auto and d.get("edited") is True,
                    }
                )
            )
            activity.start(
                "Checking GPU availability…", "instruct" if auto else "generate", j
            )
            threading.Thread(
                target=worker, args=(j, m, c, handle, brief if auto else None)
            ).start()
        except Exception:
            activity.finish("Could not start.", failed=True)
            handle.close()
            raise
        self.send({"id": j.name}, status=202)


if __name__ == "__main__":
    ThreadingHTTPServer(("127.0.0.1", 8678), Page).serve_forever()
