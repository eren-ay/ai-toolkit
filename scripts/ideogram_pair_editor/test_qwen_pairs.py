"""Pair Studio regression checks without the live library, queue or GPU."""

import json
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from fastapi import FastAPI
from fastapi.testclient import TestClient
from PIL import Image

import qwen_pairs as qp


class QwenPairs(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.photos = self.root / "source" / "char-5"
        self.photos.mkdir(parents=True)
        for i, name in enumerate("abcde"):
            Image.new("RGB", (512, 640), (10 * i, 45, 22)).save(
                self.photos / (name + ".png")
            )

        def inventory():
            return {"char-5": ["char-5/" + p.name for p in self.photos.glob("*.png")]}

        app = FastAPI()
        qp.install(app, self.root, self.photos.parent, inventory)
        self.client = TestClient(app)
        self.lib = qp.Library(self.root, self.photos.parent, inventory)
        self.pair = self.make()

    def make(self, refs=("b.png", "c.png"), portrait=False):
        r = self.client.post(
            "/qwen/pairs", json={"target": "a.png", "refs": refs, "portrait": portrait}
        )
        self.assertEqual(r.status_code, 200, r.text)
        return r.json()

    def edit(self, row, caption, approve=False, status=200):
        result = self.client.post(
            "/qwen/" + row["id"] + "/caption",
            json={"version": row["version"], "caption": caption, "approved": approve},
        )
        self.assertEqual(result.status_code, status, result.text)
        return result.json()

    def start(self, row, action="draft", status=200):
        r = self.client.post(
            "/qwen/job",
            json={
                "action": action,
                "key": row["id"],
                "version": row["version"],
                "seed": 42,
            },
        )
        self.assertEqual(r.status_code, status, r.text)

    def wait(self):
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            status = self.client.get("/qwen/status").json()
            if not status["busy"]:
                return status
            time.sleep(0.01)
        self.fail("Worker did not finish")

    def test_pair_validation_and_order(self):
        for refs in (
            ["b.png"],
            ["a.png", "b.png"],
            ["b.png", "b.png"],
            ["../a.png", "c.png"],
            ["b.png", "c.png", "d.png", "e.png"],
        ):
            res = self.client.post(
                "/qwen/pairs", json={"target": "a.png", "refs": refs}
            )
            self.assertIn(res.status_code, (400, 422))
        self.assertEqual(self.make(), self.pair)
        self.assertNotEqual(self.make(["c.png", "b.png"])["id"], self.pair["id"])
        (self.photos / "d.png").write_bytes((self.photos / "a.png").read_bytes())
        r = self.client.post(
            "/qwen/pairs", json={"target": "a.png", "refs": ["d.png", "b.png"]}
        )
        self.assertEqual(r.status_code, 400)
        for name in ("portrait", "pair", "other"):
            self.assertEqual(
                self.client.get(
                    "/qwen/" + self.pair["id"] + "/asset/" + name
                ).status_code,
                404,
            )

    def test_caption_validation_and_review(self):
        for text in (
            "",
            "copy <image3>",
            "copy the third photo",
            "copy the target picture",
            "@3",
        ):
            self.edit(self.pair, text, status=400)
        row = self.edit(self.pair, "Use <image1> for the face.")
        self.edit(self.pair, "Lost update", status=409)
        self.edit(row, "Different", True, status=400)
        row = self.edit(row, row["caption"], True)
        self.start(row, status=400)
        row = self.edit(row, "Revised")
        self.assertFalse(row["approved"])
        self.assertEqual(self.client.post("/qwen/export").status_code, 400)
        (self.photos / "a.png").write_bytes(b"replaced")
        self.edit(row, "Revised", True, status=409)

    def test_complete_pipeline_keeps_target_private(self):
        for row in (self.pair, self.make(["b.png", "c.png", "d.png"])):
            caption = "An outdoor photo of the person from <image1>."
            job = Mock()
            client = Mock()
            client.submit.return_value = job
            job.done.return_value = True
            job.result.side_effect = [
                json.dumps({"rewritten_prompt": caption}),
                (str(self.photos / "e.png"), None),
            ]
            with (
                patch("gradio_client.Client", return_value=client),
                patch("gradio_client.handle_file", side_effect=str),
                patch.object(qp, "measure", return_value={"score": None}),
            ):
                self.start(row)
                self.assertFalse(self.wait()["failed"])
                row = self.lib.get(row["id"])
                self.assertEqual(row["caption"], caption)
                self.assertFalse(row["approved"])
                self.start(row, "render")
                self.assertFalse(self.wait()["failed"])
            draft, run = client.submit.call_args_list
            self.assertEqual(draft.kwargs["api_name"], "/muse_training_caption")
            self.assertEqual(draft.args[1], str(self.photos / "a.png"))
            self.assertEqual(run.kwargs["api_name"], "/generate_selected")
            self.assertEqual(draft.args[0], run.args[1])
            self.assertEqual(
                [r["image"] for r in run.args[1]],
                [str(self.photos / n) for n in row["refs"]],
            )
            self.assertEqual(run.args[0], caption)
            self.assertEqual(run.args[4:], (42, False, "Heretic", False, qp.MODEL))
            self.assertNotIn(str(self.photos / "a.png"), str(run))
            saved = self.lib.get(row["id"])
            result = saved["runs"][0]
            self.assertIsNone(result["score"])
            url = "/qwen/" + row["id"] + "/asset/" + result["id"]
            self.assertEqual(self.client.get(url).status_code, 200)
            self.assertEqual(self.edit(saved, "Updated")["runs"][0]["caption"], caption)

    def test_separate_export_groups_preserve_portrait_and_target(self):
        with patch.object(
            qp,
            "crop_portrait",
            side_effect=lambda _, dest: Image.new("RGB", (120, 120)).save(dest),
        ):
            three = self.make(["b.png", "d.png", "e.png"], True)
        self.make(["d.png", "e.png"])
        for row in (self.pair, three):
            row = self.edit(row, "Add a hat.")
            self.edit(row, row["caption"], True)
        result = self.client.post("/qwen/export").json()
        self.assertEqual(result["count"], 2)
        dest = Path(result["path"])
        configs = json.loads((dest / "datasets.json").read_text())
        self.assertEqual([len(c["control_path"]) for c in configs], [2, 3])
        for config in configs:
            (t,) = Path(config["folder_path"]).glob("*.png")
            self.assertEqual(t.with_suffix(".txt").read_text(), "Add a hat.\n")
            self.assertEqual(qp.read_rgb(t).size, (512, 640))
            for folder in config["control_path"]:
                self.assertTrue((Path(folder) / t.name).is_file())
        self.assertEqual(
            qp.read_rgb(dest / "3ref" / "ref1" / (three["id"] + ".png")).size,
            (120, 120),
        )
        qp.save_json(self.lib.root / "evaluation.json", ["d.png"])
        self.assertEqual(self.client.post("/qwen/export").status_code, 400)
        self.assertEqual(len(list(dest.parent.iterdir())), 1)

    def test_pause_prevents_double_writes_and_skips_held_out(self):
        self.make(["b.png", "c.png", "d.png"])
        held = self.make(["b.png", "e.png"])
        qp.save_json(self.lib.root / "evaluation.json", ["e.png"])
        held = self.edit(held, "Evaluation")
        self.edit(held, "Evaluation", True, status=400)
        entered, release = threading.Event(), threading.Event()

        def slow(*_):
            entered.set()
            release.wait(4)
            return {"rewritten_prompt": "Outside"}

        with patch.object(qp.Studio, "draft", side_effect=slow) as draft:
            self.start(self.pair, "batch")
            self.assertTrue(entered.wait(3))
            self.start(self.pair, status=409)
            self.edit(self.pair, "Conflicting edit", status=409)
            self.client.post("/qwen/pause")
            release.set()
            self.assertIn("Paused", self.wait()["status"])
            self.assertEqual(draft.call_count, 1)
            self.start(self.pair, "batch")
            self.assertFalse(self.wait()["failed"])
            self.assertEqual(draft.call_count, 2)
        self.assertEqual(self.lib.get(held["id"])["caption"], "Evaluation")

    def test_failed_muse_keeps_previous_caption(self):
        row = self.edit(self.pair, "Keep this")
        with patch.object(
            qp.Studio, "draft", return_value={"rewritten_prompt": "Copy <image3>"}
        ):
            self.start(row)
            self.assertTrue(self.wait()["failed"])
        self.assertEqual(self.lib.get(row["id"])["caption"], "Keep this")
