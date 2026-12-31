"""Synthetic, offline checks for the blind Turbo review, with no live GPU requests."""

import json
import os
from contextlib import nullcontext
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import Mock, patch

from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient
from PIL import Image

import qwen_candidates as batch
import qwen_pairs as qp
import qwen_turbo as turbo


class BlindReviewTests(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.enterContext(patch.dict(os.environ, XDG_RUNTIME_DIR=tmp.name))
        photos = root / "source" / "char-5"
        photos.mkdir(parents=True)
        for idx in range(4):
            Image.new("RGB", (100, 150), (idx * 40, 60, 70)).save(photos / f"{idx}.png")

        def inventory():
            return {"char-5": [f"char-5/{i}.png" for i in range(4)]}

        self.lib = qp.Library(root, photos.parent, inventory)
        app = FastAPI()
        qp.install(app, root, photos.parent, inventory)
        self.client = TestClient(app)
        self.row = self.lib.create(qp.Pair(target="0.png", refs=["2.png", "1.png"]))
        self.key = self.row["id"]
        self.url = "/qwen/review/" + self.key
        self.item = batch.prepare(self.lib, self.row)
        self.folder = self.item[0]
        qp.save_json(self.folder.parent / "queue.json", [self.key])

    def fixtures(self):
        for i, name in enumerate(batch.STRATEGIES):
            qp.save_json(
                self.folder / (name + ".json"),
                {"caption": "Edit <image1> with " + name},
            )
            Image.new("RGB", (16, 16), (0, i, 0)).save(self.folder / (name + ".png"))

    def test_blind_until_finished_and_no_training_approval(self):
        self.assertEqual(self.client.get(self.url).status_code, 404)
        self.fixtures()
        before = self.client.get(self.url)
        self.assertEqual(before.status_code, 200)
        listing = self.client.get("/qwen/review/list")
        for name in batch.STRATEGIES:
            self.assertNotIn(name, before.text + listing.text)
        data = before.json()
        data["votes"][0] = {"decision": "accept", "note": "Original note", "stars": 4}
        updated = self.client.post(self.url, json=data)
        self.assertEqual(updated.status_code, 200)
        self.assertEqual(self.client.post(self.url, json=data).status_code, 409)
        self.assertEqual(self.client.get(self.url + "/prompts").status_code, 409)
        data = updated.json()
        data["finished"] = True
        self.assertEqual(self.client.post(self.url, json=data).status_code, 400)
        data["votes"][1]["decision"] = "reject"
        data["votes"][2]["decision"] = "accept"
        self.assertEqual(self.client.post(self.url, json=data).status_code, 200)
        self.assertEqual(self.client.get(self.url).json()["votes"], data["votes"])
        self.assertTrue(
            self.client.get("/qwen/review/list").json()["items"][0]["finished"]
        )
        self.assertEqual(self.row, self.lib.get(self.key))
        self.assertEqual(self.client.post("/qwen/export").status_code, 400)
        prompts = self.client.get(self.url + "/prompts").json()
        self.assertEqual(len(prompts), 3)
        for i, doc in enumerate(prompts):
            response = self.client.get(self.url + "/image/" + str(i))
            self.assertEqual(
                response.content,
                (self.folder / (doc["strategy"] + ".png")).read_bytes(),
            )
            self.assertNotIn(doc["strategy"], str(response.headers))
        self.assertEqual(self.client.get(self.url + "/image/-1").status_code, 404)
        self.assertEqual(self.client.get(self.url + "/image/3").status_code, 404)

    def test_can_reject_all_and_leave_stars_unset(self):
        self.fixtures()
        rejected = {
            "version": 0,
            "finished": True,
            "votes": [{"decision": "reject"}] * 3,
        }
        self.assertEqual(self.client.post(self.url, json=rejected).status_code, 200)
        self.assertEqual(self.client.get(self.url).json()["votes"][0]["stars"], 0)
        rejected["votes"][1]["stars"] = 6
        self.assertEqual(self.client.post(self.url, json=rejected).status_code, 422)

    def test_holdouts_and_changed_files(self):
        self.fixtures()
        qp.save_json(self.lib.root / "evaluation.json", ["1.png"])
        with self.assertRaises(HTTPException):
            batch.prepare(self.lib, self.row)
        self.assertEqual(self.client.get("/qwen/review/list").json()["items"], [])
        self.assertEqual(self.client.get(self.url).status_code, 409)
        qp.save_json(self.lib.root / "evaluation.json", [])
        self.item[1].write_bytes(b"changed")
        self.assertEqual(self.client.get(self.url + "/image/0").status_code, 409)

    def test_draft_variants_and_private_target(self):
        system = self.folder / "pe.txt"
        system.write_text("Test system")
        self.enterContext(patch.dict(os.environ, QWEN_PE_I2I_PROMPT=str(system)))
        calls = []

        def complete(payload, count, training):
            self.assertTrue(training)
            self.assertEqual(count, 2)
            content = payload["messages"][1]["content"]
            self.assertEqual(len(content), 4)
            self.assertEqual(payload["seed"], 0)
            self.assertEqual(payload["max_tokens"], 8192)
            calls.append(content[-1]["text"])
            self.assertIn("third photograph", calls[-1])
            return {"rewritten_prompt": "Caption " + str(len(calls))}, {}

        with patch.object(batch.pe, "complete", side_effect=complete):
            for name in batch.STRATEGIES:
                batch.draft(*self.item, name)
        self.assertEqual(len(set(calls)), 3)
        with patch.object(batch.muse_server, "start_muse") as start:
            batch.draft_all([self.item], Mock())
        start.assert_not_called()

    def test_render_resume_skips_completed_files_and_muse(self):
        self.fixtures()
        previous = (self.folder / "set.json").read_bytes()
        (self.folder / "Identity.png").unlink()
        with (
            patch.object(
                batch,
                "api",
                return_value=Mock(
                    json=lambda: {"queue_running": [], "queue_pending": []}
                ),
            ),
            patch.object(batch.muse_server, "render_lock", return_value=nullcontext()),
            patch.object(batch.muse_server, "start_muse") as start,
            patch.object(batch.muse_server, "running", return_value=False),
            patch.object(batch.muse_server, "stop_idle") as stop,
            patch.object(batch, "upload", side_effect=["first", "second"]),
            patch.object(batch, "render", return_value=7.2) as render,
        ):
            batch.run(self.lib, [self.row])
        start.assert_not_called()
        stop.assert_called_once()
        render.assert_called_once_with(
            "Edit <image1> with Identity",
            ["first", "second"],
            qp.canvas(self.item[1], 1),
            0,
            self.folder / "Identity.png",
        )
        self.assertEqual(previous, (self.folder / "set.json").read_bytes())

    def test_duplicate_prompts_cannot_trigger_a_render(self):
        self.fixtures()
        qp.save_json(
            self.folder / "Identity.json", batch.load(self.folder / "Balanced.json")
        )
        with self.assertRaises(HTTPException):
            batch.draft_all([self.item], Mock())

    def test_official_graph_and_anonymous_png(self):
        graph = turbo.graph("One instruction", ["a", "b", "c"], (512, 640), 0)
        self.assertEqual(
            graph["model"]["inputs"]["unet_name"],
            "qwen-image-2.1-turbo-fp8.safetensors",
        )
        self.assertEqual(graph["noise"]["inputs"]["noise_seed"], 0)
        self.assertEqual(graph["sampler"]["inputs"]["sampler_name"], "euler")
        self.assertEqual(graph["guider"]["inputs"]["cfg"], 1)
        self.assertEqual(len(graph["sigmas"]["inputs"]["sigmas"].split(",")), 9)
        self.assertEqual(
            [
                v["inputs"]["image"]
                for v in graph.values()
                if v["class_type"] == "LoadImage"
            ],
            ["a", "b", "c"],
        )
        self.assertEqual(graph["cond"]["inputs"]["prompt"], "One instruction")
        data = BytesIO()
        from PIL.PngImagePlugin import PngInfo

        info = PngInfo()
        info.add_text("prompt", "hidden caption")
        Image.new("RGB", (512, 640)).save(data, format="PNG", pnginfo=info)
        history = {
            "prompt": [0, "job", graph],
            "status": {
                "completed": True,
                "messages": [
                    ["execution_start", {"timestamp": 100}],
                    ["execution_success", {"timestamp": 3100}],
                ],
            },
            "outputs": {"save": {"images": [{"filename": "image.png"}]}},
        }
        with patch.object(
            turbo,
            "api",
            side_effect=[
                Mock(json=lambda: {"prompt_id": "job"}),
                Mock(json=lambda: {"job": history}),
                Mock(content=data.getvalue()),
            ],
        ):
            out = self.folder / "test.png"
            self.assertEqual(
                turbo.render("One instruction", ["a", "b", "c"], (512, 640), 0, out), 3
            )
            with Image.open(out) as img:
                self.assertNotIn("prompt", img.info)
        self.assertEqual(
            json.loads(out.with_suffix(".run.json").read_text())["graph"], graph
        )

        # Simulate a server shutdown after the job completed on ComfyUI,
        # before the review PNG was downloaded.
        out.unlink()
        receipt = out.with_suffix(".pending.json")
        qp.save_json(receipt, {"id": "job"})
        with patch.object(
            turbo,
            "api",
            side_effect=[
                Mock(json=lambda: {"job": history}),
                Mock(content=data.getvalue()),
            ],
        ) as api:
            turbo.render("One instruction", ["a", "b", "c"], (512, 640), 0, out)
            self.assertEqual(
                [c.args[0] for c in api.call_args_list], ["/history/job", "/view"]
            )
        self.assertFalse(receipt.exists())
        self.assertTrue(out.is_file())

    def test_resume_of_finished_set_preserves_order_and_votes(self):
        self.fixtures()
        change = {"version": 0, "votes": [{"stars": 3}, {"stars": 2}, {"stars": 1}]}
        self.assertEqual(self.client.post(self.url, json=change).status_code, 200)
        before = {p.name: p.read_bytes() for p in self.folder.iterdir()}
        with (
            patch.object(batch.muse_server, "start_muse") as start,
            patch.object(batch.muse_server, "stop_idle") as stop,
            patch.object(batch, "api") as request,
            patch.object(batch, "render") as generate,
        ):
            batch.run(self.lib, [self.row])
        for operation in (start, stop, request, generate):
            operation.assert_not_called()
        self.assertEqual(
            before, {p.name: p.read_bytes() for p in self.folder.iterdir()}
        )

    def test_busy_renderer_allows_manual_review_but_blocks_duplicate_runs(self):
        self.fixtures()
        with batch.muse_server.render_lock():
            self.assertTrue(self.client.get("/qwen/review/list").json()["busy"])
            self.assertEqual(self.client.post("/qwen/review/run").status_code, 409)
            self.assertEqual(self.client.get(self.url + "/image/0").status_code, 200)
            review = self.client.get(self.url).json()
            review["votes"][1]["note"] = "Compare again"
            self.assertEqual(self.client.post(self.url, json=review).status_code, 200)
        self.assertEqual(
            self.client.get(self.url).json()["votes"][1]["note"], "Compare again"
        )
