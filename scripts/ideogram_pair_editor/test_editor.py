"""Offline checks for the paired caption editor. No models or live dataset needed."""

import io
import json
import os
import tempfile
import time
import unittest
from pathlib import Path
from threading import Event
from unittest.mock import patch

from fastapi.testclient import TestClient
from PIL import Image


class ReviewTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        source = Path(tmp.name) / "source"
        for c in ("char-1", "char-2", "char-3"):
            d = source / c
            d.mkdir(parents=True)
            (d / "a.jpg").write_bytes(b"reference")
            (d / "b.webp").write_bytes(b"target")
        d = source / "char-4"
        d.mkdir()
        for name in ["a", "b", "c", "d"]:
            Image.new("RGB", (150, 100), "navy").save(d / (name + ".png"))
        with patch.dict(os.environ, PAIR_SOURCE=str(source), PAIR_WORK=tmp.name):
            import app
        cls.app = app
        cls.client = TestClient(
            app.app, base_url="http://127.0.0.1:8676", headers={"X-Pair-Editor": "1"}
        )
        cls.doc = {
            "instruction_caption": {
                "high_level_instruction": "Show the character from image 1 at a café.",
                "content_change_instructions": [
                    {"type": "background_variation", "desc": "Set the scene in a café."}
                ],
                "content_that_stay_the_same": [],
                "style_change_instructions": [],
                "style_that_stay_the_same": [],
            }
        }

    def pair(self, char, approved=False):
        return {
            "ref": f"char-{char}/a.jpg",
            "target": f"char-{char}/b.webp",
            "doc": self.doc,
            "approved": approved,
        }

    def stub_facts(self, removals=None):
        import image_facts

        return patch.object(
            image_facts,
            "inspect",
            return_value=image_facts.ImageFacts(
                "Independent facts", removals or [], {}
            ),
        )

    def test_generation_step(self):
        self.assertIn("Qwen 2.1", self.client.get("/").text)
        self.assertIn("select.js", self.client.get("/?image=sample").text)
        for route in ("/ideogram", "/descriptions", "/editor", "/generation"):
            with self.subTest(route=route):
                response = self.client.get(route)
                self.assertEqual(response.status_code, 200)
                self.assertLess(
                    response.text.index("<b>4</b>Review"),
                    response.text.index('href="/generation"'),
                )
        page = self.client.get("/generation?compare=1")
        self.assertIn('aria-current="page"><b>5</b>Generation', page.text)
        self.assertIn(
            "frame-src http://127.0.0.1:8678",
            page.headers["content-security-policy"],
        )
        self.assertNotIn(
            "frame-src", self.client.get("/").headers["content-security-policy"]
        )

    def test_truncated_muse_pass(self):
        import muse

        def response(text, reason):
            return io.BytesIO(
                json.dumps(
                    {
                        "choices": [
                            {"message": {"content": text}, "finish_reason": reason}
                        ]
                    }
                ).encode()
            )

        with patch.object(
            muse.urllib.request,
            "urlopen",
            side_effect=[response("{", "length"), response('{"edit_request":"Smile."}', "stop")],
        ) as send:
            self.assertEqual(muse.complete([], muse.OBSERVATIONS, "compare", 150), {"edit_request":"Smile."})
        bodies = [json.loads(call.args[0].data) for call in send.call_args_list]
        self.assertEqual([b.pop("max_tokens") for b in bodies], [1686, 3372])
        self.assertEqual(*bodies)

    def test_memory_failure(self):
        from unittest.mock import Mock

        import subject

        worker = Mock()
        worker.poll.return_value = None
        worker.stdout.readline.return_value = json.dumps(
            {"error": "memory", "free": 5 * 2**30, "total": 16 * 2**30}
        )
        with (
            patch.object(subject, "_worker", worker),
            patch.object(subject.select, "select", return_value=([True], [], [])),
            patch.dict(os.environ, PAIR_SAM_GPU="1"),
            self.assertRaisesRegex(subject.SamMemoryError, "7 GiB.*GPU 1.*5.0"),
        ):
            subject.predict("source.png", [], "tmp")

    def test_muse_sampling(self):
        import muse

        response = {"choices": [{"message": {"content": '{"edit_request":"Smile."}'}}]}
        with patch.object(muse.urllib.request, "urlopen") as send:
            send.return_value = io.BytesIO(json.dumps(response).encode())
            muse.complete(
                [{"type": "text", "text": "Compare"}], muse.OBSERVATIONS, "compare", 450
            )
        payload = json.loads(send.call_args.args[0].data)
        self.assertEqual(
            send.call_args.args[0].full_url, "http://127.0.0.1:8000/v1/chat/completions"
        )
        self.assertEqual(payload["model"], "muse")
        self.assertEqual(
            payload["chat_template_kwargs"]["response_format"],
            payload["response_format"],
        )
        self.assertEqual(payload["temperature"], 1.0)
        self.assertEqual(payload["top_p"], 0.95)
        self.assertEqual(payload["top_k"], 64)
        self.assertEqual(payload["chat_template_kwargs"]["reasoning_effort"], "medium")

    def test_standalone_and_makeup(self):
        from copy import deepcopy

        import muse

        self.assertIn("no-makeup", muse.comparison_note("", "makeup"))
        self.assertIn("makeup", muse.GUIDE)
        self.assertIn("lighting", muse.GUIDE)
        self.assertEqual(muse.standalone(self.doc), self.doc)
        doc = deepcopy(self.doc)
        caption = doc["instruction_caption"]
        for name in ("the second picture", "image 2", "the target photo"):
            caption["high_level_instruction"] = f"Make the person match {name}."
            result = muse.standalone(doc)["instruction_caption"]
            self.assertEqual(
                result["high_level_instruction"],
                "Edit image 1. Set the scene in a café.",
            )
        caption["content_change_instructions"][0]["desc"] = (
            "Wear the lipstick from image #2."
        )
        with self.assertRaises(ValueError):
            muse.standalone(doc)

    def test_sam_parallel_with_muse(self):
        app = self.app
        body = {
            "name": "char-1/a.jpg",
            "side": "ref",
            "points": [[10, 10, 1]],
            "updated": 0,
        }
        with (
            app.lock,
            patch.object(
                app.subject, "preview", return_value={"masks": ["sample"]}
            ) as preview,
            patch.dict(os.environ, PAIR_SAM_GPU="1"),
        ):
            self.assertEqual(self.client.post("/subject", json=body).status_code, 200)
            with patch.dict(os.environ, PAIR_SAM_GPU="0"):
                self.assertEqual(
                    self.client.post("/subject", json=body).status_code, 409
                )
            preview.assert_called_once()

    def test_lama_parallel_with_muse(self):
        from threading import Lock

        app = self.app
        body = {"name": "char-1/a.jpg", "side": "ref", "png": "test"}
        gate = Lock()

        def preview(item, source, existing, *, device):
            self.assertTrue(gate.locked())
            self.assertEqual(device, "cuda:1")
            return {"clean": "sample"}

        with (
            app.lock,
            patch.object(app.subject, "worker_lock", gate),
            patch.object(app.cleanup, "preview", side_effect=preview) as run,
            patch.dict(os.environ, PAIR_LAMA_DEVICE="cuda:1"),
        ):
            response = self.client.post("/erase", json=body)
            self.assertEqual(response.status_code, 200, response.text)
            self.assertFalse(gate.locked())
            self.assertTrue(app.lock.locked())
            with patch.dict(os.environ, PAIR_LAMA_DEVICE="cuda:0"):
                self.assertEqual(self.client.post("/erase", json=body).status_code, 409)
            run.assert_called_once()

    def test_retry_ambiguous_request(self):
        import muse

        im = Image.new("RGB", (30, 40))
        bad = {"edit_request": "Copy the second image.", "removed_overlays": []}
        good = {"edit_request": "Move her hand.", "removed_overlays": []}
        with (
            self.stub_facts(),
            patch.object(muse, "complete", side_effect=[bad, good, self.doc]),
            patch.object(muse, "magic_caption", return_value=self.doc) as magic,
        ):
            muse.suggest(im, im, None, "")
            magic.assert_called_once_with(im, good["edit_request"])

    def test_garment_sampling(self):
        import numpy as np

        import garment
        import visual_checks as vc

        self.assertEqual(
            garment.requested_item("none", "", "Have her wear blue jeans."), "jeans"
        )
        self.assertEqual(
            garment.requested_item("none", "Check the pants color.", ""), "pants"
        )
        self.assertIsNone(
            garment.requested_item(
                "none", "Remove the top left logo.", "Keep the same dress."
            )
        )
        frame = Image.new("RGB", (120, 200), "red")
        frame.paste((80, 94, 99), (35, 75, 85, 180))
        m = np.zeros((200, 120), dtype=np.uint8)
        m[75:180, 43:77] = 90
        m[70:74, 22:30] = 90
        self.assertIsNone(
            garment.measure(frame, [np.full_like(m, 99)], [65, 120], [20, 70, 100, 185])
        )
        _, colors, hexes, _ = garment.measure(frame, [m], [65, 120], [20, 70, 100, 185])
        self.assertEqual(colors, ["blue-gray"] * 3)
        self.assertEqual(hexes, ["#505e63"] * 3)
        points = {
            j: np.array([0.5, y])
            for j, y in [
                (11, 0.22),
                (12, 0.22),
                (23, 0.48),
                (24, 0.48),
                (25, 0.7),
                (27, 0.9),
            ]
        }
        person = vc.Person(frame, 0.6, points, "", np.zeros(3), (), frame)

        def predict(_, points, dest, box=None, query=None):
            self.assertEqual(query, "jeans")
            Image.fromarray(m).save(Path(dest) / "0.png")
            return 1

        with (
            patch.dict(os.environ, PAIR_SAM_GPU="1"),
            patch.object(garment.subject, "predict", side_effect=predict),
        ):
            self.assertIn(
                "blue-gray",
                garment.verify(
                    person, "pants", "", "Wear light blue jeans.", lambda _: None
                ),
            )

    def test_measured_shade_preserves_source_and_feedback(self):
        import garment

        def refine(text, note=""):
            doc = json.loads(json.dumps(self.doc))
            doc["instruction_caption"]["high_level_instruction"] = text
            garment.refine_shade(doc, ("blue-gray", "jeans"), note)
            return doc["instruction_caption"]["high_level_instruction"]

        self.assertEqual(
            refine("Have her wear light-blue flared denim jeans."),
            "Have her wear blue-gray flared denim jeans.",
        )
        for text in (
            "Replace the blue jeans with a skirt.",
            "Keep the blue jeans.",
            "Have her wear red jeans.",
        ):
            self.assertEqual(refine(text), text)
        self.assertEqual(
            refine("Have her wear blue jeans.", "Make them blue."),
            "Have her wear blue jeans.",
        )

    def test_sam_part_views(self):
        import detail_views as views
        import muse

        im = Image.new("RGB", (400, 400), "navy")
        hits = {
            "person": [[30, 10, 360, 390]],
            "face": [[140, 60, 230, 145]],
            "arm": [[50, 120, 120, 290]],
            "hand": [[55, 258, 85, 299]],
            "clothing": [[120, 152, 278, 336]],
            "handbag": [[331, 240, 397, 340]],
        }
        self.assertFalse(views.regions(im, {**hits, "person": hits["person"] * 2}))
        self.assertFalse(views.regions(im, {**hits, "face": [[364, 0, 388, 50]]}))
        with (
            patch.dict(os.environ, PAIR_SAM_GPU="1"),
            patch.object(
                views, "detect", side_effect=[hits, {**hits, "arm": [], "hand": []}]
            ) as detect,
        ):
            pairs = views.paired(
                (im, im), None, "Check the handbag", "none", lambda _: None
            )
            self.assertEqual(set(pairs), {"face", "outfit", "handbag"})
            self.assertIn("handbag", detect.call_args.args[1])
            self.assertNotIn("hands", pairs)
            self.assertNotEqual(pairs["face"][0].size, pairs["outfit"][0].size)
        with (
            patch.dict(os.environ, PAIR_SAM_GPU="0"),
            patch.object(views, "detect") as detect,
        ):
            self.assertFalse(views.paired((im, im), None, "", "none", lambda _: None))
            detect.assert_not_called()
        with patch.object(
            muse, "complete", return_value={"observations": "Checked."}
        ) as model:
            detail = muse.read_views(
                pairs, "Check the handbag", lambda _: None, None, "face"
            )
            self.assertIn("handbag", detail)
            self.assertEqual(model.call_count, 3)
            for c in model.call_args_list:
                self.assertEqual(
                    [k["type"] for k in c.args[0]], ["image_url", "image_url", "text"]
                )

    def test_sam_fallback_without_landmarks(self):
        import detail_views
        import muse

        image = Image.new("RGB", (400, 400), "navy")
        with (
            patch.dict(os.environ, PAIR_SAM_GPU="1"),
            patch.object(muse.visual_checks, "inspect", return_value=None),
            patch.object(detail_views, "detect", side_effect=TimeoutError),
            patch.object(muse, "complete") as complete,
            self.assertLogs("uvicorn.error", level="WARNING"),
        ):
            self.assertEqual(
                muse.inspect_detail(image, image, [], "", lambda _: None), ("", None)
            )
            complete.assert_not_called()

    def test_visual_evidence(self):
        import numpy as np

        import visual_checks as vc

        def eye(frac):
            return np.array([[1, 1], [11, 3], [1 + frac * 10, 1 + frac * 2]])

        self.assertIn("left edge", vc.gaze_direction([eye(0.15), eye(0.2)], {}))
        self.assertIn("right edge", vc.gaze_direction([eye(0.7), eye(0.82)], {}))
        self.assertFalse(vc.gaze_direction([eye(0.2), eye(0.8)], {}))
        self.assertFalse(
            vc.gaze_direction([eye(0.2), eye(0.2)], {"eyeBlinkRight": 0.9})
        )
        self.assertEqual(
            vc.gaze_direction(
                [eye(0.2), eye(0.2)], {"eyeLookDownLeft": 0.9, "eyeLookDownRight": 0.8}
            ),
            "downcast",
        )
        points = {
            i: np.array([0.5, 0.04 + i * 0.03])
            for i in (0, 11, 12, 23, 24, 25, 26, 27, 28)
        }
        a = vc.Person(
            None,
            1,
            points,
            "downcast",
            np.array([100, 100, 100]),
            ("near the waist or lap", "beside the face"),
        )
        b = vc.Person(
            None,
            1,
            points,
            "toward the left edge of the frame",
            np.array([101, 112, 123]),
            ("beside the face",),
        )
        checked = vc.compare(a, b)
        self.assertTrue(
            checked.stable_frame and checked.stable_light and checked.fewer_hands
        )
        self.assertIn("left edge", checked.gaze)
        b.aspect = 0.65
        b.tone = np.array([35, 45, 65])
        changed = vc.compare(a, b)
        self.assertFalse(changed.stable_frame or changed.stable_light)

    def test_recheck_visual_conflicts(self):
        from copy import deepcopy

        import muse
        import visual_checks as vc

        evidence = vc.Evidence(
            "toward the left edge of the frame", True, True, True, "Keep framing."
        )
        bad = deepcopy(self.doc)
        caption = bad["instruction_caption"]
        caption["high_level_instruction"] = (
            "Look toward the right, crop out the face, remove her hands and zoom in."
        )
        caption["style_change_instructions"] = [
            {"type": "style_reference", "desc": "Add studio lighting."}
        ]
        self.assertGreaterEqual(len(vc.conflicts(bad, evidence)), 5)
        good = deepcopy(self.doc)
        good["instruction_caption"]["high_level_instruction"] = (
            "Have her look toward the left edge of the frame. Her lowered hand is hidden by her knee."
        )
        self.assertEqual(vc.conflicts(good, evidence), [])
        image = Image.new("RGB", (40, 50))
        observed = {"removed_overlays": [], "edit_request": "Turn her head."}
        with (
            self.stub_facts(),
            patch.object(muse, "inspect_detail", return_value=("detail", evidence)),
            patch.object(muse, "magic_caption", return_value=bad) as magic,
            patch.object(
                muse, "complete", side_effect=[observed, bad, good]
            ) as complete,
        ):
            result = muse.suggest(image, image, None, "Check fingertips")
            self.assertEqual(result, good)
            magic.assert_called_once()
            self.assertEqual(complete.call_count, 3)
            self.assertIn("Check fingertips", complete.call_args.args[0][-1]["text"])
            self.assertIn("Keep framing", complete.call_args.args[0][-1]["text"])

    def test_hybrid_overlay(self):
        import muse

        ref = Image.new("RGB", (40, 50), "red")
        target = Image.new("RGB", (40, 50), "green")
        observed = {
            "edit_request": "Move the hand.",
            "removed_overlays": [
                "red watermark at top left",
                "green bag on the table",
                "black chair",
            ],
        }
        final = json.loads(json.dumps(self.doc))
        final["instruction_caption"]["content_change_instructions"].append(
            {
                "type": "text_remove",
                "desc": "Remove the red watermark at top left and restore the surrounding area.",
            }
        )
        with (
            self.stub_facts(["red watermark at top left"]),
            patch.object(
                muse, "complete", side_effect=[observed, final, observed, self.doc]
            ) as complete,
            patch.object(muse, "magic_caption", return_value=self.doc) as magic,
        ):
            stages = []
            self.assertEqual(
                muse.suggest(
                    ref, target, None, "Check both hands", on_stage=stages.append
                ),
                final,
            )
            self.assertEqual(
                stages,
                [
                    "Muse · Reading each image independently",
                    "Muse · Comparing images",
                    "Magic Prompt · Expanding",
                    "Muse · Checking JSON",
                ],
            )
            magic.assert_called_once_with(
                ref, "Move the hand. Remove the red watermark at top left."
            )
            first, second = complete.call_args_list[:2]
            for call in (first, second):
                self.assertEqual(
                    call.args[0][:2], [muse.photo(ref), muse.photo(target)]
                )
                self.assertIn("Check both hands", call.args[0][-1]["text"])
            self.assertIn(muse.compact(self.doc), second.args[0][-1]["text"])
            # The verified location survives even if a rewrite dropped the mark.
            self.assertEqual(muse.suggest(ref, target, None, ""), final)
        with (
            self.stub_facts(),
            patch.object(muse, "complete", return_value=observed),
            patch.object(
                muse, "magic_caption", side_effect=muse.MagicError("Unavailable")
            ),
            self.assertRaises(muse.MagicError),
        ):
            muse.suggest(ref, target, None, "")

    def test_direct_caption_and_final_guard(self):
        from copy import deepcopy

        import muse

        observed = {"edit_request": "Show the woman at a café."}
        image = Image.new("RGB", (30, 30))
        bad = deepcopy(self.doc)
        bad["instruction_caption"][muse.FIELDS[0]] = (
            "Replace her with a different person to match the second view."
        )
        logo = deepcopy(self.doc)
        logo["instruction_caption"][muse.FIELDS[1]].append(
            {
                "type": "object_remove",
                "desc": "Remove the white corner logo at bottom right.",
            }
        )
        with (
            self.stub_facts(),
            patch.object(
                muse, "inspect_detail", return_value=("finger evidence", None)
            ),
            patch.object(
                muse, "complete", side_effect=[observed, logo, observed, bad, bad]
            ) as call,
            patch.object(muse, "magic_caption") as magic,
        ):
            self.assertEqual(
                muse.suggest(image, image, None, "", magic_prompt=False), self.doc
            )
            with self.assertRaisesRegex(ValueError, "Review needed"):
                muse.suggest(image, image, None, "", magic_prompt=False)
            self.assertIn("finger evidence", call.call_args.args[0][-1]["text"])
            magic.assert_not_called()
        self.assertIn("perspective_shift", muse.TYPES[0].split())
        self.assertIn("background_removal", muse.TYPES[0].split())
        self.assertNotIn("composition", muse.TYPES[0].split())

    def test_validation(self):
        for changes in (
            {"doc": {}},
            {"target": "char-1/a.jpg"},
            {"target": "char-2/b.webp"},
        ):
            r = self.client.post("/save", json={**self.pair(1), **changes})
            self.assertEqual(r.status_code, 400)
        self.assertEqual(
            self.client.post(
                "/save", json=self.pair(1), headers={"Origin": "https://example.org"}
            ).status_code,
            403,
        )

    def test_protected_manual_draft(self):
        import sqlite3
        from contextlib import closing
        from copy import deepcopy

        app = self.app
        path = app.WORK / "protected.sqlite3"
        ref, target = "char-4/a.png", "char-4/b.png"
        with closing(sqlite3.connect(path)) as db, db:
            db.executescript("""
                CREATE TABLE pairs(ref,target,doc,approved,updated);
                CREATE TABLE splits(folder,holdout);
            """)
            app.sel.init(db)
            for name, role in [(ref, "ref"), (target, "target")]:
                db.execute(
                    "INSERT INTO choices(name,role,ref,target) VALUES(?,?,'null','null')",
                    (name, role),
                )
            key = (ref, target, app.sel.FULL)
            original = app.compact(self.doc)
            db.execute("INSERT INTO reviews VALUES(?,?,?,?,0,1)", (*key, original))
            db.execute("INSERT INTO protected_drafts VALUES(?,?,?,?)", (*key, original))
            db.execute("INSERT INTO draft_focus VALUES(?,?,?,'manual')", key)
            with self.assertRaisesRegex(
                sqlite3.IntegrityError, "Protected manual draft"
            ):
                db.execute("INSERT OR REPLACE INTO reviews VALUES(?,?,?,'{}',0,2)", key)
            db.execute(
                "INSERT OR REPLACE INTO reviews VALUES(?,?,?,?,0,1)", (*key, original)
            )
            db.execute("INSERT OR REPLACE INTO draft_focus VALUES(?,?,?,'auto')", key)
            self.assertEqual(
                db.execute("SELECT focus FROM draft_focus").fetchone(), ("manual",)
            )
            app.sel.init(db)
        with (
            patch.object(app, "DB", path),
            patch.object(app.batch, "db", path),
            patch.object(app, "wake") as wake,
            patch("batch.suggest") as generate,
        ):
            post = self.client.post
            row = self.client.get("/state").json()["pairs"][0]
            self.assertTrue(row["protected"])
            self.assertEqual(post("/suggest", json=row).status_code, 409)
            wake.assert_not_called()
            self.assertEqual(
                app.batch.preview(1, "char-4")[0]["entries"][0]["state"], "saved"
            )
            self.assertEqual(app.batch.generate(row, ""), "saved")
            generate.assert_not_called()
            approved = post("/save", json={**row, "approved": True}).json()
            self.assertTrue(approved["approved"] and approved["protected"])
            edit = deepcopy(approved)
            edit["doc"]["instruction_caption"]["high_level_instruction"] = (
                "Move the person in image 1 outdoors."
            )
            self.assertEqual(post("/save", json=edit).status_code, 409)
            edit.update(confirm_manual_edit=True, approved=False)
            saved = post("/save", json=edit).json()
            self.assertTrue(saved["protected"])
            self.assertEqual(saved["doc"], edit["doc"])
            self.assertEqual(post("/save", json=edit).status_code, 409)
            self.assertEqual(post("/suggest", json=saved).status_code, 409)
            with closing(sqlite3.connect(path)) as db:
                self.assertFalse(app.sel.protected(db, target, ref, app.sel.FULL))
                self.assertFalse(
                    app.sel.protected(db, ref, target, "[null,[0,0,25,25]]")
                )
                self.assertEqual(
                    db.execute("SELECT original_doc FROM protected_drafts").fetchone()[
                        0
                    ],
                    original,
                )

    def test_review(self):
        record = self.client.post("/save", json=self.pair(1)).json()
        self.assertFalse(record["approved"])
        self.assertEqual(
            self.client.post("/save", json=self.pair(1, True)).status_code, 409
        )
        for pair in [
            {**record, "approved": True},
            self.pair(2, True),
            self.pair(3, True),
            {**self.pair(3), "ref": "char-3/b.webp", "target": "char-3/a.jpg"},
        ]:
            self.assertEqual(self.client.post("/save", json=pair).status_code, 200)
        result = self.client.post("/export").json()
        folder = Path(result["path"])
        self.assertEqual(result["count"], 3)
        config = json.loads((folder / "datasets.json").read_text())
        self.assertEqual(len(config), 2)
        self.assertTrue((folder / "holdout/char-3").exists())
        self.assertEqual(
            len(list((folder / "holdout/char-3/targets").glob("*.txt"))), 1
        )
        self.assertFalse((folder / "train/char-5").exists())
        for dataset in config:
            p = next(Path(dataset["folder_path"]).glob("*.txt"))
            self.assertEqual(json.loads(p.read_text()), self.doc)
            self.assertEqual(p.with_suffix(".webp").read_bytes(), b"target")
            self.assertEqual(
                (Path(dataset["control_path_1"]) / (p.stem + ".jpg")).read_bytes(),
                b"reference",
            )

    def test_char5_photo_inventory(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp)
            folder = source / "char-5"
            folder.mkdir()
            Image.new("RGB", (150, 100), "navy").save(folder / "001.jpg")
            with patch.object(self.app, "SOURCE", source):
                state = self.client.get("/state").json()
            self.assertEqual(state["styles"]["char-5"], "Photo")
            self.assertEqual(state["images"]["char-5"], ["char-5/001.jpg"])
            self.assertEqual(state["splits"]["char-5"], 0)

    def test_all_both(self):
        import sqlite3
        from contextlib import closing

        import selection

        with closing(sqlite3.connect(":memory:")) as db:
            db.execute("CREATE TABLE pairs(ref,target,doc,approved,updated)")
            selection.init(db)
            inventory = {
                f"char-{i}": [f"char-{i}/{j}.png" for j in range(n)]
                for i, n in enumerate((45, 25, 5, 6, 35), 1)
            }
            for files in inventory.values():
                for name in files:
                    with db:
                        selection.change(
                            db, selection.Selection(name=name, role="both"), None
                        )
            for group in selection.plan(db, inventory):
                rows = group["entries"]
                for side in ("ref", "target"):
                    self.assertCountEqual(
                        [row[side] for row in rows], inventory[group["folder"]]
                    )
                self.assertTrue(all(row["ref"] != row["target"] for row in rows))

    def test_migrate_single_role_cleanup(self):
        import sqlite3
        from contextlib import closing

        with closing(sqlite3.connect(":memory:")) as db:
            db.executescript("""
            CREATE TABLE pairs(ref,target,doc,approved,updated);
            CREATE TABLE choices(name PRIMARY KEY,role,ref,target,updated,clean,clean_role);
            INSERT INTO choices VALUES('a','both','null','null',1,'a1','target');
            INSERT INTO choices VALUES('b','both','null','null',2,'b1','ref');
            """)
            self.app.sel.init(db)
            opts = self.app.sel.choices(db)
            self.assertEqual(self.app.sel.variant(opts, "a", "b"), "[null,null]")
            self.assertEqual(
                json.loads(self.app.sel.variant(opts, "b", "a")),
                [{"box": None, "clean": "b1"}, {"box": None, "clean": "a1"}],
            )

    def test_cleanup_by_role(self):
        import sqlite3
        from contextlib import closing

        app = self.app
        token = "a" * 32
        a, b = "char-4/a.png", "char-4/b.png"
        folder = app.cleanup.ROOT / a
        folder.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (150, 100), "red").save(folder / (token + ".png"))
        db_path = app.WORK / "role-test.sqlite3"
        with closing(sqlite3.connect(db_path)) as db:
            db.executescript("""
                CREATE TABLE pairs(ref,target,doc,approved,updated);
                CREATE TABLE splits(folder,holdout);
                INSERT INTO splits VALUES('char-4',0);
                CREATE TABLE choices(name PRIMARY KEY,role,ref,target,updated,clean);
            """)
            db.execute(
                "INSERT INTO choices VALUES(?,?,?,?,?,?)",
                (a, "both", "[0,0,50,50]", "[1,2,61,72]", 1, token),
            )
            db.execute(
                "INSERT INTO choices VALUES(?,?,?,?,?,?)",
                (b, "both", "null", "null", 1, None),
            )
            app.sel.init(db)
            for side in ("clean_ref", "clean_target"):
                self.assertEqual(app.sel.choices(db)[a][side], token)
            db.commit()
        with patch.object(app, "DB", db_path), patch.object(app.batch, "db", db_path):
            post = self.client.post
            get = self.client.get
            previous = post(
                "/selection",
                json={
                    "name": a,
                    "role": "both",
                    "ref": [0, 0, 50, 50],
                    "target": [1, 2, 61, 72],
                    "clean": token,
                    "clean_role": "target",
                    "updated": 1,
                },
            )
            self.assertEqual(previous.json()["clean"], token)
            original = get("/state").json()["choices"][a]
            self.assertIsNone(original["clean_ref"])
            self.assertEqual(original["clean_target"], token)
            changed = post("/selection", json={**original, "clean_ref": None}).json()
            self.assertEqual(changed["clean_target"], token)
            with Image.open(io.BytesIO(get(f"/crop/ref/{a}").content)) as im:
                self.assertEqual(im.getpixel((0, 0)), (0, 0, 128))
            # An independent reference cleanup should not alter the target.
            ref_token = "b" * 32
            Image.new("RGB", (150, 100), "lime").save(
                folder / (ref_token + ".preview.png")
            )
            changed = post(
                "/selection", json={**changed, "clean_ref": ref_token}
            ).json()
            self.assertEqual(changed["clean_target"], token)
            with closing(sqlite3.connect(db_path)) as db:
                app.sel.init(db)
                self.assertEqual(app.sel.choices(db)[a], changed)
            with patch.object(
                app.cleanup, "preview", return_value={"clean": "test"}
            ) as preview:
                for k, fresh, base in [
                    ("ref", False, ref_token),
                    ("target", False, token),
                    ("ref", True, None),
                ]:
                    response = post(
                        "/erase",
                        json={
                            "name": a,
                            "side": k,
                            "from_original": fresh,
                            "updated": changed["updated"],
                            "png": "test",
                        },
                    )
                    self.assertEqual(response.status_code, 200)
                    self.assertEqual(preview.call_args.args[2], base)
            expected = {
                "ref": ((50, 50), (0, 255, 0)),
                "target": ((60, 70), (255, 0, 0)),
            }
            for side, (size, color) in expected.items():
                with Image.open(io.BytesIO(get(f"/crop/{side}/{a}").content)) as im:
                    self.assertEqual(im.size, size)
                    self.assertEqual(im.getpixel((0, 0)), color)
            rows = get("/batch/preview").json()[3]["entries"]
            self.assertEqual(len(rows), 2)
            for row in rows:
                paths = app.sel.prepare(
                    app.file(row["ref"]), app.file(row["target"]), row["variant"]
                )
                idx = int(row["target"] == a)
                side = ("ref", "target")[idx]
                self.assertEqual(paths[idx].getpixel((0, 0)), expected[side][1])
                self.assertEqual(
                    post(
                        "/save", json={**row, "doc": self.doc, "approved": True}
                    ).status_code,
                    200,
                )
            dest = Path(post("/export").json()["path"])
            for row in json.loads((dest / "manifest.json").read_text()):
                side = "ref" if row["ref"] == a else "target"
                sub = "references" if side == "ref" else "targets"
                with Image.open(
                    dest / "train/char-4" / sub / (row["id"] + ".png")
                ) as im:
                    self.assertEqual(im.size, expected[side][0])
                    self.assertEqual(im.getpixel((0, 0)), expected[side][1])
            post("/selection", json={**changed, "clean_ref": None})
            remaining = get("/state").json()["pairs"]
            self.assertEqual([p["target"] for p in remaining], [a])
            # Reuse one rectangle, but read each role from its own image.
            shared = [10, 20, 65, 70]
            current = get("/state").json()["choices"][a]
            same = post(
                "/selection",
                json={
                    **current,
                    "clean_ref": ref_token,
                    "role": "both",
                    "ref": shared,
                    "target": shared,
                },
            ).json()
            for k, color in (("ref", (0, 255, 0)), ("target", (255, 0, 0))):
                with Image.open(io.BytesIO(get(f"/crop/{k}/{a}").content)) as im:
                    self.assertEqual(im.size, (55, 50))
                    self.assertEqual(im.getpixel((0, 0)), color)
            edited = post("/selection", json={**same, "target": [1, 2, 61, 72]}).json()
            self.assertEqual(edited["ref"], shared)
            self.assertEqual(edited["clean_target"], token)
            self.assertEqual(edited["clean_ref"], ref_token)

    def test_sam_thresholds(self):
        from PIL.PngImagePlugin import PngInfo
        from pydantic import ValidationError

        app = self.app
        name = "char-4/d.png"
        source = app.file(name)

        def predict(_, points, dest, box):
            field = Image.new("L", (150, 100))
            for x, level in enumerate([1, 49, 50, 85, 99]):
                field.putpixel((x, 5), level)
            info = PngInfo()
            info.add_text("sam_iou", "1.125")
            field.save(Path(dest) / "0.png", pnginfo=info)
            return [1.125]

        with patch.object(app.subject, "predict", side_effect=predict):
            item = app.subject.Prompt(name=name, side="ref", points=[[4, 5, 1]])
            answer = app.subject.preview(item, source, None)
        token = answer["masks"][0]
        self.assertEqual(answer["scores"], [1.125])
        result = self.client.get(f"/subject-map/{token}/{name}")
        self.assertEqual(result.headers["X-SAM-IoU"], "1.125")
        self.assertEqual(result.content[750:755], bytes([1, 49, 50, 85, 99]))
        default = self.client.get(f"/subject/{token}/{name}")
        self.assertEqual(
            Image.open(io.BytesIO(default.content)).getbbox(), (2, 5, 5, 6)
        )
        app.subject.mask(source, token, threshold=85, commit=True)
        for bad in (0, 100, 2.5):
            with self.assertRaises(ValidationError):
                app.sel.Subject(token=token, threshold=bad)
        for threshold, x in ((1, 0), (50, 2), (85, 3), (99, 4)):
            role = {"token": token, "enabled": True, "threshold": threshold}
            view = app.sel.view({"subjects": {"target": role}}, "target")
            self.assertEqual(view.get("threshold", 50), threshold)
            self.assertEqual("threshold" in view, threshold != 50)
            exported = app.sel.crop(source, view, transparent=True)
            self.assertEqual(exported.getchannel("A").getbbox(), (x, 5, 5, 6))
        old = app.sel.view(
            {"subjects": {"target": {"token": token, "enabled": True}}}, "target"
        )
        self.assertEqual(old, {"box": None, "cutout": token})

    def test_sam_waits_between_draft_checks(self):
        import sys
        from types import SimpleNamespace

        import sam_worker

        source = self.app.SOURCE / "char-4/a.png"
        requests = [
            {"source": str(source), "parts": ["hand"]},
            {"source": str(source), "points": [[3, 4, 1]]},
            {"source": str(source), "query": "dress"},
        ]
        stream = io.StringIO("".join(json.dumps(r) + "\n" for r in requests))
        with (
            patch.object(sys, "stdin", stream),
            patch.object(sam_worker, "time") as clock,
            patch.object(sam_worker, "select") as poll,
            patch.dict(
                sys.modules,
                sam31_adapter=SimpleNamespace(scan=lambda *a, **kw: []),
            ),
            patch.object(sam_worker, "segment_features", return_value=[]),
        ):
            clock.monotonic.side_effect = [10, 20, 22, 120, 180, 181]
            poll.select.side_effect = [([stream], [], [])] * 3 + [([], [], [])]
            sam_worker.serve_prompts(io.StringIO(), None, lambda *_: None)
        self.assertEqual(
            [call.args[-1] for call in poll.select.call_args_list], [90, 298, 200, 299]
        )

    def test_sam_quality_order(self):
        import torch

        from sam_worker import rank_masks

        fields = torch.tensor(
            [[[[1.0, -1.0, 0.0]], [[-2.0, 2.0, 1.0]], [[3.0, -1.0, 0.0]]]]
        )
        multi = {
            "high_res_multimasks": fields,
            "ious": torch.tensor([[1.25, 2.5, 1.5]]),
        }
        results = rank_masks(multi, None, (1, 3), [(0, 0, 1)])
        self.assertEqual([v for _, v in results], [1.5, 2.5])
        self.assertEqual((results[0][0] >= 50).tolist(), [[True, False, False]])
        single = {
            "high_res_masks": fields[:, 0:1].abs(),
            "ious": torch.tensor([[0.75]]),
        }
        results = rank_masks(multi, single, (1, 3), [])
        self.assertEqual([v for _, v in results], [0.75, 2.5, 1.5])

    def test_character_cutouts_and_pinned_reference(self):
        import sqlite3
        from contextlib import closing

        app = self.app
        db_path = app.WORK / "subject-test.sqlite3"
        with closing(sqlite3.connect(db_path)) as db:
            db.executescript("""
                CREATE TABLE pairs(ref,target,doc,approved,updated);
                CREATE TABLE splits(folder,holdout);
                INSERT INTO splits VALUES('char-4',0);
            """)
            app.sel.init(db)
        a, b, c = ("char-4/" + letter + ".png" for letter in "abc")

        def simulate(source, points, dest, box):
            self.assertEqual(source, app.file(a))
            alpha = Image.new("L", (150, 100))
            alpha.paste(255, (40, 20, 60, 60))
            alpha.save(Path(dest) / "0.png")
            return [0.91]

        post = self.client.post
        get = self.client.get
        with (
            patch.object(app, "DB", db_path),
            patch.object(app.batch, "db", db_path),
            patch.object(app.subject, "predict", side_effect=simulate) as predict,
        ):
            req = {"name": a, "side": "ref", "points": [[48, 30, 1]]}
            for box in (
                [0, 0, 0, 20],
                [0, 110, 20, 10],
                [-1, 0, 20, 20],
                [0, 0, 151, 100],
            ):
                self.assertEqual(
                    post("/subject", json={**req, "box": box}).status_code, 400
                )
            boxed = {"name": a, "side": "ref", "box": [30, 10, 70, 80]}
            for points in ([], [[32, 18, 0]], [[42, 30, 1], [72, 60, 0]]):
                response = post("/subject", json={**boxed, "points": points})
                self.assertEqual(response.status_code, 200, response.text)
                self.assertEqual(predict.call_args.args[3], tuple(boxed["box"]))
                self.assertEqual(predict.call_args.args[1], list(map(tuple, points)))
            for points in [[[0, 0, 0]], [[150, 25, 1]]]:
                self.assertEqual(
                    post("/subject", json={**req, "points": points}).status_code, 400
                )
            token = post("/subject", json=req).json()["masks"][0]
            self.assertEqual(get(f"/subject/{token}/{b}").status_code, 409)
            entry = {
                "name": a,
                "role": "both",
                "ref": [10, 10, 110, 80],
                "target": [0, 0, 80, 70],
                "clean_ref": None,
                "clean_target": None,
                "subjects": {"ref": {"token": token, "enabled": True}},
            }
            saved = post("/selection", json=entry).json()
            self.assertEqual(post("/subject", json=req).status_code, 409)
            for name in (b, c):
                self.assertEqual(
                    post("/selection", json={"name": name, "role": "both"}).status_code,
                    200,
                )
            self.assertEqual(
                post("/fixed", json={"name": a, "enabled": True}).json(), {"char-4": a}
            )
            rows = get("/batch/preview").json()[3]["entries"]
            self.assertEqual([(e["ref"], e["target"]) for e in rows], [(a, b), (a, c)])
            pair = {
                "ref": a,
                "target": b,
                "variant": rows[0]["variant"],
                "doc": self.doc,
                "approved": True,
            }
            self.assertEqual(post("/save", json=pair).status_code, 200)
            with Image.open(io.BytesIO(get(f"/crop/ref/{a}").content)) as im:
                self.assertEqual(im.size, (100, 70))
                self.assertEqual(im.getpixel((0, 0)), (192, 192, 192))
                self.assertEqual(im.getpixel((35, 15)), (0, 0, 128))
            with Image.open(io.BytesIO(get(f"/crop/target/{a}").content)) as im:
                self.assertEqual(im.size, (80, 70))
                self.assertEqual(im.getpixel((0, 0)), (0, 0, 128))
            exported = Path(post("/export").json()["path"]) / "train/char-4"
            with Image.open(
                next((exported / "cutouts/references").glob("*.png"))
            ) as im:
                self.assertEqual(im.getchannel("A").getbbox(), (30, 10, 50, 50))
            self.assertEqual(
                post("/selection", json={**saved, "ref": [80, 0, 130, 80]}).status_code,
                400,
            )
            saved["subjects"]["ref"]["enabled"] = False
            saved["subjects"]["target"] = {"token": token, "enabled": True}
            changed = post("/selection", json=saved).json()
            self.assertFalse(get("/state").json()["pairs"])
            with Image.open(io.BytesIO(get(f"/crop/target/{a}").content)) as im:
                self.assertEqual(im.getpixel((0, 0)), (192, 192, 192))
            subjects = dict(changed["subjects"])
            del subjects["target"]
            detached = post("/selection", json={**changed, "subjects": subjects})
            self.assertEqual(detached.status_code, 200, detached.text)
            self.assertEqual(detached.json()["subjects"], subjects)
            self.assertEqual(detached.json()["role"], changed["role"])
            self.assertEqual(detached.json()["target"], changed["target"])
            changed = detached.json()
            self.assertEqual(
                post(
                    "/selection", json={**changed, "subjects": entry["subjects"]}
                ).status_code,
                200,
            )
            state = get("/state").json()
            self.assertTrue(state["pairs"][0]["approved"])
            self.assertEqual(
                post(
                    "/selection", json={**state["choices"][a], "role": "target"}
                ).status_code,
                200,
            )
            self.assertFalse(get("/state").json()["fixed"])

    def test_gpu_handoff(self):
        app = self.app
        # Exercise startup without contacting a real server or caching
        # observations from another test in this temporary workspace.
        runtime = self.enterContext(tempfile.TemporaryDirectory())
        self.enterContext(patch.dict(os.environ, XDG_RUNTIME_DIR=runtime))
        self.enterContext(patch.object(app.analysis_cache, "configure"))
        self.enterContext(patch.object(app.muse_server, "metadata"))
        self.enterContext(
            patch.object(app.muse_server, "port_busy", return_value=False)
        )
        with (
            patch.object(app.muse_server, "running", return_value=True),
            patch.object(app.muse_server, "prepare_muse_gpu") as park,
            patch.object(app.subprocess, "run") as start,
        ):
            app.wake()
            park.assert_not_called()
            start.assert_not_called()
            with app.lock:
                self.assertEqual(self.client.post("/unload").status_code, 409)
                self.assertEqual(self.client.post("/wake").status_code, 409)
            start.assert_not_called()
        with (
            patch.object(app.muse_server, "running", return_value=False),
            patch.object(app.subprocess, "run") as start,
            patch("gradio_client.Client") as client,
        ):
            with app.muse_server.render_lock():
                self.assertEqual(self.client.post("/wake").status_code, 409)
            client.assert_not_called()
            client.return_value.predict.return_value = "busy"
            with self.assertRaises(app.HTTPException):
                app.wake()
            start.assert_not_called()
            client.return_value.predict.return_value = "ready"
            self.assertEqual(self.client.post("/wake").json(), {"ok": True})
            client.return_value.predict.assert_called_with(api_name="/prepare_pairs")
            start.assert_called_once()
            self.assertIn("start-muse.sh", start.call_args.args[0][-1])
            self.assertIn("--unit=muse15-dflash", start.call_args.args[0])

    def test_magic_handoff_needs_a_valid_draft_before_muse_verification(self):
        import muse

        with (
            patch("gradio_client.Client") as client,
            patch.object(muse.muse_server, "stop_idle") as stop,
            patch.object(muse.muse_server, "ensure_muse") as wake,
        ):
            ref = Image.new("RGB", (256, 256))
            client.return_value.predict.return_value = ([],)
            with self.assertRaises(muse.MagicError):
                muse.magic_caption(ref, "Test")
            stop.assert_called_once()
            wake.assert_not_called()
            client.return_value.predict.return_value = (
                [{"role": "assistant", "content": json.dumps(self.doc)}],
            )
            self.assertEqual(muse.magic_caption(ref, "Test"), self.doc)
            wake.assert_called_once()

    def test_shared_muse_busy(self):
        app = self.app
        with (
            patch.object(app.muse_server, "running", return_value=True),
            patch.object(app.muse_server, "metadata"),
            patch.object(app.muse_server, "idle", return_value=False) as idle,
            patch.object(app.subprocess, "run") as stop,
        ):
            self.assertEqual(self.client.post("/unload").status_code, 409)
            stop.assert_not_called()
            idle.return_value = True
            self.assertEqual(self.client.post("/unload").status_code, 200)
            stop.assert_called_once_with(
                ["systemctl", "--user", "stop", "muse15-dflash"], check=True
            )

    def test_scene_cutout_versions(self):
        import sqlite3
        from contextlib import closing
        from copy import deepcopy

        app = self.app
        db_path = app.WORK / "versions.sqlite3"
        with closing(sqlite3.connect(db_path)) as db:
            db.executescript("""
                CREATE TABLE pairs(ref,target,doc,approved,updated);
                CREATE TABLE splits(folder,holdout);
                INSERT INTO splits VALUES('char-4',0);
            """)
            app.sel.init(db)
        post, get = self.client.post, self.client.get
        a, b = "char-4/a.png", "char-4/b.png"

        def plan(count=1):
            return get(f"/batch/preview?folder=char-4&count={count}").json()[0][
                "entries"
            ]

        def pixel(image):
            if isinstance(image, Path):
                with Image.open(image) as im:
                    return im.getpixel((0, 0))
            return image.getpixel((0, 0))

        gray, navy = (192, 192, 192), (0, 0, 128)
        with patch.object(app, "DB", db_path), patch.object(app.batch, "db", db_path):
            for name, role in [(a, "ref"), (b, "target")]:
                dest = app.subject.ROOT / name
                dest.mkdir(parents=True, exist_ok=True)
                token = "d" * 32
                mask = Image.new("L", (150, 100))
                mask.paste(255, (35, 20, 65, 80))
                mask.save(dest / (token + ".png"))
                item = {
                    "name": name,
                    "role": role,
                    "subjects": {role: {"token": token, "both": True}},
                    role: [10, 10, 130, 90],
                }
                result = post("/selection", json=item)
                self.assertEqual(result.status_code, 200, result.text)
                for mode, color in [("false", navy), ("true", gray)]:
                    with Image.open(
                        io.BytesIO(get(f"/crop/{role}/{name}?cutout={mode}").content)
                    ) as im:
                        self.assertEqual(im.size, (120, 80))
                        self.assertEqual(pixel(im), color)
            rows = plan()
            self.assertEqual(rows, plan(5))
            colors = [(navy, navy), (navy, gray), (gray, navy), (gray, gray)]
            self.assertEqual(len(rows), 4)
            for idx, (row, expected) in enumerate(zip(rows, colors)):
                doc = deepcopy(self.doc)
                doc["instruction_caption"]["high_level_instruction"] = (
                    f"Edit image 1 for version {idx}."
                )
                with patch("batch.suggest", return_value=doc) as call:
                    self.assertEqual(
                        app.batch.generate(row, "Keep the expression."), "draft"
                    )
                    left, right, _, note = call.call_args.args
                    self.assertEqual((pixel(left), pixel(right)), expected)
                    self.assertIn("Keep the expression.", note)
                    self.assertIn(
                        [
                            "Inspection priority",
                            "Remove the surroundings",
                            "Replace the plain gray",
                            "Both characters",
                        ][idx],
                        note,
                    )
                self.assertEqual(sum(r["state"] == "saved" for r in plan()), idx + 1)
            records = get("/state").json()["pairs"]
            self.assertEqual(len(records), 4)
            for record in records:
                saved = post("/save", json={**record, "approved": True})
                self.assertEqual(saved.status_code, 200, saved.text)
                self.assertEqual(post("/save", json=record).status_code, 409)
            result = post("/export").json()
            self.assertEqual((result["count"], result["skipped"]), (2, 2))
            exported = Path(result["path"])
            manifest = json.loads((exported / "manifest.json").read_text())
            self.assertEqual(
                {r["variant"] for r in manifest},
                {rows[0]["variant"], rows[2]["variant"]},
            )
            folder = exported / "train/char-4"
            self.assertFalse((folder / "cutouts/targets").exists())
            self.assertEqual(len(list((folder / "targets").glob("*.txt"))), 2)
            for row in manifest:
                self.assertEqual(pixel(folder / "targets" / (row["id"] + ".png")), navy)
                idx = 2 if row["variant"] == rows[2]["variant"] else 0
                self.assertEqual(
                    pixel(folder / "references" / (row["id"] + ".png")), colors[idx][0]
                )
                self.assertIn(
                    f"version {idx}.",
                    (folder / "targets" / (row["id"] + ".txt")).read_text(),
                )
            # Review and holdout retain all four versions and their own captions.
            self.assertEqual(post("/split/char-4/1").status_code, 200)
            held = post("/export").json()
            self.assertEqual((held["count"], held["skipped"]), (4, 0))
            exported = Path(held["path"])
            self.assertEqual(json.loads((exported / "datasets.json").read_text()), [])
            manifest = json.loads((exported / "manifest.json").read_text())
            self.assertEqual(len(manifest), 4)
            folder = exported / "holdout/char-4"
            for row in manifest:
                idx = next(
                    i for i, r in enumerate(rows) if row["variant"] == r["variant"]
                )
                stem = row["id"]
                for sub, color in zip(("references", "targets"), colors[idx]):
                    self.assertEqual(pixel(folder / sub / (stem + ".png")), color)
                    self.assertEqual(
                        (folder / "cutouts" / sub / (stem + ".png")).exists(),
                        color == gray,
                    )
                self.assertIn(
                    f"version {idx}.",
                    (folder / "targets" / (stem + ".txt")).read_text(),
                )
            self.assertEqual(post("/split/char-4/0").status_code, 200)
            item = get("/state").json()["choices"][b]
            item["subjects"]["target"].update(both=False, enabled=True)
            self.assertEqual(post("/selection", json=item).status_code, 200)
            rejected = post("/export")
            self.assertEqual(rejected.status_code, 400)
            self.assertIn("scene target", rejected.json()["detail"])
            # Selecting a single version hides other records, restoring Both recovers them.
            item = get("/state").json()["choices"][b]
            item["subjects"]["target"].update(both=False, enabled=False)
            item = post("/selection", json=item).json()
            self.assertEqual(len(get("/state").json()["pairs"]), 2)
            self.assertEqual(post("/save", json=records[0]).status_code, 409)
            item["role"] = "both"
            item["subjects"]["target"].update(both=True, enabled=True)
            item["subjects"]["ref"] = item["subjects"]["target"]
            item["ref"] = item["target"]
            self.assertEqual(post("/selection", json=item).status_code, 200)
            self.assertEqual(len(get("/state").json()["pairs"]), 4)
            same = [r for r in plan() if r["ref"] == r["target"]]
            self.assertEqual(len(same), 2)
            for row in same:
                req = {**row, "doc": self.doc}
                with (
                    patch.object(app, "wake"),
                    patch.object(app, "suggest", return_value=self.doc) as call,
                ):
                    self.assertEqual(post("/suggest", json=req).status_code, 200)
                    left, right, _, note = call.call_args.args
                    self.assertNotEqual(pixel(left), pixel(right))
                    self.assertIn("Same source", note)
                self.assertEqual(post("/save", json=req).status_code, 200)
            self.assertEqual(len(get("/state").json()["pairs"]), 6)
            for key in [rows[0]["variant"], rows[3]["variant"]]:
                self.assertEqual(
                    post("/save", json={**req, "variant": key}).status_code, 409
                )

    def test_visual_pairing_and_feedback(self):
        import sqlite3
        from contextlib import closing

        import muse
        import visual

        app = self.app
        db_path = app.WORK / "visual-test.sqlite3"
        with closing(sqlite3.connect(db_path)) as db:
            db.executescript(
                "CREATE TABLE pairs(ref,target,doc,approved,updated); CREATE TABLE splits(folder,holdout);"
            )
            app.sel.init(db)
            for n in app.inventory()["char-4"]:
                with db:
                    app.sel.change(
                        db, app.sel.Selection(name=n, role="both"), app.file(n)
                    )

        def wait():
            for _ in range(200):
                if not app.batch.status()["running"]:
                    return
                time.sleep(0.01)
            self.fail("Visual batch did not finish")

        def describe(path, view):
            shot = {k: v.split()[0] for k, v in visual.TAGS.items()}
            idx = ord(path.stem) - ord("a")
            return dict(
                shot,
                pixels=[idx * 20] * 6,
                outfit="red",
                scene="park",
                hands=["resting", "raised", "holding", "hair"][idx],
            )

        get, post = self.client.get, self.client.post

        def preview():
            return get("/batch/preview?count=5&folder=char-4").json()

        def run(phase, prior):
            return post(
                "/batch/start",
                json={
                    "count": 5,
                    "folder": "char-4",
                    "action": phase,
                    "preview": prior,
                },
            )

        with (
            patch.object(app, "DB", db_path),
            patch.object(app.batch, "db", db_path),
            patch.object(app.batch, "wake"),
            patch.object(app, "wake"),
            patch.object(visual, "describe", side_effect=describe) as analyze,
        ):
            first = preview()
            self.assertEqual(len(first[0]["scan"]), 4)
            self.assertEqual(run("drafts", first).status_code, 409)
            self.assertEqual(run("scan", first).status_code, 200)
            wait()
            self.assertEqual(analyze.call_count, 4)
            groups = preview()
            self.assertEqual(groups[0]["scan"], [])
            pairs = groups[0]["entries"]
            self.assertEqual(
                len(
                    {(r["ref"], r["target"]) for r in pairs if r["ref"] != r["target"]}
                ),
                12,
            )
            observed = {
                "removed_overlays": [],
                "edit_request": "Set the scene in a café.",
            }
            with (
                self.stub_facts(),
                patch.object(muse, "magic_caption", return_value=self.doc) as magic,
                patch.object(
                    muse, "complete", side_effect=[observed, self.doc] * 6
                ) as complete,
            ):
                self.assertEqual(run("pilot", groups).status_code, 200)
                wait()
                self.assertEqual(complete.call_count, 10)
                self.assertEqual(magic.call_count, 5)
                self.assertEqual(run("drafts", groups).status_code, 409)
                updated = preview()[0]["entries"]
                self.assertEqual([r["state"] for r in updated].count("saved"), 5)
                self.assertEqual(
                    [(r["ref"], r["target"]) for r in updated],
                    [(r["ref"], r["target"]) for r in pairs],
                )
                row = get("/state").json()["pairs"][0]
                self.assertFalse(row["approved"])
                note = "Only change the hand gesture"
                response = post("/suggest", json={**row, "note": note})
                self.assertEqual(response.status_code, 200, response.text)
                self.assertEqual(magic.call_count, 6)
                parts, schema, *_ = complete.call_args.args
                self.assertEqual(
                    [p["type"] for p in parts], ["image_url", "image_url", "text"]
                )
                self.assertEqual(schema, muse.SCHEMA)
                for expected in [
                    note,
                    muse.FOCUS[row["focus"]],
                    muse.compact(self.doc),
                    muse.GUIDE,
                ]:
                    self.assertIn(expected, parts[-1]["text"])
                self.assertEqual(len(get("/state").json()["pairs"]), 5)
            a = get("/state").json()["choices"]["char-4/a.png"]
            post("/selection", json={**a, "ref": [10, 10, 100, 90]})
            self.assertEqual(len(preview()[0]["scan"]), 1)
            post("/fixed", json={"name": a["name"], "enabled": True})
            self.assertEqual({r["ref"] for r in preview()[0]["entries"]}, {a["name"]})

    def test_rank_visual_contrasts(self):
        from collections import Counter

        import visual

        base = {k: v.split()[0] for k, v in visual.TAGS.items()}
        base.update(outfit="blue shirt", scene="outdoor park", pixels=[100] * 8)
        examples = {
            "scene": dict(base, scene="library"),
            "pose": dict(base, pose="walking"),
            "camera": dict(base, view="profile", height="high", framing="full"),
            "subtle": dict(base, expression="smile"),
            "outfit": dict(base, outfit="white dress"),
        }
        for idx, shot in enumerate(examples.values()):
            shot["pixels"] = [101 + idx] * 8
        examples["duplicate"] = base
        ranked = visual.rank(list(examples), base, examples, Counter(), 6)
        self.assertEqual(
            [(r, f) for r, f, _ in ranked], [(f, f) for f in visual.FOCI[:5]]
        )

    def test_workflow(self):
        post = self.client.post

        def plan():
            return self.client.get("/batch/preview").json()

        def update(name, role, **other):
            result = post(
                "/selection",
                json={"name": "char-4/" + name + ".png", "role": role, **other},
            )
            self.assertEqual(result.status_code, 200, result.text)
            return result.json()

        def wait():
            for _ in range(200):
                if not self.app.batch.status()["running"]:
                    return
                time.sleep(0.01)
            self.fail("Worker did not finish")

        ref = update("a", "both", ref=[10, 10, 100, 85], target=[0, 0, 80, 75])
        self.assertEqual(plan()[3]["entries"][0]["state"], "blocked")
        self.assertEqual(
            post("/selection", json={**ref, "updated": 0}).status_code, 409
        )
        self.assertEqual(
            post("/selection", json={**ref, "ref": [0, 0, 151, 80]}).status_code, 400
        )
        update("d", "skip")
        ref = update(
            "a", "ref", ref=ref["ref"], target=ref["target"], updated=ref["updated"]
        )
        b = update("b", "target", target=[10, 5, 80, 85])
        previous = plan()
        update("c", "target", target=[10, 5, 80, 85])
        self.assertEqual(
            post("/batch/start", json={"preview": previous}).status_code, 409
        )
        self.assertEqual(len(plan()[3]["entries"]), 2)
        entered, release = Event(), Event()

        def suggest(a, b, doc, note, *, on_stage):
            on_stage("Testing")
            self.assertEqual((a.size, b.size), ((90, 75), (70, 80)))
            entered.set()
            release.wait(2)
            return self.doc

        with (
            patch.object(self.app.batch, "wake"),
            patch("batch.suggest", side_effect=suggest) as mock,
        ):
            self.assertEqual(
                post("/batch/start", json={"preview": plan()}).status_code, 200
            )
            self.assertTrue(entered.wait(2))
            self.assertEqual(post("/selection", json=ref).status_code, 409)
            self.assertTrue(post("/batch/pause").json()["stopping"])
            release.set()
            wait()
            self.assertEqual(
                [e["state"] for e in plan()[3]["entries"]], ["saved", "new"]
            )
            post("/batch/start", json={"preview": plan()})
            wait()
            self.assertEqual(mock.call_count, 2)
        self.assertEqual(
            post("/batch/start", json={"preview": plan()}).status_code, 400
        )
        drafts = [r for r in self.client.get("/state").json()["pairs"] if r["selected"]]
        self.assertEqual(len(drafts), 2)
        self.assertFalse(any(r["approved"] for r in drafts))
        approved = {**drafts[0], "approved": True}
        self.assertEqual(post("/save", json=approved).status_code, 200)
        self.assertEqual(
            Image.open(
                io.BytesIO(self.client.get("/crop/ref/char-4/a.png").content)
            ).size,
            (90, 75),
        )
        exported = Path(post("/export").json()["path"]) / "train/char-4"
        for folder, size in [("references", (90, 75)), ("targets", (70, 80))]:
            with Image.open(next((exported / folder).glob("*.png"))) as im:
                self.assertEqual(im.size, size)
        changed = update("a", "ref", updated=ref["updated"])
        self.assertEqual(plan()[3]["entries"][0]["state"], "new")
        self.assertEqual(post("/save", json=approved).status_code, 409)
        update("a", "ref", ref=ref["ref"], updated=changed["updated"])
        self.assertEqual(sum(p["approved"] for p in plan()[3]["entries"]), 1)
        self.assertEqual(
            post(
                "/erase",
                json={
                    "name": "char-4/b.png",
                    "updated": b["updated"],
                    "png": "broken",
                    "side": "ref",
                },
            ).status_code,
            400,
        )


if __name__ == "__main__":
    unittest.main()
