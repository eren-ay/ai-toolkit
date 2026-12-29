"""Description drafts and reviewed pair inputs. Runs without GPU or the live library."""

import json
import sqlite3
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from fastapi import FastAPI
from fastapi.testclient import TestClient
from PIL import Image

import descriptions as desc
import framing
import muse
import selection
import visual
from batch import Queue


class DescriptionTests(unittest.TestCase):
    def setUp(self):
        tmp = self.enterContext(tempfile.TemporaryDirectory())
        self.root = Path(tmp)
        self.src = self.root / "originals"
        (self.src / "char-1").mkdir(parents=True)
        self.names = ["char-1/a.png", "char-1/b.png"]
        for n, color in zip(self.names, ["red", "blue"], strict=True):
            Image.new("RGB", (40, 60), color).save(self.src / n)
        self.gate = threading.Lock()
        app = FastAPI()
        self.library = desc.install(
            app,
            self.root,
            self.src,
            lambda: {"char-1": self.names},
            lambda: None,
            self.gate,
        )
        self.client = self.enterContext(TestClient(app))
        self.fields = {
            g: {k: f"test {k}" for k in keys} for g, keys in desc.FIELDS.items()
        }
        self.enterContext(
            patch.object(
                desc.sa,
                "analyze",
                side_effect=lambda images: [
                    (np.zeros((60, 40), dtype=np.uint8), {}) for im in images
                ],
            )
        )
        self.infer = self.enterContext(
            patch.object(muse, "complete", return_value=self.fields)
        )

    def generate(self):
        self.library.start()
        until = time.monotonic() + 3
        while self.library.active and time.monotonic() < until:
            time.sleep(0.01)
        self.assertFalse(self.gate.locked())
        self.assertFalse(self.library.error)
        self.assertEqual(self.library.failures, {})

    def edit(self, i=0):
        record = self.library.get(self.names[i])
        return {k: record[k] for k in desc.Edit.model_fields}

    def chat_payload(self):
        item = self.edit()
        del item["reviewed"]
        return dict(item, scope="overview.summary", message="Shorten the summary")

    def test_chat_uses_draft_and_history_without_saving(self):
        self.generate()
        before = self.edit()
        item = self.chat_payload()
        item["description"]["overview"]["summary"] = "Manual change"
        item["history"] = [{"question": "Check the pose", "answer": "Pose checked"}]
        self.infer.return_value = {
            "reply": "Here is a revision.",
            "changes": [{"field": "overview.summary", "value": "Revised summary"}],
        }
        response = self.client.post("/descriptions/chat", json=item)
        self.assertEqual(response.status_code, 200)
        self.assertEqual(
            response.json()["changes"], {"overview.summary": "Revised summary"}
        )
        content, schema, _, _ = self.infer.call_args.args
        self.assertEqual(content[0]["type"], "image_url")
        self.assertIn("Manual change", content[-1]["text"])
        self.assertIn("Pose checked", content[-1]["text"])
        fields = schema["properties"]["changes"]["items"]["properties"]["field"]
        self.assertEqual(fields["enum"], ["overview.summary"])
        self.assertEqual(before, self.edit())

    def test_chat_can_fill_a_blank_draft_field_without_relaxing_save_checks(self):
        self.generate()
        item = self.chat_payload()
        item["description"]["overview"]["summary"] = ""
        self.infer.return_value = {
            "reply": "Here's a summary.",
            "changes": [{"field": "overview.summary", "value": "New wording"}],
        }
        response = self.client.post("/descriptions/chat", json=item)
        self.assertEqual(
            response.json()["changes"], {"overview.summary": "New wording"}
        )
        edit = {**self.edit(), "description": item["description"]}
        self.assertEqual(
            self.client.post("/descriptions/save", json=edit).status_code, 422
        )

    def test_chat_checks_versions_and_lock_before_and_after_inference(self):
        self.generate()
        item = self.chat_payload()
        self.infer.reset_mock()

        def post(**kw):
            return self.client.post("/descriptions/chat", json={**item, **kw})

        self.assertEqual(post(message="  ").status_code, 422)
        self.assertEqual(post(message="x" * 1201).status_code, 422)
        self.assertEqual(post(scope="reviewed").status_code, 422)
        self.assertEqual(post(description={}).status_code, 422)
        self.assertEqual(post(version=0).status_code, 409)
        self.assertEqual(post(sha256="old").status_code, 409)
        with self.gate:
            self.assertEqual(post().status_code, 409)
        self.infer.assert_not_called()

        def concurrent_edit(*args):
            self.library.save(desc.Edit(**self.edit()))
            return {"reply": "Looks good", "changes": []}

        self.infer.side_effect = concurrent_edit
        self.assertEqual(post().status_code, 409)
        self.assertFalse(self.gate.locked())

    def test_chat_rejects_unknown_or_out_of_scope_fields(self):
        self.generate()
        item = self.chat_payload()
        for field in ("reviewed", "pose.action", "overview.summary"):
            self.infer.return_value = {
                "reply": "OK",
                "changes": [
                    {
                        "field": field,
                        "value": "x" * 1201
                        if field == "overview.summary"
                        else "edited",
                    }
                ],
            }
            with self.assertLogs(desc.LOG, level="ERROR"):
                response = self.client.post("/descriptions/chat", json=item)
            self.assertEqual(response.status_code, 503)
            self.assertFalse(self.gate.locked())
        self.assertEqual(self.edit()["version"], 1)

    def test_resume_and_digest(self):
        self.generate()
        self.assertEqual(self.infer.call_count, 2)
        self.generate()
        self.assertEqual(self.infer.call_count, 2)
        record = self.edit()
        self.assertEqual(self.library.status()["images"][0]["state"], "draft")
        self.assertEqual(len(self.client.get("/descriptions/export").json()), 2)
        record.update(reviewed=True)
        record["description"]["camera"]["pitch"] = "slight downward angle"
        self.assertEqual(
            self.client.post("/descriptions/save", json=record).status_code, 200
        )
        self.assertEqual(
            self.client.post("/descriptions/save", json=record).status_code, 409
        )
        self.assertEqual(
            len(list((self.root / "description-history").glob("*/*.json"))), 1
        )
        self.assertEqual(
            self.library.reviewed(self.names[0])["camera"]["pitch"],
            "slight downward angle",
        )
        self.generate()
        self.assertEqual(self.infer.call_count, 2)
        Image.new("RGB", (40, 60), "green").save(self.src / self.names[0])
        self.assertIsNone(self.library.reviewed(self.names[0]))
        self.generate()
        self.assertEqual(self.infer.call_count, 3)
        self.assertIsNone(self.library.reviewed(self.names[0]))

    def test_clean_asset_invalidation_and_correct_framing_input(self):
        name = self.names[0]
        token = "c" * 32
        root = self.root / "cleanup"
        folder = root / name
        folder.mkdir(parents=True)
        asset = folder / (token + ".png")
        Image.new("RGB", (40, 60), "green").save(asset)
        opts = {name: {"role": "ref", "ref": [4, 5, 32, 49], "clean_ref": token}}
        with (
            patch.object(desc.views, "get_choices", return_value=opts),
            patch.object(desc.views.cleanup, "ROOT", root),
        ):
            self.generate()
            scene = next(v for v in self.library.catalog().values() if v.edit)
            item = {"image": scene.key, "sha256": scene.revision}
            with patch.object(framing, "check", return_value={}) as check:
                self.assertEqual(
                    self.client.post("/descriptions/framing", json=item).status_code,
                    200,
                )
                image = check.call_args.args[0]
                self.assertEqual(image.size, (28, 44))
                self.assertEqual(image.getpixel((5, 6)), (0, 128, 0))
            Image.new("RGB", (40, 60), "pink").save(asset)
            self.assertEqual(
                self.client.post("/descriptions/framing", json=item).status_code, 409
            )
            self.generate()
            self.assertEqual(self.infer.call_count, 4)

    def test_schema_recovery_and_matte(self):
        items = list(self.fields.items())
        self.infer.side_effect = [
            ValueError(
                "Muse returned invalid image_description JSON after two attempts."
            ),
            dict(items[:6]),
            dict(items[6:]),
        ]
        self.assertEqual(desc.generate_fields([]), self.fields)
        for call in self.infer.call_args_list[1:]:
            self.assertEqual(len(call.args[1]["required"]), 6)
        self.fields["overview"]["summary"] = (
            "A seated person in a gray coat against a flat gray matte background, legs crossed."
        )
        self.assertEqual(
            desc.cutout_fields(self.fields)["overview"]["summary"],
            "A seated person in a gray coat, legs crossed.",
        )
        self.assertIn("matte", self.fields["overview"]["summary"])

    def test_guard_and_validation(self):
        with self.gate:
            self.assertEqual(self.client.post("/descriptions/start").status_code, 409)
        self.generate()
        self.assertEqual(
            self.client.get(
                "/descriptions/item", params={"name": "../secrets"}
            ).status_code,
            404,
        )
        record = self.edit()
        del record["description"]["face"]["eyes"]
        self.assertEqual(
            self.client.post("/descriptions/save", json=record).status_code, 422
        )
        self.assertEqual(self.edit()["version"], 1)
        self.assertIsNone(self.library.status()["images"][0]["face_width"])

    def test_context_direction_and_changed_views(self):
        self.generate()
        hints = self.library.hints
        self.assertFalse(hints(*self.names, "[null,null]"))
        record = self.edit()
        record["description"]["camera"]["pitch"] = "camera down"
        record["description"]["overlays"]["watermarks"] = "corner watermark"
        record["description"]["scene"]["setting"] = "park bench"
        record["description"]["outfit"]["upper_body"] = "teal jacket"
        record.update(reviewed=True)
        self.library.save(desc.Edit(**record))
        full = hints(*self.names, "[null,null]")["reviewed"]
        self.assertIn('"reference":', full)
        self.assertNotIn('"target":', full)
        rev = hints(*reversed(self.names), "[null,null]")["reviewed"]
        self.assertIn('"target":', rev)
        for fact in ["camera down", "park bench", "teal jacket"]:
            self.assertIn(fact, full)
        self.assertNotIn("identity_reference", full)
        self.assertNotIn("corner watermark", full)
        self.assertFalse(hints(*self.names, json.dumps([[1, 2, 30, 40], None])))

    def test_edit_matching_cache_and_stale_keys(self):
        name = self.names[0]
        opts = {name: {"role": "both", "ref": [0, 2, 30, 40], "target": [0, 2, 30, 40]}}
        with patch.object(desc.views, "get_choices", return_value=opts):
            self.generate()
            self.assertEqual(self.infer.call_count, 3)
            self.assertEqual(self.library.reused, 1)
            items = [v for v in self.library.catalog().values() if v.edit]
            self.assertEqual(len(items), 2)
            ref, target = items
            self.assertNotEqual(ref.key, target.key)
            original = self.library.get(name)
            sibling = self.library.get(target.key)
            doc = self.library.get(ref.key)
            self.assertEqual(sibling["pixels"], doc["pixels"])
            self.assertEqual(doc["source"]["height"], 38)
            data = {k: doc[k] for k in desc.Edit.model_fields}
            data.update(image=ref.key, reviewed=True)
            data["description"]["camera"]["pitch"] = "new crop"
            self.assertEqual(
                self.client.post("/descriptions/save", json=data).status_code, 200
            )
            self.assertEqual(self.library.get(target.key), sibling)
            self.assertEqual(self.library.get(name), original)
            self.assertIn(
                "new crop",
                self.library.hints(*self.names, json.dumps([ref.edit, None]))[
                    "reviewed"
                ],
            )
            self.assertEqual(
                {},
                self.library.hints(
                    *reversed(self.names), json.dumps([None, target.edit])
                ),
            )
            self.library.item_path(target).unlink()
            with patch.object(self.library, "wake") as wake:
                self.generate()
                wake.assert_not_called()
            self.assertEqual(self.library.get(target.key), sibling)
            self.assertEqual(self.infer.call_count, 3)
            opts[name]["ref"] = [0, 3, 30, 40]
            self.assertFalse(
                self.library.hints(*self.names, json.dumps([opts[name]["ref"], None]))
            )
            self.assertEqual(
                self.client.post("/descriptions/save", json=data).status_code, 409
            )
            self.assertEqual(
                self.client.get(
                    "/descriptions/pixels", params={"name": ref.key}
                ).status_code,
                409,
            )
            self.generate()
            self.assertEqual(self.infer.call_count, 4)
            self.assertEqual(len(self.client.get("/descriptions/export").json()), 4)
            opts[name]["ref"] = ref.edit
            self.assertTrue(self.library.get(ref.key)["reviewed"])

    def test_disabled_cutout_is_reviewable_and_isolated(self):
        from io import BytesIO

        name = self.names[0]
        token = "1" * 32
        root = self.root / "subjects"
        folder = root / name
        folder.mkdir(parents=True)
        mask = Image.new("L", (40, 60))
        mask.paste(255, (5, 5, 25, 50))
        mask.save(folder / (token + ".png"))
        opts = {
            name: {
                "role": "both",
                "subjects": {"target": {"token": token, "enabled": False}},
            }
        }
        with (
            patch.object(desc.views, "get_choices", return_value=opts),
            patch.object(desc.views.subject, "ROOT", root),
        ):
            self.generate()
            row = next(
                r for r in self.library.status()["images"] if r["kind"] == "cutout"
            )
            self.assertFalse(row["active"])
            doc = self.library.get(row["key"])
            self.assertEqual(doc["description"]["scene"]["background"], "removed")
            self.assertNotEqual(
                self.library.get(name)["description"]["scene"]["background"], "removed"
            )
            im = Image.open(
                BytesIO(
                    self.client.get(
                        "/descriptions/pixels", params={"name": row["key"]}
                    ).content
                )
            )
            self.assertEqual(im.getpixel((1, 1)), (192, 192, 192))
            self.assertEqual(im.getpixel((10, 10)), (255, 0, 0))
            request = {
                "image": row["key"],
                "version": doc["version"],
                "sha256": doc["sha256"],
                "description": doc["description"],
                "message": "Check the background",
            }
            result = {
                "reply": "Checked",
                "changes": [{"field": "scene.background", "value": "wall"}],
            }
            with patch.object(muse, "complete", return_value=result) as complete:
                response = self.client.post("/descriptions/chat", json=request)
                content = complete.call_args.args[0]
                self.assertEqual(content[0], muse.photo(im))
                self.assertIn(desc.CUTOUT_GUIDE, content[-1]["text"])
                self.assertEqual(response.json()["changes"], {})
            self.assertEqual(self.library.get(row["key"]), doc)
            opts[name]["subjects"]["target"]["enabled"] = True
            self.assertEqual(self.library.get(row["key"]), doc)
            self.assertTrue(
                next(
                    r for r in self.library.status()["images"] if r["kind"] == "cutout"
                )["active"]
            )

    def test_reviewed_originals_skip_extra_scan_and_feed_the_batch(self):
        self.names.append("char-1/c.png")
        Image.new("RGB", (40, 60), "white").save(self.src / self.names[-1])
        self.generate()
        db = self.root / "reviews.sqlite3"
        queue = Queue(
            db, self.library.inventory, lambda n: self.src / n, lambda: None, self.gate
        )
        queue.library = self.library
        con = sqlite3.connect(db)
        self.addCleanup(con.close)
        with con:
            con.executescript(
                "CREATE TABLE pairs(ref,target,doc,approved,updated); CREATE TABLE splits(folder,holdout);"
            )
            selection.init(con)
            con.commit()
            for i, name in enumerate(self.names):
                selection.change(
                    con, selection.Selection(name=name, role="both"), self.src / name
                )
                con.commit()
                self.assertFalse(self.library.reviewed(name))
                record = self.edit(i)
                record["description"]["camera"]["pitch"] = f"reviewed angle {i}"
                record.update(reviewed=True)
                self.library.save(desc.Edit(**record))
        group = queue.preview(5)[0]
        self.assertFalse(group["scan"])
        row = group["entries"][0]
        with (
            patch("batch.suggest", side_effect=RuntimeError("offline")) as suggest,
            self.assertRaisesRegex(RuntimeError, "offline"),
        ):
            queue.generate(row, "")
        self.assertIn(
            f"reviewed angle {self.names.index(row['target'])}",
            suggest.call_args.kwargs["reviewed"],
        )
        with con:
            name = self.names[0]
            selection.change(
                con,
                selection.Selection(
                    name=name,
                    role="both",
                    ref=[1, 1, 38, 55],
                    updated=selection.choices(con)[name]["updated"],
                ),
                self.src / name,
            )
        self.assertEqual(len(queue.preview(5)[0]["scan"]), 1)

    def test_visual_matching(self):
        a, b = [
            visual.reviewed_profile(self.src / name, self.fields) for name in self.names
        ]
        self.assertLess(visual.metrics(a, b)["outfit"], 0.05)
        b["outfit"] = "striped red shorts"
        self.assertGreater(visual.metrics(a, b)["outfit"], 0.8)
        legacy = {k: tags.split()[0] for k, tags in visual.TAGS.items()}
        legacy.update(outfit="red", scene="sky", pixels=b["pixels"])
        self.assertEqual(set(visual.metrics(a, legacy)), set(visual.FOCI))

    def test_examples_and_edge_hints(self):
        mask = np.zeros((120, 100), dtype=np.uint8)
        mask[-2:, 40:63] = 9
        mask[:2, 0] = 6
        guide = framing.guide(framing.EXAMPLES[0][0], mask)
        self.assertNotIn(framing.EXAMPLES[0][1], guide)
        self.assertIn(framing.EXAMPLES[1][1], guide)
        self.assertIn("footwear at bottom", guide)
        self.assertNotIn("hand at left", guide)

    def test_framing_is_read_only(self):
        self.generate()
        initial = self.library.get(self.names[0])
        item = {k: initial[k] for k in ("image", "sha256")}
        url = "/descriptions/framing"
        with self.gate:
            self.assertEqual(self.client.post(url, json=item).status_code, 409)
        self.assertEqual(
            self.client.post(url, json={**item, "sha256": "stale"}).status_code, 409
        )
        self.infer.return_value = {
            "camera": {"framing": "A", "visible_boundaries": "B"},
            "pose": {"feet": "C"},
            "outfit": {"footwear": "D"},
        }
        self.assertEqual(
            self.client.post(url, json=item).json(), self.infer.return_value
        )
        parts, schema, _, _ = self.infer.call_args.args
        self.assertTrue(muse.valid_observation(self.infer.return_value, schema))
        self.assertEqual([v["type"] for v in parts], ["image_url", "image_url", "text"])
        self.assertIn("bottom 30 percent", parts[-1]["text"])
        self.assertNotIn("test visible_boundaries", parts[-1]["text"])
        self.assertFalse(self.gate.locked())
        self.assertEqual(initial, self.library.get(self.names[0]))

    def test_pause_and_resume(self):
        started = threading.Event()
        proceed = threading.Event()

        def pause_at_wake():
            started.set()
            proceed.wait(3)

        with patch.object(self.library, "wake", side_effect=pause_at_wake):
            self.library.start()
            self.assertTrue(started.wait(3))
            self.assertTrue(self.library.pause()["pausing"])
            proceed.set()
            self.assertTrue(self.gate.acquire(timeout=3))
            self.gate.release()
        self.infer.assert_not_called()
        self.generate()
        self.assertEqual(self.infer.call_count, 2)
