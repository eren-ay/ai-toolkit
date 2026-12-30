"""Adapter isolation checks without importing the user's private renderer."""

import io
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from generation.job_progress import Activity, report
from generation.model_choice import configure_adapter
from PIL import Image


class ProgressTests(unittest.TestCase):
    def test_child_steps_end_when_muse_restarts(self):
        activity = Activity()
        with tempfile.TemporaryDirectory() as tmp:
            job = Path(tmp)
            activity.start("Preparing", "instruct", job)
            activity.update("Starting", child=job)
            self.assertEqual(activity.snapshot()["status"], "Starting")
            report(job, "Generating", 4, 12)
            data = activity.snapshot()
            self.assertTrue(data["busy"])
            self.assertEqual(data["id"], job.name)
            self.assertEqual(
                (data["status"], data["step"], data["total"]), ("Generating", 4, 12)
            )
            activity.update("Reloading Muse")
            self.assertNotIn("step", activity.snapshot())
            self.assertEqual(activity.snapshot()["status"], "Reloading Muse")
            activity.finish("Complete")
            self.assertFalse(activity.snapshot()["busy"])

    def test_failure_and_clock_reset_for_next_prompt(self):
        activity = Activity()
        with patch(
            "generation.job_progress.time.monotonic", side_effect=[2, 8, 12, 13]
        ):
            activity.start("Loading", "generate", Path("job"))
            activity.finish("Failed", failed=True)
            self.assertEqual(activity.snapshot()["elapsed"], 6)
            self.assertTrue(activity.snapshot()["failed"])
            activity.start("Preparing", "draft")
            data = activity.snapshot()
            self.assertEqual(data["elapsed"], 1)
            self.assertFalse(data["failed"])
            self.assertIsNone(data["id"])
            self.assertEqual(data["action"], "draft")


class GenerationTests(unittest.TestCase):
    def test_ordered_inputs_and_edit_uploads(self):
        with tempfile.TemporaryDirectory() as tmp:
            with patch.dict(
                os.environ, PAIR_TEST_WORK=str(Path(tmp) / "v5" / "refine" / "play")
            ):
                from generation import reference_store as store

            library = {str(i): Path(tmp) / f"{i}.png" for i in range(9)}
            for path in library.values():
                path.touch()
            with (
                patch.object(store, "LIBRARY", library),
                patch.object(store, "UPLOADS", Path(tmp) / "uploads"),
                patch.object(store, "has_face", return_value=True) as face,
            ):
                keys = list(library)[:8][::-1]
                self.assertEqual(store.ordered(keys), [str(library[k]) for k in keys])
                for invalid in [[], list(library), ["3", "3"], ["../photo"]]:
                    with self.assertRaises(ValueError):
                        store.ordered(invalid)
                body = io.BytesIO()
                Image.new("RGB", (256, 256)).save(body, "PNG")
                key = store.upload(body.getvalue(), edit=True)
                face.assert_not_called()
                self.assertIn(key, store.uploaded())
                self.assertEqual(
                    store.ordered([key], edit=True), [str(store.photo(key))]
                )
                with self.assertRaises(ValueError):
                    store.ordered([key])
                portrait = store.upload(body.getvalue())
                face.assert_called_once()
                self.assertTrue(portrait.startswith("u"))
                with patch.object(store, "has_face", return_value=False) as detect:
                    room = io.BytesIO()
                    Image.new("RGB", (320, 256), "gray").save(room, "PNG")
                    bg = store.upload(room.getvalue())
                    self.assertTrue(bg.startswith("b"))
                    self.assertIn(bg, store.uploaded())
                    paths = store.ordered([bg, portrait, "2"])
                    self.assertEqual(paths[0], str(store.photo(bg)))
                    self.assertEqual(
                        store.identity_refs({"refs": paths, "backgrounds": [1]}),
                        paths[1:],
                    )
                    self.assertEqual(
                        store.identity_refs({"refs": paths[:1], "backgrounds": [1]}), []
                    )
                    forced = store.upload(body.getvalue(), background=True)
                    self.assertTrue(forced.startswith("b"))
                    detect.assert_called_once()
                    with self.assertRaises(ValueError):
                        store.ordered([portrait, forced])

    def test_base_never_attaches_a_network(self):
        renderer = Mock()
        self.assertIsNone(configure_adapter(renderer, object(), "base", None))
        self.assertEqual(renderer.mock_calls, [])

    def test_mislabeled_job_is_rejected(self):
        for label, path in (("base", "weights"), ("v1_100", None)):
            renderer = Mock()
            with self.assertRaises(ValueError):
                configure_adapter(renderer, object(), label, path)
            self.assertEqual(renderer.mock_calls, [])

    def test_select_exact_checkpoint(self):
        renderer = Mock()
        model = object()
        digest = configure_adapter(renderer, model, "v1_100", "weights")
        renderer.attach.assert_called_once_with(model)
        renderer.select_adapter.assert_called_once_with(
            renderer.attach.return_value, "weights"
        )
        renderer.checksum.assert_called_once_with("weights")
        self.assertIs(digest, renderer.checksum.return_value)
