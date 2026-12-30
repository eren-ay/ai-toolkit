"""Adapter isolation checks without importing the user's private renderer."""

import io
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, call, patch

from PIL import Image

from generation import gpu
from generation.job_progress import Activity, report
from generation.model_choice import configure_adapter


class HandoffTests(unittest.TestCase):
    def setUp(self):
        tmp = self.enterContext(tempfile.TemporaryDirectory())
        self.enterContext(patch.dict(os.environ, XDG_RUNTIME_DIR=tmp))
        self.enterContext(patch.object(gpu, "check"))
        self.enterContext(patch.object(gpu.muse, "running", return_value=True))
        self.handoff = self.enterContext(patch.object(gpu, "handoff"))
        self.release = self.enterContext(patch.object(gpu.muse, "prepare_muse_gpu"))
        self.room = self.enterContext(patch.object(gpu, "room", return_value=30000))

    def test_no_automatic_reload_on_success_or_failure(self):
        with (
            gpu.exclusive(Mock()),
            self.assertRaisesRegex(RuntimeError, "GPU 0 is busy"),
            gpu.exclusive(Mock()),
        ):
            self.fail("Concurrent renderer admitted")
        with self.assertRaisesRegex(ValueError, "failed render"), gpu.exclusive(Mock()):
            raise ValueError("failed render")
        self.release.assert_not_called()
        self.assertEqual(self.handoff.call_args_list, [call("unload"), call("unload")])

    def test_release_weights_when_needed_then_wake_only_for_prompt(self):
        self.room.side_effect = [22000, 30000]
        with gpu.exclusive(Mock()):
            self.release.assert_called_once()
        self.handoff.assert_called_once_with("unload")
        gpu.request_muse(Mock())
        self.assertEqual(self.handoff.call_args_list, [call("unload"), call("wake")])

    def test_busy_muse_blocks_handoff(self):
        self.handoff.side_effect = RuntimeError("busy")
        with self.assertRaisesRegex(RuntimeError, "busy"), gpu.exclusive(Mock()):
            self.fail("Busy Muse was interrupted")
        self.release.assert_not_called()


class ProgressTests(unittest.TestCase):
    def test_child_steps_end_when_saving(self):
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
            activity.update("Saving image")
            self.assertNotIn("step", activity.snapshot())
            self.assertEqual(activity.snapshot()["status"], "Saving image")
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
    def test_saved_person_reference_is_versioned_and_keeps_mask_pixels(self):
        import description_views
        import subject

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with patch.dict(os.environ, PAIR_TEST_WORK=str(root / "v5/refine/play")):
                from generation import reference_store as store

            source = root / "char-5"
            source.mkdir()
            name = "char-5/005.png"
            Image.new("RGB", (160, 160), "red").save(root / name)
            token = "1" * 32
            folder = root / "subjects" / name
            folder.mkdir(parents=True)
            mask = Image.new("L", (160, 160))
            mask.paste(255, (40, 0, 160, 160))
            mask_path = folder / (token + ".png")
            mask.save(mask_path)
            choice = {
                "role": "both",
                "ref": [20, 0, 150, 160],
                "subjects": {"ref": {"token": token}},
            }
            choices = {name: choice, "char-5/other.png": {"subjects": {"target": {}}}}
            with (
                patch.object(store, "SOURCE", source),
                patch.object(store, "CUTOUTS", root / "cutouts"),
                patch.object(store, "LIBRARY", {"005": root / name}),
                patch.object(subject, "ROOT", root / "subjects"),
                patch.object(description_views, "get_choices", return_value=choices),
            ):
                (key,) = store.cutouts()
                self.assertTrue(key.startswith("c5-005-"))
                self.assertTrue(store.thumbnail(key))
                self.assertFalse(store.CUTOUTS.exists())
                original, snapshot = store.ordered(["005", key], edit=True)
                self.assertEqual(original, str(root / name))
                self.assertEqual(store.ordered([key]), [snapshot])
                with Image.open(snapshot) as im:
                    self.assertEqual(im.size, (130, 160))
                    self.assertEqual(im.getpixel((0, 0)), (192, 192, 192))
                    self.assertEqual(im.getpixel((25, 0)), (255, 0, 0))
                choice["ref"] = None
                (updated,) = store.cutouts()
                self.assertNotEqual(updated, key)
                mask_path.unlink()
                self.assertFalse(store.cutouts())
                self.assertEqual(store.ordered([key]), [snapshot])
                for bad in (updated, "../" + key):
                    with self.assertRaises(ValueError):
                        store.photo(bad)

    def test_body_only_cutout_is_skipped_only_for_face_guidance(self):
        with patch.dict(os.environ, PAIR_TEST_WORK="/tmp/test/v5/refine/play"):
            from generation import reference_store as store

        scene = {
            "refs": ["room", "body", "portrait"],
            "backgrounds": [1],
            "faceless": [2],
        }
        self.assertEqual(store.identity_refs(scene), ["portrait"])
        self.assertEqual(scene["refs"], ["room", "body", "portrait"])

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
