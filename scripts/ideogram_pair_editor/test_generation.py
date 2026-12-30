"""Adapter isolation checks without importing the user's private renderer."""

import io
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from generation.model_choice import configure_adapter
from PIL import Image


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
                patch.object(store, "validate_face") as face,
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
                store.upload(body.getvalue())
                face.assert_called_once()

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
