"""Adapter isolation checks without importing the user's private renderer."""

import unittest
from unittest.mock import Mock

from generation.model_choice import configure_adapter


class GenerationTests(unittest.TestCase):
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
