"""Offline coverage for reusable image analysis and pair-specific work."""

import io
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from PIL import Image

import analysis_cache as cache
import detail_views
import garment
import image_facts
import muse


def reply(value):
    return io.BytesIO(
        json.dumps(
            {
                "choices": [
                    {"finish_reason": "stop", "message": {"content": json.dumps(value)}}
                ]
            }
        ).encode()
    )


class AnalysisTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "test.sqlite3"
        self.enterContext(
            patch.object(cache, "current", cache.Cache(self.path, "A", "B"))
        )
        self.image = Image.new("RGB", (320, 340), "blue")
        self.photos = [
            muse.photo(self.image),
            muse.photo(Image.new("RGB", (320, 340), "red")),
        ]

    def test_facts_follow_view_across_role_and_restart(self):
        def facts(color):
            return {
                k: [] if k == "marks" else "unknown" if "enum" in spec else color
                for k, spec in image_facts.SCHEMA["properties"].items()
            }

        with patch.object(
            muse.urllib.request,
            "urlopen",
            side_effect=[
                reply(facts("blue")),
                reply(facts("red")),
                reply(facts("green")),
            ],
        ) as send:
            result = image_facts.inspect(self.photos, muse.complete)
            result.observations["reference"]["outfit"] = "mutated"
            cache.current = cache.Cache(self.path, "A", "B")
            reversed_pair = image_facts.inspect(self.photos[::-1], muse.complete)
            self.assertEqual(reversed_pair.observations["target"]["outfit"], "blue")
            self.assertEqual(reversed_pair.observations["reference"]["outfit"], "red")
            self.assertEqual(send.call_count, 2)
            new = muse.photo(self.image.crop((0, 0, 200, 180)))
            image_facts.inspect([new, self.photos[0]], muse.complete)
            self.assertEqual(send.call_count, 3)

    def test_request_and_model_change_and_no_caption_reuse(self):
        def ask(prompt="Describe", name="visible_outfit"):
            return muse.complete(
                [self.photos[0], {"type": "text", "text": prompt}],
                muse.schema_object({"outfit": muse.STRING}),
                name,
                180,
            )

        with patch.object(
            muse.urllib.request,
            "urlopen",
            side_effect=lambda *a, **k: reply({"outfit": "blue shirt"}),
        ) as send:
            ask()
            ask()
            ask("Other instructions")
            self.assertEqual(send.call_count, 2)
            cache.current = cache.Cache(self.path, "C", "B")
            ask()
            for _ in range(2):
                ask(name="edit")
            self.assertEqual(send.call_count, 5)

    def test_invalid_responses_never_stick(self):
        with patch.object(
            muse.urllib.request,
            "urlopen",
            side_effect=[TimeoutError, reply({}), reply({"outfit": "OK"})],
        ) as send:
            args = (
                [self.photos[0]],
                muse.schema_object({"outfit": muse.STRING}),
                "visible_outfit",
                180,
            )
            with self.assertRaises(TimeoutError):
                muse.complete(*args)
            muse.complete(*args)
            self.assertEqual(muse.complete(*args), {"outfit": "OK"})
            self.assertEqual(send.call_count, 3)

    def test_only_new_sam_nouns_reach_worker(self):
        with patch.object(
            detail_views.subject,
            "locate",
            side_effect=lambda path, q: {k: [] for k in q},
        ) as locate:
            detail_views.detect(self.image, ("person", "hand"))
            detail_views.detect(self.image.copy(), ("hand", "face"))
            self.assertEqual(locate.call_args.args[1], ("face",))
            self.assertEqual(detail_views.detect(self.image, ("hand",)), {"hand": []})
            self.assertEqual(locate.call_count, 2)
            self.image.putpixel((10, 10), (1, 2, 3))
            detail_views.detect(self.image, ("hand",))
            cache.current = cache.Cache(self.path, "A", "new weights")
            detail_views.detect(self.image, ("hand",))
            self.assertEqual(locate.call_count, 4)

    def test_color_key_and_no_pixels_saved(self):
        person = SimpleNamespace(frame=self.image)
        bounds = (np.array([0.5, 0.5]), np.array([0.0, 0.0, 1.0, 1.0]))
        result = (self.image, ["blue"] * 3, ["#0000ff"] * 3, 100)
        with (
            patch.dict("os.environ", PAIR_SAM_GPU="1"),
            patch.object(garment, "region", return_value=bounds),
            patch.object(garment.subject, "predict", return_value=1) as worker,
            patch.object(garment, "measure", return_value=result),
        ):
            for _ in range(2):
                self.assertEqual(
                    garment.verify(person, "pants", "", "wear jeans", lambda _: None),
                    ("blue", "jeans"),
                )
            self.assertEqual(worker.call_count, 1)
            bounds[0][0] = 0.45
            garment.verify(person, "pants", "", "wear jeans", lambda _: None)
            self.assertEqual(worker.call_count, 2)
        self.assertNotIn(b"PNG", self.path.read_bytes())
