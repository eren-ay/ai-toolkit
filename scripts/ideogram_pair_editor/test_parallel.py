"""The detail checks may overlap. Their order and prompt contents must not change."""

import io
import json
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image

import analysis_cache
import muse


class ParallelDetails(unittest.TestCase):
    def setUp(self):
        self.cache = analysis_cache.Cache()
        self.enterContext(patch.object(analysis_cache, "current", self.cache))
        pair = (Image.new("RGB", (32, 32), "navy"), Image.new("RGB", (32, 32), "red"))
        self.views = dict.fromkeys(["face", "hands", "outfit"], pair)

    def check_views(self, slots, complete, views=None):
        self.cache.detail_slots = slots
        phases = []
        with patch.object(muse, "complete", side_effect=complete):
            result = muse.read_views(
                self.views if views is None else views, "", phases.append, None, "hands"
            )
        return result, phases

    def test_parallel_matches_serial_inputs_and_assembly(self):
        calls = []
        gate = threading.Barrier(3, timeout=4)
        face_done = threading.Event()

        def answer(content, schema, name, tokens):
            key = content[-1]["text"]
            calls.append(json.dumps((content, schema, name, tokens)))
            return {"observations": key}

        def concurrent(*args):
            gate.wait()
            text = args[0][-1]["text"]
            if "pupils" in text:
                face_done.set()
            if "forearm" in text:
                self.assertTrue(face_done.wait(2))
            return answer(*args)

        reference, phases = self.check_views(1, answer)
        serial = sorted(calls)
        calls.clear()
        result, parallel_phases = self.check_views(3, concurrent)
        self.assertEqual(result, reference)
        self.assertEqual(serial, sorted(calls))
        self.assertEqual(len(phases), 3)
        self.assertEqual(len(parallel_phases), 1)
        self.assertLess(result.index("hands:"), result.index("face:"))

    def test_error_never_returns_partial_observations(self):
        def fail(content, *args):
            if "pupils" in content[-1]["text"]:
                raise TimeoutError
            return {"observations": "ok"}

        with self.assertRaises(TimeoutError):
            self.check_views(3, fail)

    def test_one_view_runs_on_caller(self):
        caller = threading.get_ident()

        def single(*args):
            self.assertEqual(caller, threading.get_ident())
            return {"observations": "ok"}

        _, phases = self.check_views(3, single, {"face": self.views["face"]})
        self.assertEqual(phases, ["Muse · Checking face"])

    def test_server_limits(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            import muse_server

            for slots, context, expected in [
                (1, 32768, 1),
                (2, 32768, 2),
                (4, 32768, 3),
                (3, 2048, 1),
            ]:
                props = {
                    "data": [
                        {
                            "id": "muse",
                            "owned_by": "vllm",
                            "root": str(muse_server.SNAPSHOTS / "test"),
                            "max_model_len": context,
                        }
                    ]
                }
                with (
                    patch.dict("os.environ", PAIR_MUSE_SLOTS=str(slots)),
                    patch.object(
                        analysis_cache.urllib.request,
                        "urlopen",
                        side_effect=[
                            io.BytesIO(json.dumps(props).encode()),
                            io.BytesIO(b'{"version":"test"}'),
                        ],
                    ),
                    patch.object(analysis_cache, "revision", return_value="test"),
                ):
                    analysis_cache.configure(root, muse_server.MUSE)
                self.assertEqual(analysis_cache.current.detail_slots, expected)
                self.assertEqual(
                    bool(analysis_cache.current.versions["muse"]), context == 32768
                )
