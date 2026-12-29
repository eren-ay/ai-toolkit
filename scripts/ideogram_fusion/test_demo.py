"""Replay accepts only the intended marked images and the matching experiment."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from demo import arguments, edit_request


class ReplayTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        out = self.out = Path(tmp.name)
        (out / "data").mkdir()
        (out / "eval" / "confirm").mkdir(parents=True)
        (out / "cases.json").write_text(
            json.dumps({"balcony": dict(seed=2705, ref="A", anchor="B", target="C")})
        )
        self.views = {
            k: dict(
                side="ref" if k != "C" else "target",
                role="both",
                pixels=k.lower() * 64,
                name=k + ".png",
            )
            for k in ("A", "B", "C")
        }
        (out / "views.json").write_text(json.dumps(self.views))
        for k in ("A", "B"):
            (out / "data" / (k.lower() * 64 + ".png")).touch()
        self.doc = dict(
            request=dict(
                case="balcony",
                method="compact",
                seed=2809,
                width=640,
                height=832,
                refs=[["A", 532480, None], ["B", 147456, [1, 2, 100, 101]]],
            ),
            settings=dict(guide=dict(strength=0.12)),
        )
        self.file = out / "eval/confirm/balcony-compact-2809.json"
        self.file.write_text(json.dumps(self.doc))

    def test_no_target_file_needed(self):
        r = edit_request(arguments([]), self.out)
        self.assertEqual(r.seed, 2809)
        self.assertEqual(r.preset, "balanced")
        self.assertTrue(r.compare)
        self.assertEqual(r.json, self.file)
        self.assertFalse((self.out / "data" / ("c" * 64 + ".png")).exists())
        self.assertEqual(r.portrait.name, "b" * 64 + ".png")
        self.assertEqual(r.reference.name, "a" * 64 + ".png")

    def test_deterministic_option_is_explicit(self):
        self.assertFalse(edit_request(arguments([]), self.out).repeatable)
        self.assertTrue(edit_request(arguments(["--repeatable"]), self.out).repeatable)

    def test_wrong_role_rejected(self):
        self.views["B"]["side"] = "target"
        (self.out / "views.json").write_text(json.dumps(self.views))
        with self.assertRaises(ValueError):
            edit_request(arguments([]), self.out)

    def test_wrong_seed_or_settings_rejected(self):
        self.doc["request"]["seed"] = 999
        self.file.write_text(json.dumps(self.doc))
        with self.assertRaises(ValueError):
            edit_request(arguments([]), self.out)
        self.doc["request"]["seed"] = 2809
        self.doc["settings"]["checkpoint"] = ["transfer", 24]
        self.file.write_text(json.dumps(self.doc))
        with self.assertRaises(ValueError):
            edit_request(arguments([]), self.out)


if __name__ == "__main__":
    unittest.main()
