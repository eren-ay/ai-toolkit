"""Regression checks for dataset rotation and the matched training control."""

from collections import Counter
from types import SimpleNamespace
import unittest

from train import Recipe, make_plan


class RotationTest(unittest.TestCase):
    def make(self, n):
        return [
            dict(
                char=1,
                target=f"t{i}",
                ref=f"r{j}",
                rotation=j,
                anchor="p",
                single="a",
                two="b",
            )
            for i in range(36)
            for j in range(n)
        ]

    def setUp(self):
        self.ev = SimpleNamespace(
            views={r["target"]: dict(size=[640, 800]) for r in self.make(1)},
            box=lambda _: [10, 11, 400, 401],
        )

    def test_all_pairs_used(self):
        small = make_plan(self.make(2), self.ev, Recipe(), 432)
        expanded = make_plan(self.make(12), self.ev, Recipe(), 432)
        self.assertEqual(small[:72], expanded[:72])
        for a, b in zip(small, expanded, strict=True):
            for k in ["seed", "sigma", "kind", "target", "width", "height"]:
                self.assertEqual(a[k], b[k])
        for plan, n in [(small, 6), (expanded, 1)]:
            counts = Counter((r["target"], r["refs"][0][0]) for r in plan)
            self.assertEqual(set(counts.values()), {n})

    def test_odd_rotation_counts(self):
        rows = self.make(3)
        groups = make_plan(rows, self.ev, Recipe(), 108)
        self.assertEqual(len({(q["target"], q["refs"][0][0]) for q in groups}), 108)

    def test_bad_rotations(self):
        for data in [[], self.make(2)[:-2] + [self.make(2)[-1]], self.make(2) * 2]:
            with self.assertRaises(ValueError):
                make_plan(data, self.ev, Recipe(), 3)


class CaptionChecks(unittest.TestCase):
    def test_native_schema(self):
        from finalize_pairs import finish

        base_doc = dict(
            instruction_caption=dict(
                high_level_instruction="A neutral portrait of the character.",
                content_change_instructions=[
                    dict(type=t, desc="Describe the new appearance.")
                    for t in [
                        "character_reference:character_move",
                        "character_reference:character_modify",
                        "background_variation",
                        "perspective_shift",
                    ]
                ],
                content_that_stay_the_same=[
                    dict(
                        type="character_reference:character_same",
                        desc="Keep her identity.",
                    )
                ],
                style_change_instructions=[],
                style_that_stay_the_same=[],
            )
        )
        row = dict(target="1_09_target", ref="1_00_ref", rotation=4)
        base = {"single": base_doc, "two": base_doc}
        text = "Edit image1 to show a standing woman at the gym wearing blue leggings."
        edited = finish(row, base, text, {})
        ic = edited["single"]["instruction_caption"]
        self.assertEqual(ic["content_change_instructions"][-1]["type"], "text_remove")
        self.assertIn("image 1", ic["high_level_instruction"])
        row["ref"] = "1_00_ref_cut"
        ic = finish(row, base, text, {})["single"]["instruction_caption"]
        self.assertEqual(len(ic["content_change_instructions"]), 4)
        self.assertIn("gray backdrop", ic["content_change_instructions"][2]["desc"])
        self.assertNotIn("gray backdrop", str(base))
        for bad in [
            "Replace the woman with a different person in a red dress.",
            "Move the hand of the character shown in image 2.",
        ]:
            with self.assertRaises(ValueError):
                finish(row, base, bad, {})

    def test_paired_missing(self):
        from compare_pairs import LABELS, METRICS, compute

        rows = []
        for i in [0, 1]:
            m = {
                name: dict(box=[1] * 4, **dict.fromkeys(METRICS, 0.3))
                for name in LABELS
            }
            m["muse432_432"].update(
                gallery=[None, 0.4][i], pose=0.2, box=[None, [1] * 4][i]
            )
            rows.append(dict(models=m))
        stats = compute(rows)
        self.assertEqual(stats["muse432_432"]["detected"], 1)
        self.assertEqual(
            stats["repeat72_432"]["gallery_delta"],
            dict(wins=1, total=1, ties=0, mean=0.1),
        )
        self.assertEqual(stats["repeat72_432"]["pose_delta"]["wins"], 2)
