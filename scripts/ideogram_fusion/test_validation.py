"""Missing detections, aligned seeds and matched changes between reference modes."""

import unittest
from validation import paired, compare_inputs, design, expected, NAMES


def record(model, value, seed=1, method="edit", case="balcony"):
    return dict(
        name=model,
        case=case,
        method=method,
        seed=seed,
        sface=value,
        ada=None,
        target=None,
        source=None,
        other=0.35,
        pose=0.17,
        silhouette=0.7,
        seconds=5,
    )


class ValidationTests(unittest.TestCase):
    def test_matches_and_missing_faces(self):
        rows = [
            record("base", 0.2),
            record("confirm", 0.4),
            record("base", 0.5, 2),
            record("confirm", None, 2),
            record("base", 0.6, 3),
            record("confirm", 0.1, 4),
        ]
        m = paired(rows, "base", "confirm")
        self.assertEqual((m["total"], m["valid"], m["wins"]), (2, 1, 1))
        self.assertAlmostEqual(m["sface"], 0.2)
        self.assertEqual(m["prior_sface"], 0.2)
        self.assertEqual(m["current_sface"], 0.4)
        self.assertEqual(m["margin"], 0.2)

    def test_no_cross_pairing(self):
        rows = [
            record("base", 0.1),
            record("confirm", 0.5, method="compact"),
            record("confirm", 0.3, case="cut"),
        ]
        self.assertEqual(paired(rows, "base", "confirm")["valid"], 0)
        self.assertIsNone(paired(rows, "base", "confirm")["sface"])

    def test_two_input_effect_is_separate(self):
        rows = [
            record("base", 0.4),
            record("base", 0.32, method="compact"),
            record("confirm", 0.2),
            record("confirm", 0.6, method="compact"),
        ]
        self.assertEqual(compare_inputs(rows, "base")["sface"], -0.08)
        self.assertEqual(compare_inputs(rows, "confirm")["sface"], 0.4)
        self.assertEqual(paired(rows, "base", "confirm")["wins"], 1)

    def test_design(self):
        reqs = list(expected({k: {"seed": 2705} for k in NAMES}))
        self.assertEqual(len(set(r[-1] for r in reqs)), 8)
        self.assertEqual({r[2] for r in reqs}, {2809, 3514})
        plan = design("balanced")
        self.assertEqual(len(plan), 3)
        self.assertEqual([d["guide"]["strength"] for d in plan], [0.12] * 3)
        self.assertEqual(
            [d.get("checkpoint") for d in plan],
            [None, ["uniform", 72], ["transfer", 24]],
        )
        with self.assertRaises(ValueError):
            design("off")


if __name__ == "__main__":
    unittest.main()
