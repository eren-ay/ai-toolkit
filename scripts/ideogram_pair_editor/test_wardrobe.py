"""Verify garment evidence reaches both the summary and the structured edits."""

import json
import unittest
from unittest.mock import Mock, patch

import image_facts
import muse


class WardrobeTests(unittest.TestCase):
    def setUp(self):
        self.facts = image_facts.ImageFacts(
            "",
            [],
            {
                "reference": {"outfit": "yellow dress"},
                "target": {"outfit": "denim and black", "pose": "standing in profile"},
            },
        )
        self.draft = {
            "instruction_caption": {
                **{k: [] for k in muse.FIELDS[1:]},
                muse.FIELDS[0]: "Put the person in a new outfit.",
            }
        }

    def test_empty_pose_retains_outfit(self):
        row = {
            "changed": True,
            "outfit": "wearing blue flared jeans, a black crop top and a denim jacket",
            "other_edits": "",
        }
        with patch.object(muse, "complete", return_value=row):
            wardrobe = muse.check_outfit([], self.facts, "dress", "", "", Mock())
        pair = muse.Comparison([], "", "", None, self.facts, None, "", wardrobe)
        result, issues = muse.checked_caption(self.draft, pair)
        self.assertFalse(issues)
        first = result["instruction_caption"]
        high = first["high_level_instruction"]
        self.assertIn("standing in profile", high)
        self.assertIn("same person from image 1", high)
        self.assertIn("blue flared jeans", high)
        self.assertNotIn("wearing wearing", high)
        self.assertIn("denim jacket", json.dumps(first[muse.FIELDS[1]]))
        self.assertEqual(muse.checked_caption(result, pair)[0], result)

    def test_missing_clothes_in_summary(self):
        caption = self.draft["instruction_caption"]
        caption[muse.FIELDS[0]] = (
            "Show the same woman in image 1 sitting at a table in a new outfit."
        )
        caption[muse.FIELDS[1]] = [
            {
                "type": "character_reference:character_modify",
                "desc": "Change the outfit to a denim jacket and flared jeans.",
            }
        ]
        with patch.object(
            muse, "complete", return_value={"outfit": "a denim jacket and flared jeans"}
        ) as send:
            doc = muse.summarize_clothes(self.draft, ["source", "destination"], Mock())
        self.assertEqual(send.call_args.args[0][0], "destination")
        text = doc["instruction_caption"][muse.FIELDS[0]]
        self.assertIn("sitting at a table", text)
        self.assertIn("denim jacket and flared jeans", text)
        self.assertEqual(
            doc["instruction_caption"][muse.FIELDS[1]], caption[muse.FIELDS[1]]
        )

    def test_unchanged_or_unsupported(self):
        for outfit, changed in [
            ("a denim jacket", False),
            ("another outfit", True),
            ("the dress in image 2", True),
        ]:
            with patch.object(
                muse,
                "complete",
                return_value={
                    "changed": changed,
                    "outfit": outfit,
                    "other_edits": "standing",
                },
            ):
                self.assertIsNone(
                    muse.check_outfit([], self.facts, "dress", "", None, Mock())
                )

    def test_no_extra_pass_for_same_clothes(self):
        self.facts.observations["target"]["outfit"] = "yellow dress"
        with patch.object(muse, "complete") as send:
            self.assertIsNone(
                muse.check_outfit([], self.facts, "Smile.", "", None, Mock())
            )
            send.assert_not_called()
