"""Offline prompt comparison tests. Do not contact Muse or reserve a GPU."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import studio_prompts as prompts
from PIL import Image


class TestStudioPrompts(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        paths = []
        for i, color in enumerate(["red", "green", "blue"]):
            path = Path(directory.name) / f"{i}.png"
            Image.new("RGB", (1200, 1620), color).save(path)
            paths.append(path)
        self.text = "Move the person from image 1 to a garden."
        self.case = {
            "width": 960,
            "height": 1344,
            "seed": 6201,
            "refs": paths,
            "prompt": json.dumps(
                {"instruction_caption": {"high_level_instruction": self.text}}
            ),
        }

    def test_direct_and_edits(self):
        doc = prompts.draft("direct", self.case, self.text)
        ic = doc["instruction_caption"]
        self.assertEqual(tuple(ic), prompts.muse.FIELDS)
        self.assertEqual(ic["high_level_instruction"], self.text)
        ic["high_level_instruction"] = "Use image 3 for the face."
        self.assertEqual(prompts.validate(doc, 3), doc)
        with self.assertRaises(ValueError):
            prompts.validate(doc, 2)
        ic["high_level_instruction"] = "Test --seed 1"
        with self.assertRaises(ValueError):
            prompts.validate(doc, 3)
        del ic["content_change_instructions"]
        with self.assertRaises(ValueError):
            prompts.validate(doc, 3)
        with self.assertRaises(ValueError):
            prompts.draft("unknown", self.case, self.text)

    def test_muse_edits_source_with_eight_images(self):
        case = dict(self.case, task="edit", refs=(self.case["refs"] * 3)[:8])
        doc = prompts.direct(case)
        doc["instruction_caption"]["high_level_instruction"] = (
            "Copy the jacket in image 8 to image 1."
        )
        with (
            patch.object(prompts.muse, "complete", return_value=doc) as complete,
            patch.object(prompts, "notes") as notes,
        ):
            self.assertEqual(prompts.draft("muse", case, "Change the jacket."), doc)
            parts = complete.call_args.args[0]
            self.assertEqual(len(parts[:-1]), 4)
            self.assertEqual(parts[0], prompts.muse.photo(case["refs"][0]))
            self.assertIn("Image 1 is the source", parts[-1]["text"])
            self.assertIn("image 8", parts[-1]["text"])
            self.assertIn("Change the jacket.", parts[-1]["text"])
            notes.assert_not_called()
            with self.assertRaises(ValueError):
                prompts.validate(doc, 7)

    def test_background_keeps_image_number_and_is_excluded_from_identity(self):
        case = dict(self.case, backgrounds=[1, 3])
        doc = prompts.direct(case)
        with (
            patch.object(prompts.muse, "complete", return_value=doc) as complete,
            patch.object(prompts, "notes") as notes,
        ):
            prompts.draft("muse", case, "Use the bedroom from image 1.")
            parts = complete.call_args.args[0]
            self.assertEqual(len(parts), 4)
            text = parts[-1]["text"]
            self.assertIn("image 1, image 3 for the background", text)
            self.assertIn("image 2 as the primary face", text)
            self.assertNotIn("Use all numbered references for identity", text)
            notes.assert_not_called()
        self.assertNotIn(
            "primary face", prompts.scene_roles(dict(case, backgrounds=[1, 2, 3]))
        )

    def test_reference_tags(self):
        self.assertEqual(
            prompts.resolve_mentions("Use @1 and @Image 2 with @8.", 8),
            "Use image 1 and image 2 with image 8.",
        )
        literal = "a@12.com @7up @@2 @everyone"
        self.assertEqual(prompts.resolve_mentions(literal, 2), literal)
        for text in ("@0", "@4", "@missing1", "image 4", "picture 5", "@image4"):
            with self.subTest(text=text), self.assertRaises(ValueError):
                prompts.resolve_mentions(text, 3)

    def test_tags_in_edited_caption(self):
        doc = prompts.direct(self.case)
        fields = doc["instruction_caption"]
        fields["high_level_instruction"] = "Edit @1."
        fields["content_change_instructions"] = [
            {"type": "general_edits", "desc": "Match @3."}
        ]
        result = prompts.validate(doc, 3)["instruction_caption"]
        self.assertEqual(result["high_level_instruction"], "Edit image 1.")
        self.assertEqual(
            result["content_change_instructions"][0]["desc"], "Match image 3."
        )
        self.assertEqual(fields["high_level_instruction"], "Edit @1.")
        with self.assertRaises(ValueError):
            prompts.validate(doc, 2)

    def test_magic_inputs(self):
        doc = prompts.direct(self.case)

        def predict(data, enabled, width, height, seed, api_name):
            self.assertEqual((enabled, width, height, seed), (True, 960, 1344, 6201))
            self.assertEqual(api_name, "/chat_with_options")
            self.assertEqual(data["text"], self.text)
            self.assertEqual(len(data["files"]), 3)
            for i, path in enumerate(data["files"]):
                with Image.open(path) as image:
                    self.assertEqual(max(image.size), 1024)
                    self.assertGreater(image.getpixel((0, 0))[i], 100)
            return [[{"role": "assistant", "content": [{"text": json.dumps(doc)}]}]]

        with (
            patch("gradio_client.handle_file", side_effect=str),
            patch.object(prompts, "client") as client,
        ):
            client.return_value.__enter__.return_value.predict.side_effect = predict
            self.assertEqual(prompts.draft("magic", self.case, self.text), doc)
        for path in self.case["refs"]:
            with Image.open(path) as im:
                self.assertEqual(im.size, (1200, 1620))

    def test_combined_checks_same_expansion(self):
        doc = prompts.direct(self.case)
        with (
            patch.object(prompts, "magic", return_value=doc) as magic,
            patch.object(prompts.muse, "complete", return_value=doc) as complete,
        ):
            prompts.draft("muse", self.case, self.text)
            magic.assert_not_called()
            self.assertEqual(len(complete.call_args.args[0]), 4)
            prompts.draft("combined", self.case, self.text)
            magic.assert_called_once_with(self.case, self.text)
            content = complete.call_args.args[0]
            self.assertIn(prompts.muse.compact(doc), content[-1]["text"])
            self.assertEqual([p["type"] for p in content[:-1]], ["image_url"] * 3)
            prompts.draft("combined", self.case, self.text, expansion=doc)
            self.assertEqual(magic.call_count, 1)
