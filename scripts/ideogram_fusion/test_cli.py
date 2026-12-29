"""CLI parsing, data separation and user input checks."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import json
from PIL import Image

from generate import inputs, parse_args, instruction, export_png
from cases import caption


class CommandTests(unittest.TestCase):
    def test_standalone_reference_data(self):
        with TemporaryDirectory() as root:
            tmp = Path(root)
            img = tmp / "a.png"
            Image.new("RGB", (250, 300), "gray").save(img)
            views = inputs(tmp, [img], need_sapiens=False)
            self.assertEqual(list(views), ["0"])
            self.assertEqual(views["0"]["side"], "ref")
            self.assertEqual(json.loads((tmp / "cases.json").read_text()), {})
            with self.assertRaises(FileExistsError):
                export_png(Image.new("RGB", (20, 20), "gray"), img)

    def test_import_only_instruction(self):
        with TemporaryDirectory() as root:
            tmp = Path(root)
            file = tmp / "example.json"
            doc = caption(
                "Have her turn left.",
                "Tilt her head.",
                "Keep her hair down.",
                "Leave the room unchanged.",
                "Stay close.",
                "Use soft light.",
            )
            file.write_text(
                json.dumps(
                    {
                        "request": {
                            "caption": doc,
                            "refs": ["a"],
                            "seed": 913,
                            "target": "excluded",
                        }
                    }
                )
            )
            args = parse_args(
                ["--reference", "input.png", "--output", "out.png", "--json", str(file)]
            )
            self.assertEqual(instruction(args), doc)
            self.assertEqual(args.seed, 2705)

    def test_text(self):
        args = parse_args(
            [
                "--reference",
                "main.png",
                "--portrait",
                "other.png",
                "--prompt",
                "Change the jacket.",
                "--output",
                "image.png",
            ]
        )
        self.assertIn("Image 2", instruction(args))
        self.assertIn("Change the jacket.", instruction(args))


if __name__ == "__main__":
    unittest.main()
