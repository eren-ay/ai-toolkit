"""No pilot files or live servers required."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import expand_pairs as expand
from PIL import Image


class ExpandMuse(unittest.TestCase):
    def test_three_references_per_target_and_archive_reuse(self):
        rows = [
            {
                "target": "t",
                "ref": f"r{i}",
                "rotation": i,
                "single": {"instruction_caption": {"content_change_instructions": []}},
            }
            for i in range(12)
        ]
        views = {
            name: {"pixels": name} for name in ["t", *(row["ref"] for row in rows)]
        }
        sizes = []

        def answer(content, schema, name, tokens):
            self.assertEqual(name, "edit_batch")
            sizes.append(sum(item["type"] == "image_url" for item in content))
            return {key: f"Instruction {key}" for key in schema["properties"]}

        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(expand, "BASE", Path(tmp)),
            patch.object(expand, "DEFAULT", Path(tmp)),
            patch.object(expand.muse, "complete", side_effect=answer),
        ):
            root = Path(tmp)
            (root / "data").mkdir()
            (root / "muse").mkdir()
            for key in views:
                Image.new("RGB", (48, 48), "white").save(root / "data" / f"{key}.png")
            expand.complete_group(rows, views)
            expand.complete_group(rows, views)
            result = expand.read(root / "muse/t.json")
        self.assertEqual(sizes, [4, 4, 4, 2])
        self.assertEqual(
            result["answers"],
            {f"edit_{i}": f"Instruction edit_{i}" for i in range(2, 12)},
        )
