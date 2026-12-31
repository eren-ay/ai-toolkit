"""Offline checks for the Muse PE-I2I adapter shared with Image Studio."""

import base64
import io
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from PIL import Image

from scripts.ideogram_studio import muse_pe_i2i as pe


def response(text, ratio="3:4", follow=""):
    payload = {"rewritten_prompt": text, "wh_ratio": ratio, "ratio_follow": follow}
    return {"choices": [{"finish_reason": "stop", "message": {"content": json.dumps(payload)}}]}


class MuseEditTests(unittest.TestCase):
    def test_references_and_limits(self):
        self.assertEqual(pe.instruction_for(2, "Edit @1 using image 2", False),
                         "Edit <image1> using <image2>")
        for args in [(0, "edit", False), (17, "edit", False), (17, "", True),
                     (16, "use @17", False), (0, "", True),
                     (1, "@2", False), (1, "", False), (2, "<image0>", False)]:
            with self.subTest(args=args), self.assertRaises(ValueError):
                pe.instruction_for(*args)
        self.assertIn("fourth photograph", pe.instruction_for(3, "", True))
        for count in range(1, 17):
            self.assertEqual(pe.instruction_for(count, f"Use @{count}", False), f"Use <image{count}>")
            self.assertIn(f"<image{count}>", pe.instruction_for(count, "", True))

    def test_full_gallery_and_separate_target_fit_the_preview_budget(self):
        images = [Image.new("RGB", (1080, 1080), (i, 30, 40)) for i in range(17)]
        with patch.dict(os.environ, QWEN_PE_I2I_PROMPT=__file__):
            data = pe.payload_for("", images[:16], 0, target=images[-1])
        *views, instruction = data["messages"][1]["content"]
        self.assertIn("seventeenth photograph", instruction["text"])
        self.assertNotIn("<image17>", instruction["text"])
        self.assertEqual(len(views), 17)
        pixels = 0
        for i, view in enumerate(views):
            raw = base64.b64decode(view["image_url"]["url"].split(",")[1])
            with Image.open(io.BytesIO(raw)) as im:
                self.assertEqual(im.getpixel((0, 0)), (i, 30, 40))
                pixels += im.width * im.height
        self.assertLessEqual(pixels, 12 * 1024**2)
        self.assertEqual(images[0].size, (1080, 1080))

    def test_validate_final_response(self):
        doc = pe.parse_reply(response("Edit <image1>", "", "<image1>"), 1, False)
        self.assertEqual(doc["rewritten_prompt"], "Edit <image1>")
        for raw in [response(""), response("x", "", ""), response("x", "invalid"),
                    response("x", "1:1", "<image1>"), response("x", "", "<image3>"),
                    {"choices": [{"finish_reason": "length"}]}, {}]:
            with self.subTest(raw=raw), self.assertRaises(ValueError):
                pe.parse_reply(raw, 2, False)

    def test_private_target_cannot_be_a_reference(self):
        for text in ("Copy <image3>", "Copy the third photo", "Match image 3",
                     "Copy the reference target", "Use the last picture"):
            with self.subTest(text=text), self.assertRaises(ValueError):
                pe.parse_reply(response(text), 2, True)
        pe.parse_reply(response("Use the second photo for color."), 2, True)
        pe.parse_reply(response("Use the sixteenth photo for color.", "", "<image16>"), 16, True)
        for text in ("Copy the seventeenth photo", "Use photo 17", "Copy the 17th picture",
                     "Use <image17>", "Copy reference #17"):
            with self.subTest(text=text), self.assertRaises(ValueError):
                pe.parse_reply(response(text), 16, True)
        with self.assertRaises(ValueError):
            pe.parse_reply(response("Edit <image16>", "", "<image17>"), 16, True)

    def test_preview_uses_official_prompt_and_target_last(self):
        images = [Image.new("RGB", (12, 8), c) for c in ["red", "green", "blue"]]
        release = Mock()
        with tempfile.TemporaryDirectory() as tmp:
            system = Path(tmp) / "system.txt"
            system.write_text("Official instructions")
            with (
                patch.dict(os.environ, QWEN_PE_I2I_PROMPT=str(system), XDG_RUNTIME_DIR=tmp),
                patch.object(pe.server, "running", return_value=False),
                patch.object(pe.server, "port_busy", return_value=False),
                patch.object(pe.server, "idle", return_value=True),
                patch.object(pe.server, "prepare_muse_gpu") as callback,
                patch.object(pe.server, "wait_for_muse"),
                patch.object(pe.subprocess, "run"),
                patch.object(pe, "build_opener") as opener,
            ):
                send = opener.return_value.open
                send.return_value = io.BytesIO(json.dumps(response("Edit the scene")).encode())
                stages = []
                pe.rewrite("", images[:2], 17, release, lambda value, desc: stages.append(desc),
                           target=images[2])
                self.assertEqual(stages, ["Preparing Muse inputs", "Freeing GPU memory for Muse",
                                          "Loading Muse on GPU 0", "Muse · writing training caption"])
                release.assert_called_once()
                callback.assert_not_called()
                data = json.loads(send.call_args.args[0].data)
        self.assertEqual(data["seed"], 17)
        system, user = data["messages"]
        self.assertEqual(system["content"], "Official instructions")
        *views, instruction = user["content"]
        self.assertIn("third photograph", instruction["text"])
        self.assertEqual(len(views), 3)
        for part, original in zip(views, images):
            image = base64.b64decode(part["image_url"]["url"].split(",")[1])
            self.assertEqual(Image.open(io.BytesIO(image)).tobytes(), original.tobytes())

    def test_already_running_muse_waits_without_reporting_an_unload(self):
        with tempfile.TemporaryDirectory() as tmp:
            system = Path(tmp) / "system.txt"
            system.write_text("Official instructions")
            stages = []
            with (
                patch.dict(os.environ, QWEN_PE_I2I_PROMPT=str(system), XDG_RUNTIME_DIR=tmp),
                patch.object(pe.server, "running", return_value=True),
                patch.object(pe.server, "idle", return_value=True),
                patch.object(pe.server, "wait_for_muse"),
                patch.object(pe, "build_opener") as opener,
            ):
                opener.return_value.open.return_value = io.BytesIO(json.dumps(response("Edit")).encode())
                pe.rewrite("Edit", [Image.new("RGB", (8, 8))], 0, self.fail,
                           lambda value, desc: stages.append(desc))
        self.assertEqual(stages, ["Preparing Muse inputs", "Waiting for Muse to be ready",
                                  "Muse · rewriting the edit with PE-I2I"])

    def test_default_start_still_prepares_image_studio(self):
        with (
            patch.object(pe.server, "port_busy", return_value=False),
            patch.object(pe.server, "prepare_muse_gpu") as callback,
            patch.object(pe.server, "wait_for_muse"),
            patch.object(pe.subprocess, "run"),
        ):
            pe.server.start_muse()
            callback.assert_called_once()
