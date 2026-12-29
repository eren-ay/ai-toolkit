"""Opt-in checks against the local Generate route and shared Image Studio queue."""

import io
import json
import os
import struct
import unittest
from pathlib import Path

import requests
from PIL import Image, ImageDraw

API = "http://127.0.0.1:8675/api/inference"
HEADERS = {}
if os.getenv("AI_TOOLKIT_AUTH"):
    HEADERS["Authorization"] = "Bearer " + os.environ["AI_TOOLKIT_AUTH"]


def reference(size, color, fmt="PNG"):
    image = Image.new("RGB", size, "#e0e0de")
    ImageDraw.Draw(image).ellipse((60, 60, 196, 196), fill=color)
    data = io.BytesIO()
    image.save(data, fmt)
    return ("reference", ("ref." + fmt.lower(), data.getvalue(), "image/" + fmt.lower()))


BLUE = reference((350, 310), "#006699")
ORANGE = reference((256, 256), "#dd8833")


def submit(files, loras=(), **overrides):
    sample = dict(
        prompt="Change the circle in @1 to the orange of @2. Keep the background unchanged.",
        seed=44313, width=320, height=288, match_size=True, snapback=True, magic_prompt=False,
    )
    sample.update(overrides)
    body = {"model": {"arch": "ideogram4.6:nf4", "loras": loras}, "sample": sample}
    kwargs = {"files": files, "data": {"request": json.dumps(body)}} if files else {"json": body}
    return requests.post(API + "/generate", headers=HEADERS, timeout=610, **kwargs)


def frames(content):
    pos = 0
    while pos < len(content):
        size, = struct.unpack_from("<I", content, pos)
        pos += 4
        yield json.loads(content[pos:pos + size])
        pos += size + 8  # Studio frames have zero-length binary payloads.


@unittest.skipUnless(os.getenv("AITK_TEST_STUDIO") == "1", "requires local UI and Image Studio")
class StudioTest(unittest.TestCase):
    def test_bad_uploads_fail_before_generation(self):
        for files in (
            [BLUE] * 5,
            [reference((240, 300), "red")],
            [("reference", (None, "/tmp/not-a-reference.png"))],
            [("reference", ("bad.png", b"not an image", "image/png"))],
        ):
            with self.subTest(count=len(files)):
                self.assertEqual(submit(files).status_code, 400)

    def render(self, files, **options):
        result = submit(files, **options)
        self.assertEqual(result.status_code, 200, result.text[:150])
        events = list(frames(result.content))
        self.assertEqual(events[-1]["status"], "done", events[-2])
        output = events[-2]
        self.assertEqual(output["type"], "result")
        path = Path(output["path"])
        self.assertEqual(path.parent.name, result.headers["x-request-id"])
        self.assertEqual(path.name, "image.png")
        self.addCleanup(requests.post, API + "/outputs/delete", headers=HEADERS,
                        json={"paths": [str(path)]}, timeout=20)
        with Image.open(path) as image:
            image.load()
            return events[0]["sample"], image.convert("RGB")

    def test_auto_size_and_snapback(self):
        enabled, restored = self.render([BLUE, ORANGE])
        disabled, raw = self.render([BLUE, ORANGE], snapback=False)
        self.assertEqual(restored.size, (350, 310))
        self.assertEqual(raw.size, restored.size)
        self.assertTrue(enabled["snapback"])
        self.assertFalse(disabled["snapback"])
        self.assertNotEqual(restored.tobytes(), raw.tobytes())

    def test_order_and_custom_size(self):
        _, reversed_edit = self.render([ORANGE, BLUE])
        self.assertEqual(reversed_edit.size, (256, 256))
        sample, manual_edit = self.render([BLUE, ORANGE], match_size=False)
        self.assertFalse(sample["snapback"])
        self.assertEqual(manual_edit.size, (320, 288))

    def test_all_four_with_magic_prompt(self):
        files = [BLUE, ORANGE, reference((256, 256), "red", "JPEG"), reference((256, 256), "green", "WEBP")]
        _, image = self.render(
            files, magic_prompt=True,
            prompt="Keep the circle from @1. Use the fill of @2, a dot in the color of @3 and the background of @4.",
        )
        self.assertEqual(image.size, (350, 310))

    def test_legacy_text_only(self):
        _, image = self.render([], prompt="A single blue circle on a white background.")
        self.assertEqual(image.size, (320, 288))

    @unittest.skipUnless(os.getenv("AITK_TEST_LORA"), "provide a local Ideogram LoRA")
    def test_edit_with_adapter(self):
        adapter = {"path": os.environ["AITK_TEST_LORA"], "strength": 0.5}
        _, image = self.render([ORANGE, BLUE], loras=[adapter])
        self.assertEqual(image.size, (256, 256))


if __name__ == "__main__":
    unittest.main()
