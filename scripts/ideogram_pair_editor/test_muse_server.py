"""Offline tests for vLLM handoff and Muse's native structured responses."""

import io
import json
import unittest
from unittest.mock import patch

import muse
import muse_server


def reply(content, reason="stop"):
    return io.BytesIO(
        json.dumps(
            {
                "choices": [
                    {
                        "finish_reason": reason,
                        "message": {"reasoning": "private", "content": content},
                    }
                ],
                "usage": {"prompt_tokens": 1100},
            }
        ).encode()
    )


class VllmTests(unittest.TestCase):
    def test_idle_needs_both_zero_counters(self):
        for active, waiting, expected in [
            (0, 0, True),
            (0, 1, False),
            (1, 0, False),
            (0, None, False),
        ]:
            metrics = f'vllm:num_requests_running{{model_name="muse"}} {active}.0\n'
            if waiting is not None:
                metrics += (
                    f'vllm:num_requests_waiting{{model_name="muse"}} {waiting}.0\n'
                )
            with patch(
                "urllib.request.urlopen", return_value=io.BytesIO(metrics.encode())
            ):
                self.assertEqual(muse_server.idle(), expected)

    def test_unrelated_service(self):
        data = {
            "data": [
                {
                    "id": "muse",
                    "owned_by": "vllm",
                    "root": "/other",
                    "max_model_len": 32768,
                }
            ]
        }
        with (
            patch(
                "urllib.request.urlopen",
                return_value=io.BytesIO(json.dumps(data).encode()),
            ),
            self.assertRaises(ValueError),
        ):
            muse_server.metadata()

    def test_retry_bad_schema_and_read_final_only(self):
        schema = muse.schema_object(
            {"flags": muse.schema_object({"changed": {"type": "boolean"}})}
        )
        with patch(
            "urllib.request.urlopen",
            side_effect=[
                reply('{"flags":{"changed":"yes"}}'),
                reply('```json\n{"flags":{"changed":true}}\n```'),
            ],
        ) as send:
            self.assertEqual(
                muse.complete([], schema, "check", 400), {"flags": {"changed": True}}
            )
            self.assertIn(
                "Schema:",
                json.loads(send.call_args.args[0].data)["messages"][0]["content"],
            )
        with (
            patch("urllib.request.urlopen", side_effect=[reply("{}"), reply("{}")]),
            self.assertRaisesRegex(ValueError, "invalid check"),
        ):
            muse.complete([], schema, "check", 400)

    def test_one_retry_for_truncation(self):
        with patch(
            "urllib.request.urlopen",
            side_effect=[
                reply("", "length"),
                reply('{"edit_request":"Wave."}'),
            ],
        ) as send:
            muse.complete([], muse.OBSERVATIONS, "check", 400)
            budgets = [
                json.loads(call.args[0].data)["max_tokens"]
                for call in send.call_args_list
            ]
            self.assertGreater(budgets[1], budgets[0])

    def test_no_silent_image_drop(self):
        images = [{"type": "image_url"}] * 17
        with patch(
            "urllib.request.urlopen", return_value=reply('{"edit_request":"Wave."}')
        ) as send:
            muse.complete(images, muse.OBSERVATIONS, "check", 400)
            self.assertEqual(
                json.loads(send.call_args.args[0].data)["messages"][1]["content"],
                images,
            )
        with patch("urllib.request.urlopen") as send, self.assertRaises(ValueError):
            muse.complete(images + images[:1], muse.OBSERVATIONS, "check", 400)
        send.assert_not_called()
