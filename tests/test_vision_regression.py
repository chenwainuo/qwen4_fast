"""Regression checks for the vision / prefix-cache interaction (PR #21).

Two failure modes are covered:

1. A prefix-cache checkpoint must never be shared between two different images.
   Pad token IDs are identical for different pixels, so a blue image could
   otherwise resume from a red image's checkpoint. The engine captures
   ``prefix_cache.enabled && pending_groups.empty()`` before the pending vision
   groups are consumed and uses it for both the lookup and the save.

2. The KV slots of the vision pads must not be overwritten by the decode phase.
   The pads occupy physical slots but advance the logical (RoPE) position by
   only max(nx, ny) per group, so the physical/logical difference is carried
   as an offset that is applied to the 1D RoPE positions only. A text request
   that follows an image request must therefore produce exactly the same
   answer as the same request in a fresh process.

The checks need a running server (Q4_TEST_BASE_URL / Q4_TEST_API_KEY) and are
skipped when it is not reachable.
"""
import base64
import io
import json
import os
import subprocess
import time
import unittest
import urllib.error
import urllib.request

from PIL import Image

BASE_URL = os.environ.get("Q4_TEST_BASE_URL", "http://127.0.0.1:8088")
API_KEY = os.environ.get("Q4_TEST_API_KEY", "sk-qwen4-f01b6fc383ab9fa2ed884c57")
HEADERS = {"Authorization": f"Bearer {API_KEY}", "Content-Type": "application/json"}


def _png_b64(rgb):
    im = Image.new("RGB", (768, 768), rgb)
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()


def _server_alive():
    try:
        req = urllib.request.Request(f"{BASE_URL}/health", headers=HEADERS)
        with urllib.request.urlopen(req, timeout=5) as r:
            return r.status == 200
    except Exception:
        return False


def _chat(messages, max_tokens=24, temperature=0.0):
    body = {
        "model": "qwen4-35b-a3b",
        "messages": messages,
        "max_tokens": max_tokens,
        "reasoning_effort": "off",
        "temperature": temperature,
    }
    req = urllib.request.Request(
        f"{BASE_URL}/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers=HEADERS,
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=600) as r:
        return json.load(r)["choices"][0]["message"]["content"].strip()


@unittest.skipUnless(_server_alive(), "no qwen4_fast server reachable")
class VisionPrefixCacheRegression(unittest.TestCase):
    def test_different_images_do_not_share_a_checkpoint(self):
        """A blue image must not resume from a red image's checkpoint."""
        red, blue = _png_b64((200, 20, 20)), _png_b64((20, 20, 200))
        prompt = "描述这张图片。"

        def ask(img):
            return _chat([{"role": "user", "content": [
                {"type": "text", "text": prompt},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64," + img}},
            ]}])

        red_answer = ask(red)
        blue_answer = ask(blue)
        self.assertNotIn("红", blue_answer)
        self.assertNotIn("red", blue_answer.lower())

        # The same image may still reuse its own checkpoint (and stay correct).
        again = ask(blue)
        self.assertEqual(blue_answer, again)

    def test_text_after_image_matches_a_fresh_process(self):
        """The image must not shift the KV/position state of the next request."""
        blue = _png_b64((20, 20, 200))
        image_msgs = [{"role": "user", "content": [
            {"type": "text", "text": "描述这张图片。"},
            {"type": "image_url", "image_url": {"url": "data:image/png;base64," + blue}},
        ]}]
        text_msgs = [{"role": "user", "content": "用一句话解释什么是前缀缓存。"}]

        _chat(image_msgs)
        warm = _chat(text_msgs)

        # Restart the engine process so the next request starts from a cold state.
        subprocess.run(
            ["powershell", "-NoProfile", "-Command",
             "Get-CimInstance Win32_Process | Where-Object { $_.Name -match 'qwen4_fast|merged_' }"
             " | ForEach-Object { Stop-Process -Id $_.ProcessId -Force }"],
            check=False,
        )
        # The worker restarts the engine on the next request; that reload takes a
        # while (weights + CUDA graphs), so poll until the request actually answers.
        cold = None
        last_err = None
        for _ in range(90):
            time.sleep(2)
            try:
                cold = _chat(text_msgs)
                break
            except Exception as e:  # engine still loading / restarting
                last_err = e
        self.assertIsNotNone(cold, f"server never answered after restart: {last_err}")
        self.assertEqual(warm, cold)


if __name__ == "__main__":
    unittest.main()
