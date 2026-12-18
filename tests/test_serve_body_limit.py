import io
import json
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from tools import serve


def raw_request(ctx, request: bytes) -> bytes:
    wire = io.BytesIO()
    handler_cls = serve.make_handler(ctx)
    handler = handler_cls.__new__(handler_cls)
    handler.server = SimpleNamespace(server_port=80)
    handler.client_address = ("127.0.0.1", 12345)
    handler.rfile = io.BytesIO(request)
    handler.wfile = wire
    with patch.object(handler, "log_message"):
        handler.handle()
    return wire.getvalue()


def make_ctx():
    return SimpleNamespace(api_key="", model_id="test-model", max_seq=32768,
                           default_reasoning_effort="high", vision_enabled=False)


class GenerationBodyLimitTests(unittest.TestCase):
    def post(self, path, clen, body=b""):
        req = f"POST {path} HTTP/1.1\r\nHost: localhost\r\nContent-Length: {clen}\r\n\r\n".encode() + body
        wire = raw_request(make_ctx(), req)
        head, _, payload = wire.partition(b"\r\n\r\n")
        return int(head.split()[1]), head, payload

    def test_oversize_generation_body_rejected_413_before_read(self):
        for path in ("/v1/chat/completions", "/v1/messages", "/v1/responses", "/v1/messages/count_tokens"):
            with self.subTest(path=path):
                status, head, payload = self.post(path, serve.GEN_MAX_BODY_BYTES + 1)
                self.assertEqual(status, 413)
                self.assertIn(b"Connection: close", head)
                self.assertIn(b"too large", payload)

    def test_invalid_and_negative_content_length_rejected_before_read(self):
        for clen in ("abc", "-1"):
            with self.subTest(clen=clen):
                status, head, _ = self.post("/v1/chat/completions", clen)
                self.assertEqual(status, 400)
                self.assertIn(b"Connection: close", head)

    def test_small_valid_body_still_reaches_validation(self):
        body = json.dumps({}).encode()
        status, _, _ = self.post("/v1/chat/completions", len(body), body)
        self.assertEqual(status, 400)  # messages validation, not body-limit rejection


if __name__ == "__main__":
    unittest.main()
