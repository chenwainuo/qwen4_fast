import io
import json
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from tools import serve


class HealthExposureTests(unittest.TestCase):
    def health(self, address, key, headers=b"", path="/health"):
        ctx = SimpleNamespace(
            api_key=key,
            model_id="test-model",
            max_seq=4096,
            track="nvfp4",
            backend_desc="/secret/path/engine --flag",
            worker=SimpleNamespace(default_mode="hybrid", sampling_enabled=True),
        )
        wire = io.BytesIO()
        handler_cls = serve.make_handler(ctx)
        handler = handler_cls.__new__(handler_cls)
        handler.server = SimpleNamespace(server_port=80)
        handler.client_address = (address, 12345)
        handler.rfile = io.BytesIO(
            f"GET {path} HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n".encode()
            + headers
            + b"\r\n"
        )
        handler.wfile = wire
        with patch.object(handler, "log_message"):
            handler.handle_one_request()
        raw = wire.getvalue()
        status = int(raw.split()[1])
        body = json.loads(raw.split(b"\r\n\r\n", 1)[1])
        return status, body

    def test_remote_without_key_gets_minimal_liveness(self):
        for path in ("/health", "/v1/health"):
            status, body = self.health("192.0.2.34", "fake-key", path=path)
            self.assertEqual(status, 200)
            self.assertEqual(body, {"status": "ok", "service": "qwen4_fast"})

    def test_remote_with_valid_key_gets_full_detail(self):
        for headers in (b"Authorization: Bearer fake-key\r\n", b"x-api-key: fake-key\r\n"):
            status, body = self.health("192.0.2.34", "fake-key", headers)
            self.assertEqual(status, 200)
            self.assertEqual(body["backend"], "/secret/path/engine --flag")
            self.assertEqual(body["model"], "test-model")
            self.assertIsInstance(body["pid"], int)
            self.assertEqual(body["features"], ["search"])

    def test_remote_with_wrong_key_gets_minimal_liveness(self):
        status, body = self.health("192.0.2.34", "fake-key", b"Authorization: Bearer wrong\r\n")
        self.assertEqual(status, 200)
        self.assertEqual(body, {"status": "ok", "service": "qwen4_fast"})

    def test_remote_no_key_configured_gets_minimal_liveness(self):
        for key in ("", "  "):
            status, body = self.health("192.0.2.34", key, b"x-api-key: fake-key\r\n")
            self.assertEqual(status, 200)
            self.assertEqual(body, {"status": "ok", "service": "qwen4_fast"})

    def test_loopback_gets_full_detail_without_key(self):
        for address in ("127.0.0.1", "127.0.0.2", "::1"):
            status, body = self.health(address, "")
            self.assertEqual(status, 200)
            self.assertIn("pid", body)
            self.assertIn("backend", body)

    def test_bad_origin_remote_with_key_gets_minimal_liveness(self):
        status, body = self.health(
            "192.0.2.34", "fake-key",
            b"Origin: https://untrusted.invalid\r\nx-api-key: fake-key\r\n",
        )
        self.assertEqual(status, 200)
        self.assertEqual(body, {"status": "ok", "service": "qwen4_fast"})


if __name__ == "__main__":
    unittest.main()
