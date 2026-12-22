"""GET/OPTIONS must not carry a body: bytes left unread on an HTTP/1.1
connection would be reparsed as the next request. Rejected bodies on a
bodyless method therefore close the connection; a legitimate zero body
keeps it alive and persistent connections keep working."""
import io
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from tools import serve

SMUGGLED = b"GET /health HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n"


def wire(ctx, request: bytes) -> bytes:
    out = io.BytesIO()
    handler_cls = serve.make_handler(ctx)
    handler = handler_cls.__new__(handler_cls)
    handler.server = SimpleNamespace(server_port=80)
    handler.client_address = ("127.0.0.1", 12345)
    handler.rfile = io.BytesIO(request)
    handler.wfile = out
    with patch.object(handler, "log_message"):
        handler.handle()
    return out.getvalue()


def statuses(out: bytes):
    import re
    return [int(m) for m in re.findall(rb"HTTP/1\.1 (\d{3})", out)]


def make_ctx():
    return SimpleNamespace(api_key="", model_id="test-model", max_seq=32768,
                           default_reasoning_effort="high", vision_enabled=False,
                           track="test", backend_desc="test",
                           worker=SimpleNamespace(default_mode="hybrid", sampling_enabled=False))


class BodylessMethodTests(unittest.TestCase):
    def test_get_with_body_rejected_and_connection_closed(self):
        req = (b"GET /health HTTP/1.1\r\nHost: localhost\r\n"
               b"Content-Length: " + str(len(SMUGGLED)).encode() + b"\r\n\r\n" + SMUGGLED)
        out = wire(make_ctx(), req)
        self.assertEqual(statuses(out), [400])
        self.assertIn(b"Connection: close", out)
        self.assertNotIn(b'"status": "ok"', out)  # smuggled request never served

    def test_options_with_body_rejected_and_connection_closed(self):
        req = (b"OPTIONS /v1/models HTTP/1.1\r\nHost: localhost\r\n"
               b"Content-Length: " + str(len(SMUGGLED)).encode() + b"\r\n\r\n" + SMUGGLED)
        out = wire(make_ctx(), req)
        self.assertEqual(statuses(out), [400])
        self.assertIn(b"Connection: close", out)
        self.assertNotIn(b'"status": "ok"', out)

    def test_get_with_transfer_encoding_rejected_and_closed(self):
        for te in (b"chunked", b"gzip", b"identity"):
            with self.subTest(te=te):
                req = (b"GET /health HTTP/1.1\r\nHost: localhost\r\n"
                       b"Transfer-Encoding: " + te + b"\r\n\r\n0\r\n\r\n")
                out = wire(make_ctx(), req)
                self.assertEqual(statuses(out), [400])
                self.assertIn(b"Connection: close", out)

    def test_options_with_transfer_encoding_rejected_and_closed(self):
        req = b"OPTIONS / HTTP/1.1\r\nHost: localhost\r\nTransfer-Encoding: chunked\r\n\r\n0\r\n\r\n"
        out = wire(make_ctx(), req)
        self.assertEqual(statuses(out), [400])
        self.assertIn(b"Connection: close", out)

    def test_get_with_invalid_or_negative_length_rejected_and_closed(self):
        for clen in (b"abc", b"-1"):
            with self.subTest(clen=clen):
                req = b"GET /health HTTP/1.1\r\nHost: localhost\r\nContent-Length: " + clen + b"\r\n\r\n"
                out = wire(make_ctx(), req)
                self.assertEqual(statuses(out), [400])
                self.assertIn(b"Connection: close", out)

    def test_legitimate_requests_and_persistent_connection_unaffected(self):
        # No body headers at all, then an explicit zero body, then a normal
        # GET -- all on one persistent HTTP/1.1 connection.
        req = (b"GET /health HTTP/1.1\r\nHost: localhost\r\n\r\n"
               b"GET /health HTTP/1.1\r\nHost: localhost\r\nContent-Length: 0\r\n\r\n"
               b"OPTIONS /v1/models HTTP/1.1\r\nHost: localhost\r\nContent-Length: 0\r\n\r\n"
               b"GET /health HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n")
        out = wire(make_ctx(), req)
        self.assertEqual(statuses(out), [200, 200, 204, 200])
        self.assertEqual(out.count(b'"status": "ok"'), 3)


if __name__ == "__main__":
    unittest.main()
