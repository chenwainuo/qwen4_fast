"""POST framing: reject any Transfer-Encoding and ambiguous/duplicate
Content-Length before reading the body (all POST routes). An accepted
identical-duplicate Content-Length must still work."""
import io
import json
import re
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from tools import serve

POST_PATHS = ("/v1/chat/completions", "/v1/messages", "/v1/messages/count_tokens",
              "/v1/responses", "/v1/search", "/api/show")


def wire(ctx, request: bytes) -> bytes:
    out = io.BytesIO()
    handler_cls = serve.make_handler(ctx)
    handler = handler_cls.__new__(handler_cls)
    handler.client_address = ("127.0.0.1", 12345)
    handler.rfile = io.BytesIO(request)
    handler.wfile = out
    with patch.object(handler, "log_message"):
        handler.handle()
    return out.getvalue()


def statuses(out: bytes):
    return [int(m) for m in re.findall(rb"HTTP/1\.1 (\d{3})", out)]


def make_ctx():
    return SimpleNamespace(api_key="", model_id="test-model", max_seq=32768,
                           default_reasoning_effort="high", vision_enabled=False,
                           track="test", backend_desc="test",
                           worker=SimpleNamespace(default_mode="hybrid", sampling_enabled=False))


def post(path: str, headers: bytes, body: bytes = b"") -> bytes:
    return f"POST {path} HTTP/1.1\r\nHost: test\r\n".encode() + headers + b"\r\n" + body


class PostFramingTests(unittest.TestCase):
    def assert_rejected(self, path, headers, body=b""):
        out = wire(make_ctx(), post(path, headers, body))
        self.assertEqual(statuses(out), [400], f"{path} {headers!r} -> {statuses(out)} {out[:200]!r}")
        self.assertIn(b"Connection: close", out)
        self.assertIn(b"framing", out)

    def test_transfer_encoding_rejected_all_post_routes(self):
        for path in POST_PATHS:
            for te in (b"chunked", b"gzip", b"identity"):
                with self.subTest(path=path, te=te):
                    self.assert_rejected(path, b"Transfer-Encoding: " + te + b"\r\nContent-Length: 2\r\n", b"{}")
            with self.subTest(path=path, te=b"chunked-only"):
                self.assert_rejected(path, b"Transfer-Encoding: chunked\r\n", b"0\r\n\r\n")

    def test_duplicate_transfer_encoding_rejected(self):
        self.assert_rejected("/v1/chat/completions",
                             b"Transfer-Encoding: chunked\r\nTransfer-Encoding: gzip\r\nContent-Length: 2\r\n", b"{}")

    def test_ambiguous_duplicate_content_length_rejected(self):
        for clen_hdr in (b"Content-Length: 0\r\nContent-Length: 5\r\n",
                         b"Content-Length: 5, 6\r\n",
                         b"Content-Length: 6, 5\r\n"):
            for path in POST_PATHS:
                with self.subTest(path=path, hdr=clen_hdr):
                    self.assert_rejected(path, clen_hdr, b"{}")

    def test_identical_duplicate_content_length_accepted(self):
        # RFC 7230 allows identical duplicates / comma-joined equal values.
        body = json.dumps({}).encode()
        for clen_hdr in (b"Content-Length: %d\r\nContent-Length: %d\r\n" % (len(body), len(body)),
                         b"Content-Length: %d, %d\r\n" % (len(body), len(body))):
            with self.subTest(hdr=clen_hdr):
                out = wire(make_ctx(), post("/v1/chat/completions", clen_hdr, body))
                # 400 from messages validation, not framing rejection.
                self.assertEqual(statuses(out), [400])
                self.assertNotIn(b"framing", out)

    def test_show_identical_duplicate_lengths_accepted(self):
        body = b'{"model":"test-model"}'
        for headers in (b"Content-Length: %d\r\nContent-Length: %d\r\n" % (len(body), len(body)),
                        b"Content-Length: %d, %d\r\n" % (len(body), len(body))):
            with self.subTest(headers=headers):
                self.assertEqual(statuses(wire(make_ctx(), post("/api/show", headers, body))), [200])

    def test_show_oversize_closes_before_pipelined_request(self):
        request = post("/api/show", b"Content-Length: 65537\r\n",
                       b"GET /health HTTP/1.1\r\nHost: test\r\n\r\n")
        out = wire(make_ctx(), request)
        self.assertEqual(statuses(out), [400])
        self.assertIn(b"Connection: close", out)
        self.assertIn(b"body too large", out)

    def test_malformed_content_length_rejected(self):
        for clen_hdr in (b"Content-Length:\r\n",
                         b"Content-Length: \r\n",
                         b"Content-Length: +5\r\n",
                         b"Content-Length: -0\r\n",
                         b"Content-Length: 1_0\r\n",
                         b"Content-Length: 5,\r\n",
                         b"Content-Length: ,5\r\n",
                         b"Content-Length: 5,,5\r\n",
                         b"Content-Length: 5, \r\n"):
            with self.subTest(hdr=clen_hdr):
                self.assert_rejected("/v1/chat/completions", clen_hdr, b"{}")

    def test_content_length_ascii_digits_only(self):
        handler_cls = serve.make_handler(make_ctx())
        handler = handler_cls.__new__(handler_cls)

        def clen(values):
            handler.headers = SimpleNamespace(get_all=lambda name: values)
            return handler._content_length()

        self.assertEqual(clen([]), 0)
        self.assertEqual(clen([" 5 "]), 5)
        self.assertEqual(clen(["5", "5"]), 5)
        self.assertEqual(clen(["5, 5"]), 5)
        for bad in ([""], [" "], [","], ["5,"], [",5"], ["5,,5"], ["+5"], ["-0"],
                    ["1_0"], ["٥"], ["５"], ["9" * 5000], ["5", "6"]):
            with self.subTest(values=bad):
                self.assertIsNone(clen(bad))

    def test_search_oversize_rejected_413_and_closed(self):
        out = wire(make_ctx(), post("/v1/search", b"Content-Length: 65537\r\n"))
        self.assertEqual(statuses(out), [413])
        self.assertIn(b"Connection: close", out)

    def test_get_options_ambiguous_lengths_rejected(self):
        for method in (b"GET", b"OPTIONS"):
            for clen_hdr in (b"Content-Length: 0\r\nContent-Length: 5\r\n", b"Content-Length: 5, 6\r\n"):
                with self.subTest(method=method, hdr=clen_hdr):
                    req = method + b" /health HTTP/1.1\r\nHost: test\r\n" + clen_hdr + b"\r\n"
                    out = wire(make_ctx(), req)
                    self.assertEqual(statuses(out), [400])
                    self.assertIn(b"Connection: close", out)


if __name__ == "__main__":
    unittest.main()
