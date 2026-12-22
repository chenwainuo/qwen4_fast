"""Stalled-reader acceptance checks with in-memory HTTP responses only."""
import io
import sys
import unittest
from contextlib import redirect_stderr, redirect_stdout
from unittest.mock import Mock, patch

from tools import check_disconnect_cancel as check


SSE = b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream; charset=utf-8\r\n\r\n"
ROLE = b'data: {"choices":[{"delta":{"role":"assistant","content":""}}]}\n\n'
TEXT = b'data: {"choices":[{"delta":{"content":"hello"},"finish_reason":null}]}\n\n'


class DisconnectTests(unittest.TestCase):
    def invoke(self, wire, *args, send_error=None, probe_error=None, status=200,
               reply=b'{"choices":[{"message":{"content":"hello"}}]}'):
        sock = Mock()
        sock.makefile.return_value = io.BytesIO(wire)
        sock.sendall.side_effect = send_error
        log = io.StringIO()

        def probe(*args, **kwargs):
            sock.close.assert_not_called()
            if probe_error:
                raise probe_error
            response = io.BytesIO(reply)
            response.status = status
            self.addCleanup(lambda: self.assertTrue(response.closed))
            return response

        with patch.object(check.socket, "create_connection", return_value=sock) as connect, \
             patch.object(check.urllib.request, "urlopen", side_effect=probe) as probes, \
             patch.object(sys, "argv", ["check", "--probes", "2", "--read-bytes", "1", *args]), \
             redirect_stdout(log), redirect_stderr(log):
            try:
                code = check.main()
            except SystemExit as exc:
                code = exc.code
        if connect.called:
            sock.close.assert_called_once_with()
        if sock.makefile.called:
            self.assertTrue(sock.makefile.return_value.closed)
        if code:
            self.assertNotIn("-> OK", log.getvalue())
        return code, connect.call_count, probes.call_count, log.getvalue()

    def test_nonpositive_inputs_do_not_connect(self):
        for option, value in (("--probes", "0"), ("--probes", "-1"), ("--read-bytes", "0"),
                              ("--stalled-max-tokens", "-1"), ("--timeout", "nan")):
            with self.subTest(option=option, value=value):
                self.assertEqual(self.invoke(b"", option, value)[:3], (2, 0, 0))

    def test_bad_status_or_incomplete_stream_never_runs_probes(self):
        for wire in (b"", SSE.replace(b"200 OK", b"400 Bad Request") + TEXT,
                     SSE.replace(b"text/event-stream", b"application/json") + TEXT,
                     SSE[:-2] + b"Content-Length: %d\r\n\r\n" % len(TEXT) + TEXT,
                     SSE, SSE + b": keep-alive\n\n" + ROLE, SSE + TEXT[:-1],
                     SSE + b"data: not-json\n\n", SSE + b'data: {"error":{}}\n\n',
                     SSE + TEXT + b"event: error\ndata: {}\n\n",
                     SSE + TEXT + b"data: [DONE]\n\n",
                     SSE + TEXT + b'data: {"choices":[{"finish_reason":"stop"}]}\n\n'):
            with self.subTest(wire=wire):
                self.assertEqual(self.invoke(wire)[:3], (2, 1, 0))
        result = self.invoke(SSE + TEXT, "--read-bytes", str(len(TEXT) + 1))
        self.assertEqual(result[:3], (2, 1, 0))
        self.assertIn(f"{len(TEXT)} body bytes", result[3])

    def test_fragmented_chat_and_reasoning_streams_stay_open_during_probes(self):
        for key in (b"content", b"reasoning_content"):
            body = ROLE + TEXT.replace(b"content", key).replace(b"\n", b"\r\n")
            wire = SSE[:-2] + b"Transfer-Encoding: chunked\r\n\r\n"
            for part in (body[:-8], body[-8:-1], body[-1:]):
                wire += b"%x\r\n%s\r\n" % (len(part), part)
            result = self.invoke(wire, "--read-bytes", str(len(body)))
            self.assertEqual(result[:3], (0, 1, 2), result[3])
            self.assertIn("-> OK", result[3])

    def test_send_and_probe_failures_close_the_socket(self):
        self.assertEqual(self.invoke(b"", send_error=OSError())[:3], (2, 1, 0))
        self.assertEqual(self.invoke(SSE + TEXT, probe_error=TimeoutError())[:3], (3, 1, 2))
        self.assertEqual(self.invoke(SSE + TEXT, status=204)[:3], (3, 1, 2))
        self.assertEqual(self.invoke(SSE + TEXT, reply=b'{"error":{}}')[:3], (3, 1, 2))
        error_body = io.BytesIO(b"unavailable")
        error = check.urllib.error.HTTPError("http://example.invalid", 503, "unavailable", {}, error_body)
        self.assertEqual(self.invoke(SSE + TEXT, probe_error=error)[:3], (3, 1, 2))
        self.assertTrue(error_body.closed)
