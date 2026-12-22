"""Regression tests for the 2026-12-21 cross-check trust-boundary fixes.

Covers: tool-call nested/unbalanced markers and unparseable container args,
ffconcat video playlist rejection, HF cross-origin Authorization stripping,
Content-Length short-read rejection, TOML inline-table merge refusal, the
image decompression-bomb input guard, and daemon health probes forwarding the
stored API key for non-loopback bindings.
"""
import base64
import http.server
import io
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import Mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
import serve  # noqa: E402
import scaffold as sc  # noqa: E402
import download_weights as dw  # noqa: E402
import urllib.request  # noqa: E402

PO = "<" + "parameter="
PC = "<" + "/parameter>"
FO = "<" + "function="
FC = "<" + "/function>"


class HFRedirectTests(unittest.TestCase):
    def test_cross_origin_strips_authorization(self):
        got = {}

        class Target(http.server.BaseHTTPRequestHandler):
            def do_GET(self):
                got["auth"] = self.headers.get("Authorization")
                self.send_response(200); self.end_headers(); self.wfile.write(b"ok")

            def log_message(self, *a):
                pass

        ts = http.server.HTTPServer(("127.0.0.1", 0), Target)
        tp = ts.server_address[1]

        class Redir(http.server.BaseHTTPRequestHandler):
            def do_GET(self):
                self.send_response(302)
                self.send_header("Location", f"http://127.0.0.1:{tp}/dest")
                self.end_headers()

            def log_message(self, *a):
                pass

        rs = http.server.HTTPServer(("127.0.0.1", 0), Redir)
        rp = rs.server_address[1]
        threading.Thread(target=ts.serve_forever, daemon=True).start()
        threading.Thread(target=rs.serve_forever, daemon=True).start()
        try:
            req = urllib.request.Request(f"http://127.0.0.1:{rp}/start",
                                         headers={"Authorization": "Bearer SECRET"})
            dw._urlopen(req, timeout=5).read()
            self.assertIsNone(got.get("auth"))
        finally:
            ts.shutdown(); rs.shutdown()

    def test_same_origin_keeps_authorization(self):
        got = {}

        class H(http.server.BaseHTTPRequestHandler):
            def do_GET(self):
                if self.path == "/a":
                    self.send_response(302); self.send_header("Location", "/b"); self.end_headers()
                else:
                    got["auth"] = self.headers.get("Authorization")
                    self.send_response(200); self.end_headers(); self.wfile.write(b"ok")

            def log_message(self, *a):
                pass

        s = http.server.HTTPServer(("127.0.0.1", 0), H)
        port = s.server_address[1]
        threading.Thread(target=s.serve_forever, daemon=True).start()
        try:
            dw._urlopen(urllib.request.Request(f"http://127.0.0.1:{port}/a",
                                               headers={"Authorization": "Bearer KEEP"}), timeout=5).read()
            self.assertEqual(got.get("auth"), "Bearer KEEP")
        finally:
            s.shutdown()


