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


class ShortReadTests(unittest.TestCase):
    def _handler(self):
        ctx = Mock()
        Handler = serve.make_handler(ctx)
        h = object.__new__(Handler)
        h.close_connection = False
        return h

    def test_short_read_rejected(self):
        h = self._handler()
        h.rfile = io.BytesIO(b'{"a":1}')
        with self.assertRaises(ValueError):
            h._read_exactly(100)
        self.assertTrue(h.close_connection)

    def test_exact_read_ok(self):
        h = self._handler()
        h.rfile = io.BytesIO(b'{"a":1}')
        self.assertEqual(h._read_exactly(7), b'{"a":1}')


