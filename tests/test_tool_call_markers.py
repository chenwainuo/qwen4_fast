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


class ToolMarkerTests(unittest.TestCase):
    def setUp(self):
        self.tools = [{"type": "function", "function": {"name": "f", "parameters": {
            "type": "object", "properties": {"x": {"type": "string"}, "z": {"type": "object"}}}}}]

    def test_nested_markers_rejected(self):
        body = FO + "f>" + PO + "x>one" + PO + "y>two" + PC + FC
        self.assertIsNone(serve.parse_qwen4_tool_call(body, self.tools))

    def test_unparseable_object_rejected(self):
        body = FO + "f>" + PO + 'z>{"z":' + PC + FC
        self.assertIsNone(serve.parse_qwen4_tool_call(body, self.tools))

    def test_valid_string_still_structures(self):
        body = FO + "f>" + PO + "x>hello" + PC + FC
        r = serve.parse_qwen4_tool_call(body, self.tools)
        self.assertIsNotNone(r)
        self.assertEqual(r["function"]["arguments"], '{"x": "hello"}')


