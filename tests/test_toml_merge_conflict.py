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


class TomlMergeTests(unittest.TestCase):
    def test_inline_table_conflict_refused(self):
        inline = 'model_providers = { qwen4_fast = { name = "x", base_url = "http://old" } }\n'
        with self.assertRaises(sc.ConfigError):
            sc._upsert_toml_section(inline, "[model_providers.qwen4_fast]",
                                    ['name = "new"', 'base_url = "http://new"'])

    def test_normal_append_valid(self):
        import tomllib
        out = sc._upsert_toml_section('model = "gpt"\n', "[model_providers.qwen4_fast]",
                                      ['name = "q"', 'base_url = "http://x"'])
        tomllib.loads(out)


