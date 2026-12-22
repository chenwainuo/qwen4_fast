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


class DaemonProbeTests(unittest.TestCase):
    def test_stop_forwards_stored_key_for_non_loopback(self):
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            old_server, old_state = sc.SERVER_FILE, sc.STATE_FILE
            sc.SERVER_FILE = td / "server.json"
            sc.STATE_FILE = td / "state.json"
            try:
                sc.SERVER_FILE.write_text('{"pid": %d, "port": 18080, "host": "192.168.1.5"}' % os.getpid())
                sc.STATE_FILE.write_text('{"phone_api_key": "secret-key-123"}')
                captured = {}

                def fake_probe(host, port, timeout=1.5, *, api_key=""):
                    captured["host"] = host; captured["key"] = api_key
                    return "qwen4_fast", {"service": "qwen4_fast", "pid": os.getpid()}

                old_probe, old_alive, old_killpg, old_getpgid = (
                    sc.probe_qwen4_health, sc._is_pid_alive, sc.os.killpg, sc.os.getpgid)
                sc.probe_qwen4_health = fake_probe
                n = {"c": 0}

                def alive(pid):
                    n["c"] += 1
                    return n["c"] <= 1

                sc._is_pid_alive = alive
                sc.os.killpg = lambda *a: None
                sc.os.getpgid = lambda pid: pid
                try:
                    self.assertTrue(sc.stop_daemon())
                    self.assertEqual(captured["host"], "192.168.1.5")
                    self.assertEqual(captured["key"], "secret-key-123")
                finally:
                    sc.probe_qwen4_health = old_probe
                    sc._is_pid_alive = old_alive
                    sc.os.killpg = old_killpg
                    sc.os.getpgid = old_getpgid
            finally:
                sc.SERVER_FILE, sc.STATE_FILE = old_server, old_state


