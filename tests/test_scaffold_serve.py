"""Tests for the `qwen4 serve` foreground passthrough in tools/scaffold.py.

No GPU, no daemon, no state writes: `--help` and a bad `--iq-model` path exit
inside serve.py's early validation before any engine work (serve.py rejects
--iq-model combinations before host/tokenizer/engine setup).

    python3 -m unittest tests.test_scaffold_serve
"""
from __future__ import annotations

import subprocess
import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
SCAFFOLD = REPO_ROOT / "tools" / "scaffold.py"


class ServePassthroughTests(unittest.TestCase):
    def test_help_exits_zero(self):
        """`qwen4 serve --help` shows serve.py's own parser and exits 0."""
        r = subprocess.run(
            [sys.executable, str(SCAFFOLD), "serve", "--help"],
            capture_output=True, text=True, cwd=REPO_ROOT, timeout=120,
        )
        self.assertEqual(r.returncode, 0)
        self.assertIn("--port", r.stdout)

    def test_explicit_argument_reaches_serve_parser(self):
        """A value with spaces reaches serve.py's parser verbatim and its error exits nonzero."""
        missing = str(REPO_ROOT / "no such dir" / "missing model.bin")
        r = subprocess.run(
            [sys.executable, str(SCAFFOLD), "serve", "--iq-model", missing],
            capture_output=True, text=True, cwd=REPO_ROOT, timeout=120,
        )
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("missing model.bin", r.stderr)


if __name__ == "__main__":
    unittest.main()
