import contextlib
import io
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from tools import serve

REPO = Path(__file__).resolve().parent.parent


class KvResidentTests(unittest.TestCase):
    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        self.addCleanup(self._td.cleanup)
        root = Path(self._td.name)
        self.repo = root / "repo"
        self.models = root / "models"
        self.repo.mkdir()
        for name in ("qwen4_fast_iq", "qwen4_fast", "qwen4_fast_metal"):
            serve._exe(self.repo / name).touch()

    def build(self, track="iq3_xxs", kv_mode="int8", **kwargs):
        with patch.object(serve, "detect_nvidia_gpu", return_value=("RTX 3090", 24576, 8)):
            return serve.build_default_engine_cmd(
                self.repo, self.models, track, "--fp6", 65536, kv_mode, None, **kwargs)

    def test_iq_omitted_zero_and_nonzero(self):
        cmd, _ = self.build()
        self.assertNotIn("--kv-resident", cmd)
        for value in (0, 16384):
            with self.subTest(value=value):
                cmd, _ = self.build(kv_resident=value)
                self.assertEqual(cmd[cmd.index("--kv-resident") + 1], str(value))
                self.assertNotIn("--kv-stream", cmd)

    def test_incompatible_backend_and_resolved_precision(self):
        for kwargs in ({"track": "nvfp4"}, {"track": "metal"},
                       {"kv_mode": "bf16"}, {"kv_mode": "fp8"},
                       {"kv_mode": "int4"}, {"kv_mode": None}):
            with self.subTest(kwargs=kwargs), self.assertRaisesRegex(ValueError, "--kv-resident"):
                self.build(kv_resident=16384, **kwargs)

    def test_explicit_zero_forwarded_for_iq(self):
        for kv_mode in ("int8", "bf16"):
            with self.subTest(kv_mode=kv_mode):
                cmd, _ = self.build(kv_mode=kv_mode, kv_resident=0)
                self.assertEqual(cmd[cmd.index("--kv-resident") + 1], "0")

    def test_cli_preserves_omitted_and_zero(self):
        for args, expected in (([], None), (["--kv-resident", "0"], 0)):
            with self.subTest(args=args), patch.object(sys, "argv", ["serve.py", "--api-key", "test", "--tokenizer", str(self.repo), *args]), \
                    patch.object(serve, "build_default_engine_cmd", side_effect=RuntimeError("stop")) as build:
                with self.assertRaisesRegex(RuntimeError, "stop"):
                    serve.main()
                self.assertEqual(build.call_args.kwargs["kv_resident"], expected)

    def test_zero_allowed_on_other_backends_and_precisions(self):
        for kwargs in ({"track": "nvfp4"}, {"track": "metal"}, {"kv_mode": "bf16"}):
            with self.subTest(kwargs=kwargs), patch.object(serve, "detect_apple_silicon", return_value=("M1", 16)):
                cmd, _ = self.build(kv_resident=0, **kwargs)
                if kwargs.get("track") in ("nvfp4", "metal"):
                    self.assertNotIn("--kv-resident", cmd)
                else:
                    self.assertEqual(cmd[cmd.index("--kv-resident") + 1], "0")
    def run_cli(self, *args, tok=False):
        with tempfile.TemporaryDirectory() as td:
            if tok:
                (Path(td) / "tok").mkdir()
            return subprocess.run([sys.executable, str(REPO / "tools/serve.py"),
                "--models-dir", td, "--tokenizer", str(Path(td) / "tok"), "--api-key", "test", *args],
                cwd=REPO, capture_output=True, text=True, timeout=60)

    def test_auto_iq_and_explicit_model(self):
        model = self.repo / "trunk.gguf"
        model.touch()
        cmd, _ = self.build(track="auto", iq_model=model, kv_resident=16384)
        self.assertEqual(cmd[0], str(serve._exe(self.repo / "qwen4_fast_iq")))
        self.assertEqual(cmd[cmd.index("--kv-resident") + 1], "16384")

    def test_cli_forwards_explicit_zero_to_builder(self):
        tok = self.repo / "tokenizer"
        tok.mkdir()
        args = ["serve.py", "--host", "127.0.0.1", "--models-dir", str(self.models),
                "--tokenizer", str(tok), "--kv-resident", "0"]
        with patch.object(serve.sys, "argv", args), \
             patch.object(serve.socket, "gethostbyname", return_value="127.0.0.1"), \
             patch.object(serve, "build_default_engine_cmd", side_effect=RuntimeError("stop")) as build:
            with self.assertRaisesRegex(RuntimeError, "stop"):
                serve.main()
        self.assertEqual(build.call_args.kwargs["kv_resident"], 0)

    def test_engine_cmd_conflict_before_other_setup(self):
        for value in ("0", "16384"):
            with self.subTest(value=value), patch.object(serve.sys, "argv", ["serve.py", "--engine-cmd", "fake", "--kv-resident", value]), contextlib.redirect_stderr(io.StringIO()) as stderr:
                with self.assertRaises(SystemExit) as exc:
                    serve.main()
                self.assertEqual(exc.exception.code, 2)
                self.assertIn("--kv-resident cannot be combined with --engine-cmd", stderr.getvalue())

    def test_help_suppresses_legacy_flags(self):
        r = self.run_cli("--help")
        self.assertEqual(r.returncode, 0)
        self.assertNotIn("kv-stream", r.stdout)
        self.assertIn("default 65536 for INT8 windows >=65536, otherwise 0", " ".join(r.stdout.split()))
        self.assertIn("0 disables", r.stdout)

if __name__ == "__main__":
    unittest.main()
