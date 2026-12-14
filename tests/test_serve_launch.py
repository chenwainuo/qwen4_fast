import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import MagicMock, patch

from tools import serve


class FakeHTTPServer:
    daemon_threads = False
    RequestHandlerClass = None

    def __init__(self, *args, **kwargs):
        pass

    def server_close(self):
        pass


class MainLaunchTests(unittest.TestCase):
    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        self.addCleanup(self._td.cleanup)
        root = Path(self._td.name)
        self.repo = root / "repo"
        self.models = root / "models"
        (self.repo / "tools").mkdir(parents=True)
        (self.repo / "tools" / "serve.py").write_text("# fake serve module\n")
        self.iq_bin = serve._exe(self.repo / "qwen4_fast_iq")
        self.iq_bin.write_bytes(b"bin GEN_S bin")
        serve._exe(self.repo / "qwen4_fast").write_bytes(b"bin")
        (self.models / "tokenizer-compat").mkdir(parents=True)
        (self.models / "tokenizer-compat" / "tokenizer.json").write_bytes(b"{}")
        self.serve_file = str(self.repo / "tools" / "serve.py")

    def run_main(self, argv):
        with patch.object(serve, "__file__", self.serve_file), \
                patch.object(serve.sys, "argv", ["serve.py"] + argv), \
                patch.object(serve.sys, "platform", "linux"), \
                patch.object(serve, "detect_nvidia_gpu", return_value=("RTX 4070", 12288, 8)), \
                patch.object(serve, "ThreadingHTTPServer", FakeHTTPServer), \
                patch.object(serve, "load_qwen4_tokenizer", return_value=MagicMock()), \
                patch.object(serve, "EngineWorker", side_effect=RuntimeError("worker reached")) as worker:
            with self.assertRaisesRegex(RuntimeError, "worker reached"):
                serve.main()
        return worker.call_args

    def preview(self, argv):
        out, err = io.StringIO(), io.StringIO()
        with patch.object(serve, "__file__", self.serve_file), \
                patch.object(serve.sys, "argv", ["serve.py"] + argv), \
                patch.object(serve.sys, "platform", "linux"), \
                patch.object(serve, "detect_nvidia_gpu", return_value=("RTX 4070", 12288, 8)), \
                patch.object(serve, "ThreadingHTTPServer") as server, \
                patch.object(serve, "load_qwen4_tokenizer") as tokenizer, \
                patch.object(serve, "EngineWorker") as worker, \
                redirect_stdout(out), redirect_stderr(err), self.assertRaises(SystemExit) as ex:
            serve.main()
        server.assert_not_called()
        tokenizer.assert_not_called()
        worker.assert_not_called()
        return ex.exception.code, out.getvalue(), err.getvalue()

    def test_gguf_path_with_spaces(self):
        trunk = self.repo / "my trunk model.gguf"
        trunk.write_bytes(b"gguf")
        iq_dir = self.models / "iq3_xxs"
        iq_dir.mkdir()
        (iq_dir / "Qwen4-35B-A3B-ngram-IQ4_NL.gguf").touch()
        (iq_dir / "dflash2_q4.q4iq").touch()
        self.iq_bin.write_bytes(b"GEN_S --prefix-cache-slots")
        call = self.run_main([
            "--models-dir", str(self.models),
            "--iq-model", str(trunk),
        ])
        cmd = call.args[0]
        self.assertEqual(cmd[0], str(self.iq_bin))
        self.assertEqual(cmd[cmd.index("--model") + 1], str(trunk))
        code, out, _ = self.preview(["--dry-run", "--json", "--models-dir", str(self.models), "--iq-model", str(trunk)])
        plan = json.loads(out)
        self.assertEqual(code, 0)
        self.assertEqual(plan["argv"], cmd)
        self.assertEqual(plan["backend"], "cuda-iq")
        self.assertIn("--allow-sampling", cmd)
        self.assertIn("--prefix-cache-slots", cmd)

    def test_default_q4iq_auto_sizing_and_markers(self):
        iq_dir = self.models / "iq3_xxs"
        iq_dir.mkdir(parents=True)
        (iq_dir / "qwen4_iq.q4iq").write_bytes(b"w")
        prof = self.repo / "profiles" / "expert_profile_q4ep.bin"
        prof.parent.mkdir(parents=True)
        prof.write_bytes(b"p")
        call = self.run_main([
            "--models-dir", str(self.models),
            "--track", "auto",
        ])
        cmd = call.args[0]
        self.assertEqual(cmd[0], str(self.iq_bin))
        self.assertEqual(cmd[cmd.index("--model") + 1], str(iq_dir / "qwen4_iq.q4iq"))
        self.assertEqual(cmd[cmd.index("--max-seq") + 1], "65536")
        self.assertEqual(cmd[cmd.index("--kv") + 1], "int8")
        self.assertEqual(cmd[cmd.index("--expert-profile") + 1], str(prof))
        self.assertIn("--allow-sampling", cmd)
        self.assertTrue(call.kwargs["sampling_enabled"])

    def test_custom_engine_cmd_quoted_path_no_prefix(self):
        binary = self.repo / "my engine"
        binary.write_bytes(b"bin")
        custom = '"{}" --serve-stdin'.format(binary)
        call = self.run_main([
            "--models-dir", str(self.models),
            "--engine-cmd", custom,
            "--no-sampling",
            "--prefix-cache-slots", "0",
        ])
        cmd = call.args[0]
        self.assertEqual(cmd[0], str(binary))
        self.assertNotIn("--prefix-cache-slots", cmd)
        self.assertNotIn("--allow-sampling", cmd)
        self.assertFalse(call.kwargs["sampling_enabled"])

    def test_preview_redacts_custom_engine_secrets(self):
        code, out, err = self.preview([
            "--dry-run", "--json", "--models-dir", str(self.models),
            "--engine-cmd", "wrapper --pf-chunk 8192 --kv secret --token secret",
            "--api-key", "secret",
        ])
        plan = json.loads(out)
        self.assertEqual(code, 0)
        self.assertIsNone(plan["argv"])
        self.assertEqual(plan["pf_chunk"], 8192)
        self.assertNotIn("secret", out + err)

    def test_json_errors_are_single_schema_v1_object(self):
        (self.models / "trunk.gguf").write_bytes(b"gguf")
        iq_dir = self.models / "iq3_xxs"
        iq_dir.mkdir()
        (iq_dir / "Qwen4-35B-A3B-ngram-IQ4_NL.gguf").touch()
        cases = [
            (["--tokenizer", str(self.models / "nope")], "nope"),
            (["--track", "bogus"], "--track"),
            (["--iq-model", str(self.models / "trunk.gguf")], "dflash2_q4.q4iq"),
        ]
        for argv, expected in cases:
            with self.subTest(argv=argv):
                code, out, err = self.preview(["--dry-run", "--json", "--models-dir", str(self.models), *argv])
                doc = json.loads(out)
                self.assertEqual(err, "")
                self.assertNotEqual(code, 0)
                self.assertEqual(doc["schema_version"], 1)
                self.assertIn(expected, doc["errors"][0]["message"])

    def test_json_without_dry_run_fails_before_launch(self):
        code, _, err = self.preview(["--json"])
        self.assertNotEqual(code, 0)
        self.assertIn("--json requires --dry-run", err)


if __name__ == "__main__":
    unittest.main()
