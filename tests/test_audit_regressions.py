"""Offline checks for local configuration, model downloads and the engine pipe."""
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

from tools import download_weights as weights, scaffold, serve


class AuditTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def test_phone_secret_stays_out_of_argv_and_server_json(self):
        server = self.root / "server.json"
        with patch.multiple(scaffold, STATE_DIR=self.root, SERVER_FILE=server,
                            STATE_FILE=self.root / "state.json", SERVER_LOG=self.root / "log"), \
             patch.object(scaffold, "probe_qwen4_health", side_effect=[("free", {}), ("qwen4_fast", {"pid": 42})]), \
             patch.object(scaffold.subprocess, "Popen") as spawn:
            spawn.return_value.poll.return_value = None
            secret = scaffold._ensure_api_token()
            scaffold.start_or_reuse_daemon(Path("serve.py"), "models", "iq", "", "0.0.0.0", 8080, secret)
            self.assertNotIn(secret, spawn.call_args.args[0])
            self.assertEqual(spawn.call_args.kwargs["env"]["QWEN4_API_KEY"], secret)
            self.assertNotIn(secret, server.read_text())
            if os.name != "nt":
                for path in (server, scaffold.STATE_FILE):
                    self.assertEqual(path.stat().st_mode & 0o777, 0o600)

    def test_config_preserves_custom_fields_and_backs_up_original(self):
        cfg = self.root / ".codex/config.toml"
        cfg.parent.mkdir()
        before = '[model_providers.qwen4_fast]\ncustom = true\n[unrelated]\nname = "keep"\n'
        cfg.write_text(before)
        with patch.object(Path, "home", return_value=self.root):
            scaffold.write_harness_config(self.root / "project", "codex", "http://localhost/v1", 4096)
        self.assertEqual(cfg.with_name("config.toml.bak").read_text(), before)
        self.assertIn("custom = true", cfg.read_text())
        self.assertIn('[unrelated]\nname = "keep"', cfg.read_text())
        config = self.root / "opencode.json"
        config.write_text('{"keep": true}')
        scaffold.write_harness_config(self.root, "opencode", "http://localhost/v1", 4096)
        self.assertTrue(json.loads(config.read_text())["keep"])
        self.assertEqual(config.with_name("opencode.json.bak").read_text(), '{"keep": true}')

    def test_digest_before_replace_and_revision_pinned_resume(self):
        dest = self.root / "weight"
        dest.write_bytes(b"old")
        digest = hashlib.sha256(b"new").hexdigest()
        revision = "a" * 40
        args = ("user/repo", revision, digest, "weight", 3, dest, Mock())
        with patch.object(weights.urllib.request, "urlopen") as fetch:
            response = io.BytesIO(b"bad")
            response.status = 200
            fetch.return_value = response
            with self.assertRaisesRegex(RuntimeError, "Digest mismatch"):
                weights.download_file_resumable(*args)
            self.assertEqual(dest.read_bytes(), b"old")
            self.assertIn("/resolve/" + revision + "/", fetch.call_args.args[0].full_url)
            (self.root / f"weight.{digest}.part").write_bytes(b"n")
            response = io.BytesIO(b"ew")
            response.status = 206
            response.headers = {"Content-Range": "bytes 1-2/3"}
            fetch.return_value = response
            weights.download_file_resumable(*args)
            self.assertEqual(fetch.call_args.args[0].get_header("Range"), "bytes=1-")
            self.assertEqual(dest.read_bytes(), b"new")

    def test_offline_digest_failure_cannot_fall_back_to_local_files(self):
        files = weights._track_core_markers("iq3_xxs")
        for name in files:
            path = self.root / name
            path.parent.mkdir(exist_ok=True)
            path.write_bytes(b"a" * 2048)
        manifest = self.root / "iq3_xxs/.complete.json"
        data = {"repo_id": weights.DEFAULT_REPO, "files": dict.fromkeys(files, 2048)}
        manifest.write_text(json.dumps(data))
        with patch.object(sys, "argv", ["download", "--models-dir", str(self.root),
                                       "--track", "iq3_xxs", "--repo", weights.DEFAULT_REPO]), \
             patch.object(weights, "fetch_remote_file_list", side_effect=OSError("offline")):
            weights.main()
            data.update(revision="a" * 40, digests=dict.fromkeys(files, hashlib.sha256(b"a" * 2048).hexdigest()))
            manifest.write_text(json.dumps(data))
            weights.main()
            (self.root / files[0]).write_bytes(b"b" * 2048)
            with self.assertRaisesRegex(SystemExit, "offline"):
                weights.main()

    def test_hermes_keeps_next_section(self):
        path = self.root / ".hermes/config.yaml"
        path.parent.mkdir()
        original = "model:\n  default: old\ngateway:\n  port: 1234\n"
        path.write_text(original)
        with patch.object(Path, "home", return_value=self.root):
            scaffold.write_harness_config(self.root, "hermes", "http://localhost/v1", 4096)
        self.assertTrue(path.read_text().endswith("gateway:\n  port: 1234\n"))
        self.assertEqual(path.with_name("config.yaml.bak").read_text(), original)

    def test_ignore_wrong_range(self):
        path = self.root / "part"
        path.write_bytes(b"n")
        response = io.BytesIO(b"ew")
        response.status = 206
        response.headers = {"Content-Range": "bytes 0-1/3"}
        with patch.object(weights.urllib.request, "urlopen", return_value=response):
            with self.assertRaisesRegex(RuntimeError, "offset"):
                weights._download_single_stream("https://example.invalid/file", path, 3, Mock(), max_retries=1)
        self.assertEqual(path.read_bytes(), b"n")

    def test_silent_engine_cannot_hold_the_lock(self):
        cmd = [sys.executable, "-u", "-c", "import time; print('READY'); time.sleep(10)"]
        worker = serve.EngineWorker(cmd)
        self.addCleanup(worker.stop)
        with patch.object(serve, "ENGINE_READ_TIMEOUT_S", 0.1):
            with self.assertRaisesRegex(RuntimeError, "crashed"):
                list(worker.stream_tokens([1], 1, []))
        self.assertFalse(worker.lock.locked())
