import contextlib
import hashlib
import io
import json
import os
import tarfile
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from tools import scaffold


class UpdateTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parents[1])
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.repo = self.root / "repo"
        self.repo.mkdir()
        self.binary = self.repo / "qwen4_fast"
        self.binary.write_bytes(b"old binary")
        self.backup = self.repo / "qwen4_fast.prev"
        self.backup.write_bytes(b"old backup")
        self.state = self.root / "state.json"
        self.state.write_text('{"binary_release_tag": "old"}')
        self.asset = "qwen4_fast-linux-x86_64.tar.gz"
        self.api = "https://example.test/releases/latest"
        self.archive_url = "https://example.test/archive"
        self.sums_url = "https://example.test/sums"
        buf = io.BytesIO()
        with tarfile.open(fileobj=buf, mode="w:gz") as tar:
            info = tarfile.TarInfo("qwen4_fast")
            info.size = len(b"new binary")
            tar.addfile(info, io.BytesIO(b"new binary"))
        self.archive = buf.getvalue()
        self.digest = hashlib.sha256(self.archive).hexdigest()
        self.assets = [
            {"name": self.asset, "browser_download_url": self.archive_url},
            {"name": "SHA256SUMS.txt", "browser_download_url": self.sums_url},
        ]

    def run_update(self, assets=None, sums=None, api=None, argv=()):
        api = api or self.api
        release = {"tag_name": "new", "assets": self.assets if assets is None else assets}
        routes = {api: json.dumps(release).encode(), self.archive_url: self.archive,
                  self.sums_url: sums if sums is not None else f"{self.digest}  {self.asset}\n".encode()}
        calls = []

        def urlopen(req, timeout=None):
            calls.append((req.full_url, req.get_header("Authorization")))
            return io.BytesIO(routes[req.full_url])

        out, err = io.StringIO(), io.StringIO()
        with patch.dict(os.environ, {"QWEN4_RELEASE_API_URL": api, "GITHUB_TOKEN": "fake-token"}, clear=True), \
             patch.object(scaffold, "STATE_FILE", self.state), \
             patch.object(scaffold, "SERVER_FILE", self.root / "server.json"), \
             patch.object(scaffold, "_platform_release_asset_name", return_value=self.asset), \
             patch.object(scaffold, "probe_qwen4_health", return_value=("free", {})), \
             patch.object(scaffold, "_binary_supports_sampling", return_value=False), \
             patch.object(scaffold.urllib.request, "urlopen", side_effect=urlopen), \
             contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            try:
                scaffold.cmd_update(self.repo, list(argv))
                code = 0
            except SystemExit as exc:
                code = exc.code
        return code, out.getvalue() + err.getvalue(), calls

    def test_verified_install_and_custom_api_auth(self):
        code, output, calls = self.run_update()
        self.assertEqual(code, 0, output)
        self.assertTrue(all(auth is None for _, auth in calls))
        self.assertEqual(self.binary.read_bytes(), b"new binary")
        self.assertEqual(self.backup.read_bytes(), b"old binary")
        self.assertEqual(json.loads(self.state.read_text())["binary_release_tag"], "new")

    def test_github_api_receives_token(self):
        code, output, calls = self.run_update(api="https://api.github.com/repos/chenwainuo/qwen4_fast/releases/latest")
        self.assertEqual(code, 0, output)
        self.assertEqual(calls[0][1], "Bearer fake-token")
        self.assertTrue(all(auth is None for _, auth in calls[1:]))

    def test_check_does_not_require_checksum(self):
        code, output, calls = self.run_update(assets=self.assets[:1], argv=["--check"])
        self.assertEqual(code, 0, output)
        self.assertEqual(len(calls), 1)
        self.assertEqual(self.binary.read_bytes(), b"old binary")

    def test_unverified_release_preserves_binary_and_backup(self):
        for assets, sums, message in (
            (self.assets[:1], None, "SHA256SUMS.txt"),
            ([self.assets[0], {"name": "SHA256SUMS.txt"}], None, "SHA256SUMS.txt"),
            (None, b"", "missing"),
            (None, f"{self.digest}  other/{self.asset}\n".encode(), "missing"),
            (None, f"{'0' * 64}  {self.asset}\n".encode(), "mismatch"),
        ):
            with self.subTest(message=message, sums=sums):
                self.binary.write_bytes(b"old binary")
                self.backup.write_bytes(b"old backup")
                self.state.write_text('{"binary_release_tag": "old"}')
                code, output, _ = self.run_update(assets, sums)
                self.assertEqual(code, 1, output)
                self.assertIn(message, output)
                self.assertEqual(self.binary.read_bytes(), b"old binary")
                self.assertEqual(self.backup.read_bytes(), b"old backup")
                self.assertEqual(json.loads(self.state.read_text())["binary_release_tag"], "old")


if __name__ == "__main__":
    unittest.main()
