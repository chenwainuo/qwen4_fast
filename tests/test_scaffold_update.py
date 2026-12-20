import contextlib
import hashlib
import io
import json
import os
import tarfile
import tempfile
import unittest
import zipfile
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
        self.make_archive()
        self.assets = [
            {"name": self.asset, "browser_download_url": self.archive_url},
            {"name": "SHA256SUMS.txt", "browser_download_url": self.sums_url},
        ]

    def make_archive(self, *extra):
        buf = io.BytesIO()
        with tarfile.open(fileobj=buf, mode="w:gz") as tar:
            for name, payload in (("qwen4_fast", b"new binary"), *extra):
                info = tarfile.TarInfo(name)
                info.size = len(payload)
                tar.addfile(info, io.BytesIO(payload))
        self.archive = buf.getvalue()
        self.digest = hashlib.sha256(self.archive).hexdigest()

    def run_update(self, assets=None, sums=None, api=None, argv=(), running=False):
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
             patch.object(scaffold, "probe_qwen4_health", return_value=("qwen4_fast" if running else "free", {})), \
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

    def test_rejects_corrupt_state_before_network_or_writes(self):
        for data in (b'{broken', b'\xff', b'null', b'[]', b'{"x":1,"x":2}',
                     b'{"nested":{"x":NaN}}', b'{"x":1e9999}'):
            with self.subTest(data=data):
                self.state.write_bytes(data)
                code, output, calls = self.run_update()
                self.assertEqual(code, 1, output)
                self.assertIn("state.json", output)
                self.assertEqual(calls, [])
                self.assertEqual(self.state.read_bytes(), data)
                self.assertEqual(self.binary.read_bytes(), b"old binary")
                self.assertEqual(self.backup.read_bytes(), b"old backup")

    def test_rejects_duplicate_and_reserved_destinations_before_stop(self):
        for name in ("dir/qwen4_fast", "QWEN4_FAST", "qwen4_fast.prev", "other.PREV"):
            with self.subTest(name=name), patch.object(scaffold, "stop_daemon") as stop:
                self.make_archive((name, b"duplicate"))
                code, output, _ = self.run_update(running=True)
                self.assertEqual(code, 1, output)
                stop.assert_not_called()
                self.assertEqual(self.binary.read_bytes(), b"old binary")
                self.assertEqual(self.backup.read_bytes(), b"old backup")
                self.assertEqual(set(self.repo.iterdir()), {self.binary, self.backup})

    def test_preflights_every_destination_before_stop(self):
        self.make_archive(("qwen4_fast_iq", b"new iq"))
        iq = self.repo / "qwen4_fast_iq"
        iq.write_bytes(b"old iq")
        unsafe = self.repo / "qwen4_fast_iq.prev"
        unsafe.mkdir()
        with patch.object(scaffold, "stop_daemon") as stop:
            code, output, _ = self.run_update(running=True)
        self.assertEqual(code, 1, output)
        self.assertIn(unsafe.name, output)
        stop.assert_not_called()
        self.assertEqual(self.binary.read_bytes(), b"old binary")
        self.assertEqual(self.backup.read_bytes(), b"old backup")
        self.assertEqual(iq.read_bytes(), b"old iq")
        self.assertEqual(set(self.repo.iterdir()), {self.binary, self.backup, iq, unsafe})

    @unittest.skipIf(os.name == "nt", "Creating symlinks may require elevated privileges")
    def test_rejects_symlink_backup_before_stop(self):
        self.backup.unlink()
        self.backup.symlink_to(self.state)
        with patch.object(scaffold, "stop_daemon") as stop:
            code, output, _ = self.run_update(running=True)
        self.assertEqual(code, 1, output)
        self.assertIn(self.backup.name, output)
        stop.assert_not_called()
        self.assertTrue(self.backup.is_symlink())
        self.assertEqual(self.state.read_text(), '{"binary_release_tag": "old"}')
        self.assertEqual(self.binary.read_bytes(), b"old binary")

    def test_refused_stop_discards_staging_and_keeps_originals(self):
        with patch.object(scaffold, "stop_daemon", return_value=False) as stop:
            code, output, _ = self.run_update(running=True)
        stop.assert_called_once_with()
        self.assertIn("could not be stopped", str(code))
        self.assertNotIn("Updated to", output)
        self.assertEqual(self.binary.read_bytes(), b"old binary")
        self.assertEqual(self.backup.read_bytes(), b"old backup")
        self.assertEqual(self.state.read_text(), '{"binary_release_tag": "old"}')
        self.assertEqual(set(self.repo.iterdir()), {self.binary, self.backup})
        self.assertEqual(set(self.root.iterdir()), {self.repo, self.state})

    def test_zip_install_without_state_or_hard_links(self):
        self.state.unlink()
        self.asset = "qwen4_fast-windows-x86_64.zip"
        self.assets[0]["name"] = self.asset
        exe = self.repo / "qwen4_fast.exe"
        exe.write_bytes(b"old exe")
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as archive:
            archive.writestr(exe.name, b"new exe")
            archive.writestr("dist/runtime.dll", b"library")
        self.archive = buf.getvalue()
        self.digest = hashlib.sha256(self.archive).hexdigest()
        with patch.object(scaffold.os, "link", side_effect=OSError("no hard links")):
            code, output, _ = self.run_update()
        self.assertEqual(code, 0, output)
        self.assertEqual(exe.read_bytes(), b"new exe")
        self.assertEqual((self.repo / "qwen4_fast.exe.prev").read_bytes(), b"old exe")
        self.assertEqual((self.repo / "runtime.dll").read_bytes(), b"library")
        self.assertEqual(json.loads(self.state.read_text())["binary_release_tag"], "new")

    def test_rolls_back_swaps_and_previous_backups_in_reverse_order(self):
        self.make_archive(("THIRD_PARTY_NOTICES.md", b"added"), ("qwen4_fast_iq", b"new iq"))
        iq = self.repo / "qwen4_fast_iq"
        iq.write_bytes(b"old iq")
        original = {p: p.read_bytes() for p in self.repo.iterdir()}
        state = self.state.read_bytes()
        replace = os.replace
        for target, expected in ((iq, [self.binary]), (self.backup, [iq, self.binary]),
                                 (self.state, [self.backup, iq, self.binary])):
            with self.subTest(target=target):
                restored = []

                def fail_swap(src, dst):
                    if Path(dst) == target:
                        self.assertEqual(self.binary.read_bytes(), b"new binary")
                        raise OSError("simulated swap failure")
                    if Path(src).parent.name.startswith(".qwen4_rollback_"):
                        restored.append(Path(dst))
                    replace(src, dst)

                with patch.object(scaffold.os, "replace", side_effect=fail_swap):
                    code, output, _ = self.run_update()
                self.assertEqual(code, 1, output)
                self.assertIn("simulated swap failure", output)
                self.assertEqual(restored, expected)
                self.assertEqual(self.state.read_bytes(), state)
                self.assertEqual({p: p.read_bytes() for p in self.repo.iterdir()}, original)
                self.assertEqual(set(self.root.iterdir()), {self.repo, self.state})

    def test_failed_restore_keeps_recovery_files_and_continues_rollback(self):
        replace = os.replace

        def fail_restore(src, dst):
            if Path(dst) == self.state or (Path(src).parent.name.startswith(".qwen4_rollback_")
                                          and Path(dst) == self.backup):
                raise OSError("simulated failure")
            replace(src, dst)

        with patch.object(scaffold.os, "replace", side_effect=fail_restore):
            code, output, _ = self.run_update()
        self.assertEqual(code, 1, output)
        recovery, = self.repo.glob(".qwen4_rollback_*")
        self.assertIn(str(recovery), output)
        self.assertEqual((recovery / self.backup.name).read_bytes(), b"old backup")
        self.assertEqual(self.binary.read_bytes(), b"old binary")
        self.assertEqual(self.state.read_text(), '{"binary_release_tag": "old"}')

    def test_multi_file_install_preserves_state_and_unrelated_temporary_file(self):
        self.make_archive(("qwen4_fast_iq", b"new iq"), ("THIRD_PARTY_NOTICES.md", b"notice"))
        self.state.write_text('{"track":"iq"}')
        unrelated = self.root / "state.json.tmp"
        unrelated.write_text("keep")
        with patch.object(scaffold, "stop_daemon", return_value=True) as stop:
            code, output, _ = self.run_update(running=True)
        self.assertEqual(code, 0, output)
        stop.assert_called_once_with()
        self.assertEqual(unrelated.read_text(), "keep")
        self.assertEqual(json.loads(self.state.read_text())["track"], "iq")
        self.assertEqual(self.backup.read_bytes(), b"old binary")
        self.assertEqual((self.repo / "qwen4_fast_iq").read_bytes(), b"new iq")
        self.assertEqual((self.repo / "THIRD_PARTY_NOTICES.md").read_bytes(), b"notice")
        self.assertFalse(list(self.repo.glob(".qwen4_*")))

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
