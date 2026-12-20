"""Exercise diagnostics persistence, engine stderr draining and shutdown without a GPU."""

import io
import os
import subprocess
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from tools import serve
from tools.serve import EngineWorker, TeeStream


class TeeStreamTests(unittest.TestCase):
    def test_mirror_writes_and_flushes(self):
        original = io.StringIO()
        with tempfile.TemporaryDirectory() as tmp:
            log = Path(tmp) / "serve.log"
            tee = TeeStream(original, log)
            tee.write("line1\n")
            tee.write("line2\n")
            tee.flush()
            self.assertEqual(original.getvalue(), "line1\nline2\n")
            self.assertEqual(log.read_text(), "line1\nline2\n")
            tee.close()
            self.assertFalse(original.closed)

    def test_encoding_forwarded(self):
        tee = TeeStream(io.StringIO(), None)
        self.assertEqual(tee.encoding, "utf-8")

    def test_write_failure_does_not_raise(self):
        original = io.StringIO()

        class BrokenLog:
            def write(self, data):
                raise OSError("disk full")

            def flush(self):
                raise OSError("disk full")

        tee = TeeStream(original, None)
        tee._log = BrokenLog()  # simulate a failing log file
        tee.write("still served\n")  # must not raise; the original stream still gets it
        self.assertEqual(original.getvalue(), "still served\n")

    def test_concurrent_writes_interleave_at_line_boundaries(self):
        original = io.StringIO()
        with tempfile.TemporaryDirectory() as tmp:
            log = Path(tmp) / "serve.log"
            tee = TeeStream(original, log)
            lines = [f"line-{i}\n" for i in range(50)]

            def writer(chunk):
                for line in chunk:
                    tee.write(line)

            threads = [threading.Thread(target=writer, args=(lines[i::4],)) for i in range(4)]
            for t in threads:
                t.start()
            for t in threads:
                t.join()
            tee.close()
            self.assertEqual(sorted(log.read_text().splitlines(keepends=True)), sorted(lines))
            self.assertEqual(original.getvalue(), log.read_text())

    def test_no_log_path_is_passthrough(self):
        original = io.StringIO()
        tee = TeeStream(original, None)
        tee.write("x\n")
        self.assertEqual(original.getvalue(), "x\n")

    def test_broken_original_keeps_logging(self):
        with tempfile.TemporaryDirectory() as tmp:
            log = Path(tmp) / "serve.log"
            original = Mock()
            original.write.side_effect = BrokenPipeError()
            tee = TeeStream(original, log)
            self.assertEqual(tee.write("first\n"), 6)
            tee.flush()
            tee.write("last\n")
            tee.close()
            self.assertEqual(log.read_text(), "first\nlast\n")
            original.write.assert_called_once()
            original.fileno.assert_not_called()
            original.close.assert_not_called()


class EngineStderrDrainTests(unittest.TestCase):
    def test_restart_and_stop_drain_each_process_to_its_own_sink(self):
        cmd = [sys.executable, "-B", "-u", "-c",
               "import sys; print('READY'); sys.stdin.readline(); "
               "print('first', file=sys.stderr); print('last', file=sys.stderr)"]
        first, second = io.StringIO(), io.StringIO()
        with patch.object(sys, "stderr", first):
            worker = EngineWorker(cmd)
        self.addCleanup(worker.stop)
        with patch.object(sys, "stderr", second):
            worker.start()
        worker.stop()
        for sink in (first, second):
            self.assertEqual(sink.getvalue(), "[engine-err] first\n[engine-err] last\n")

    def test_failed_sink_and_invalid_bytes_do_not_block_ready(self):
        sink = Mock()
        sink.write.side_effect = [OSError("unavailable"), None, None]
        # Bound the fake engine's lifetime if a regression fills the stderr pipe.
        cmd = [sys.executable, "-B", "-u", "-c",
               "import os, sys, threading; timer = threading.Timer(5, os._exit, (1,)); timer.start(); "
               r"sys.stderr.buffer.write(b'first\n\xff' + b'x' * 1048576 + b'\nlast\n'); "
               "timer.cancel(); print('READY'); sys.stdin.readline()"]
        with patch.object(sys, "stderr", sink):
            worker = EngineWorker(cmd)
            worker.stop()
        self.assertEqual(sink.write.call_count, 3)
        sink.write.assert_called_with("[engine-err] last\n")

    def test_crash_during_generation_drains_and_closes_pipes(self):
        cmd = [sys.executable, "-B", "-u", "-c",
               "import sys; print('READY'); sys.stdin.readline(); print('crash', file=sys.stderr)"]
        with patch.object(sys, "stderr", io.StringIO()) as sink:
            worker = EngineWorker(cmd)
            self.addCleanup(worker.stop)
            proc = worker.proc
            with self.assertRaisesRegex(RuntimeError, "crashed mid-generation"):
                list(worker.stream_tokens([1], 2, []))
            self.assertEqual(sink.getvalue(), "[engine-err] crash\n")
            self.assertTrue(all(p.closed for p in (proc.stdin, proc.stdout, proc.stderr)))

    def test_failure_before_ready_drains_stderr(self):
        with patch.object(sys, "stderr", io.StringIO()) as sink:
            with self.assertRaisesRegex(RuntimeError, "before READY"):
                EngineWorker([sys.executable, "-B", "-c", "import sys; print('failure', file=sys.stderr)"])
            self.assertEqual(sink.getvalue(), "[engine-err] failure\n")


class StartupLoggingTests(unittest.TestCase):
    def test_cli_and_engine_secrets_never_echo_and_streams_restore(self):
        with tempfile.TemporaryDirectory() as tmp:
            log = Path(tmp) / "serve.log"
            engine = (f'"{sys.executable}" -B -u -c "import sys; print(\'READY\'); sys.stdin.readline()" '
                      '--api-key hidden-engine --token=hidden-other')
            args = ["serve.py", "--models-dir", tmp, "--tokenizer", tmp, "--log-file", str(log),
                    "--api-key", "hidden-one", "--api-key=hidden-two", "--ap", "hidden-three",
                    "--api=hidden-four", "--eng", "old hidden-five", f"--engine-cmd={engine}"]
            with (patch.object(sys, "argv", args), patch.object(sys, "stdout", io.StringIO()) as out,
                  patch.object(sys, "stderr", io.StringIO()) as err, patch.object(serve, "load_qwen4_tokenizer"),
                  patch.object(serve.ThreadingHTTPServer, "__init__", return_value=None),
                  patch.object(serve.ThreadingHTTPServer, "serve_forever"),
                  patch.object(serve.ThreadingHTTPServer, "server_close")):
                serve.main()
                self.assertIs(sys.stdout, out)
                self.assertIs(sys.stderr, err)
            mirror = log.read_text(encoding="utf-8")
            self.assertIn("Engine READY", mirror)
            self.assertIn("logging to", mirror)
            self.assertNotIn("hidden-", mirror + out.getvalue() + err.getvalue())

    def test_empty_log_file_disables_default_even_on_early_exit(self):
        with tempfile.TemporaryDirectory() as tmp:
            args = ["serve.py", "--models-dir", tmp, "--log-file", ""]
            with (patch.object(serve, "__file__", str(Path(tmp) / "tools/serve.py")),
                  patch.object(sys, "argv", args), patch.object(sys, "stderr", io.StringIO()) as err):
                out = sys.stdout
                with self.assertRaisesRegex(SystemExit, "Tokenizer directory not found"):
                    serve.main()
                self.assertIs(sys.stderr, err)
                self.assertIs(sys.stdout, out)
            self.assertFalse((Path(tmp) / "logs").exists())

    def test_second_mirror_open_failure_closes_first_and_warns(self):
        with tempfile.TemporaryDirectory() as tmp:
            args = ["serve.py", "--models-dir", tmp, "--log-file", str(Path(tmp) / "serve.log")]
            first = io.StringIO()
            with (patch.object(serve, "open", create=True, side_effect=[first, OSError("disk full")]),
                  patch.object(sys, "argv", args), patch.object(sys, "stderr", io.StringIO()) as err):
                out = sys.stdout
                with self.assertRaisesRegex(SystemExit, "Tokenizer directory not found"):
                    serve.main()
                self.assertIs(sys.stderr, err)
                self.assertIs(sys.stdout, out)
                self.assertTrue(first.closed)
                self.assertIn("disk full", err.getvalue())

    @unittest.skipUnless(os.name == "posix", "POSIX SIGINT and pipes")
    def test_sigint_after_parent_tee_exits(self):
        # Exercise actual interpreter finalization, including its final stdout flush.
        code = """
import os, signal, sys, threading
from unittest.mock import Mock
from tools import serve

merged = sys.argv.pop(1) == 'merged'

class Server(serve.ThreadingHTTPServer):
    def __init__(self, *args):
        self.done = threading.Event()
    def serve_forever(self):
        reader, writer = os.pipe()
        os.close(reader)
        os.dup2(writer, 1)
        if merged:
            os.dup2(writer, 2)
        os.close(writer)
        with sys.stdout.lock:
            signal.raise_signal(signal.SIGINT)
        assert self.done.wait(2)
    def shutdown(self):
        self.done.set()
    def server_close(self):
        pass

serve.ThreadingHTTPServer = Server
serve.load_qwen4_tokenizer = Mock()
serve.load_qwen4_tokenizer.return_value.encode.return_value = []
serve.EngineWorker = Mock()
serve.EngineWorker.return_value.stop.side_effect = lambda: print('worker stopped', file=sys.stderr)
serve.main()
"""
        for mode, flags in (("stdout", []), ("merged", ["-u"])):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as tmp:
                log = Path(tmp) / "serve.log"
                p = subprocess.run(
                    [sys.executable, "-B", *flags, "-c", code, mode, "--models-dir", tmp, "--tokenizer", tmp,
                     "--engine-cmd", "fake-engine", "--log-file", str(log)],
                    cwd=Path(__file__).resolve().parents[1], capture_output=True, text=True, timeout=10)
                mirror = log.read_text(encoding="utf-8")
                self.assertEqual(p.returncode, 0, p.stderr)
                self.assertIn("Shutting down (signal 2)", mirror)
                self.assertIn("worker stopped", mirror)
                for marker in ("Traceback", "Exception ignored", "unraisablehook"):
                    self.assertNotIn(marker, mirror + p.stderr)


if __name__ == "__main__":
    unittest.main()
