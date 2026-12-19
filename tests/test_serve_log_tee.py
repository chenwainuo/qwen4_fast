"""Diagnostics persistence: TeeStream mirror + engine-stderr drain (docs/tool-call-contract.md
"维护注意" and the tmpliu9v66d lesson — [gen]/[warn] lines must survive direct launches)."""

import io
import os
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from tools.serve import EngineWorker, TeeStream


class TeeStreamTests(unittest.TestCase):
    def test_mirror_writes_and_flushes(self):
        original = io.StringIO()
        with tempfile.TemporaryDirectory() as tmp:
            log = Path(tmp) / "serve.log"
            tee = TeeStream(SimpleNamespace(write=original.write, flush=original.flush,
                                             isatty=lambda: False, fileno=lambda: 1), log)
            self.addCleanup(tee.close)
            tee.write("line1\n")
            tee.write("line2\n")
            tee.flush()
            self.assertEqual(original.getvalue(), "line1\nline2\n")
            self.assertEqual(log.read_text(), "line1\nline2\n")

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
            tee = TeeStream(SimpleNamespace(write=original.write, flush=original.flush,
                                             isatty=lambda: False, fileno=lambda: 1), log)
            self.addCleanup(tee.close)
            lines = [f"line-{i}\n" for i in range(50)]

            def writer(chunk):
                for line in chunk:
                    tee.write(line)

            threads = [threading.Thread(target=writer, args=(lines[i::4],)) for i in range(4)]
            for t in threads:
                t.start()
            for t in threads:
                t.join()
            tee.flush()
            # Every line made it to both sinks exactly once, regardless of order.
            self.assertEqual(sorted(log.read_text().splitlines()),
                             sorted(f"line-{i}" for i in range(50)))

    def test_no_log_path_is_passthrough(self):
        original = io.StringIO()
        tee = TeeStream(original, None)
        tee.write("x\n")
        self.assertEqual(original.getvalue(), "x\n")


class EngineStderrDrainTests(unittest.TestCase):
    def test_engine_stderr_is_drained_into_our_stderr(self):
        # The engine has 65 fprintf(stderr, ...) sites; they must reach the mirrored
        # sys.stderr (and thus the log file), not an inherited fd that bypasses the tee.
        written = []
        with patch("tools.serve.sys.stderr", new=SimpleNamespace(write=written.append)), \
                patch("tools.serve.binary_supports_sampling", return_value=False), \
                patch("tools.serve.site" if False else "builtins.__import__",
                      side_effect=__import__):  # keep site import working
            import subprocess as sp

            class FakeProc:
                stdin = io.StringIO()
                stderr = iter(["CUDA ERROR 1: boom\n", "Cannot open model\n"])

                class _Lines(io.StringIO):
                    pass

                stdout = _Lines("READY\n")

                def wait(self):
                    return 0

                def poll(self):
                    return 0

            with patch.object(sp, "Popen", return_value=FakeProc()) as popen:
                worker = EngineWorker.__new__(EngineWorker)  # skip __init__/start
                worker.cmd = ["fake-engine"]
                worker.default_mode = "hybrid"
                worker.sampling_enabled = False
                worker.proc = FakeProc()
                EngineWorker.start(worker)
                # The drain thread may race the handshake; give it a moment.
                for _ in range(100):
                    if len(written) >= 2:
                        break
                    threading.Event().wait(0.01)
                self.assertTrue(all("[engine-err]" in w for w in written), written)
                self.assertEqual(popen.call_args.kwargs["stderr"], sp.PIPE)
                worker.proc = None  # nothing to stop


if __name__ == "__main__":
    unittest.main()
