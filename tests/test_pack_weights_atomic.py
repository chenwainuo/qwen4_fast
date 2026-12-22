"""Q4BWriter must publish atomically and never truncate an existing model.

torch/safetensors are offline packing deps not present in the CI interpreter,
so they are stubbed; the test exercises the writer's file-handling directly.
"""
import os
import struct
import sys
import tempfile
import types
import unittest
from pathlib import Path


def _load_pack_weights():
    # Stub the offline packing deps only long enough to import pack_weights, then
    # restore sys.modules so other tests (e.g. the numpy-dependent KLD test) see
    # the real interpreter state and skip correctly when deps are absent.
    injected = []
    if "numpy" not in sys.modules:
        try:
            import numpy  # noqa: F401
        except ImportError:
            sys.modules["numpy"] = types.ModuleType("numpy")
            injected.append("numpy")
    if "torch" not in sys.modules:
        torch = types.ModuleType("torch")
        for name in ("bfloat16", "float32", "float8_e4m3fn", "uint8", "int64"):
            setattr(torch, name, object())
        torch.cuda = types.SimpleNamespace(is_available=lambda: False)
        torch.Tensor = object
        sys.modules["torch"] = torch
        injected.append("torch")
    if "safetensors" not in sys.modules:
        st = types.ModuleType("safetensors")
        st.safe_open = lambda *a, **k: None
        sys.modules["safetensors"] = st
        injected.append("safetensors")
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
    try:
        import pack_weights
    finally:
        for name in injected:
            sys.modules.pop(name, None)
    return pack_weights


class Q4BWriterAtomicTests(unittest.TestCase):
    def test_finalize_publishes_atomically(self):
        pw = _load_pack_weights()
        with tempfile.TemporaryDirectory() as td:
            out = os.path.join(td, "model.q4b")
            w = pw.Q4BWriter(out)
            w.entries = []
            w.cur_off = 0
            w.finalize()
            self.assertTrue(os.path.isfile(out))
            with open(out, "rb") as f:
                magic, ver, n, data_start, total = struct.unpack("<QIIQQ", f.read(32))
            self.assertEqual(magic, pw.Q4B_MAGIC)
            self.assertEqual(n, 0)
            # temp file must be gone after a successful publish
            self.assertFalse(any(name.startswith(".q4b_") for name in os.listdir(td)))

    def test_failed_finalize_preserves_existing_model(self):
        pw = _load_pack_weights()
        with tempfile.TemporaryDirectory() as td:
            out = os.path.join(td, "model.q4b")
            Path(out).write_bytes(b"ORIGINAL-MODEL-BYTES")
            w = pw.Q4BWriter(out)
            w.entries = [("x" * 200, 0, 4, 1, [4])]  # name too long -> ValueError
            w.cur_off = 4
            with self.assertRaises(ValueError):
                w.finalize()
            self.assertEqual(Path(out).read_bytes(), b"ORIGINAL-MODEL-BYTES")
            del w
            self.assertFalse(any(name.startswith(".q4b_") for name in os.listdir(td)))


if __name__ == "__main__":
    unittest.main()