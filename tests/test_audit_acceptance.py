"""Regression tests for the 2026-12-21 cross-check acceptance-reliability fixes.

Covers: Gate A output integrity (eval_engine), native completion status
(eval_accuracy), frozen-corpus manifest coverage (bench_standard_v1_a2a), and
KLD self-comparison rejection (eval_kld).
"""
import json
import struct
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
import eval_engine  # noqa: E402
import eval_accuracy  # noqa: E402
import bench_standard_v1_a2a as bsv  # noqa: E402


def _stat(tag, n):
    return f"[{tag}]  {n} tokens | 100.0 tok/s | avg_accept=1.000 | prefill=1000.0 tok/s (ttft=0.010s)"


class GateAIntegrityTests(unittest.TestCase):
    def test_bare_token_lists_rejected(self):
        # The original false-pass: only ALL_*_IDS, no statistics/declared count.
        out = "ALL_NOSPEC_IDS:1\nALL_DFLASH2_IDS:1\n"
        with self.assertRaises(SystemExit) as exc:
            eval_engine.verify_engine_output(out, "both", 1)
        self.assertIn("statistics", str(exc.exception))

    def test_complete_output_accepted(self):
        out = (_stat("NOSPEC", 3) + "\nALL_NOSPEC_IDS:1,2,3\n"
               + _stat("DFLASH2", 3) + "\nALL_DFLASH2_IDS:1,2,3\n")
        outputs, _ = eval_engine.verify_engine_output(out, "both", 1)
        self.assertEqual(outputs[0]["nospec"], [1, 2, 3])

    def test_declared_count_mismatch_rejected(self):
        out = (_stat("NOSPEC", 3) + "\nALL_NOSPEC_IDS:1,2,3\n"
               + _stat("DFLASH2", 3) + "\nALL_DFLASH2_IDS:1,2\n")
        with self.assertRaises(SystemExit) as exc:
            eval_engine.verify_engine_output(out, "both", 1)
        self.assertIn("incomplete", str(exc.exception))

    def test_missing_spec_statistics_rejected(self):
        out = (_stat("NOSPEC", 3) + "\nALL_NOSPEC_IDS:1,2,3\nALL_DFLASH2_IDS:1,2,3\n")
        with self.assertRaises(SystemExit) as exc:
            eval_engine.verify_engine_output(out, "both", 1)
        self.assertIn("statistics", str(exc.exception))

    def test_iq_hybrid_mislabel_accepted(self):
        # Real IQ/Metal: [HYBRID] stat but ALL_DFLASH2_IDS label.
        out = (_stat("NOSPEC", 2) + "\nALL_NOSPEC_IDS:5,6\n"
               + _stat("HYBRID", 2) + "\nALL_DFLASH2_IDS:5,6\n")
        outputs, _ = eval_engine.verify_engine_output(out, "hybrid-both", 1)
        self.assertEqual(outputs[0]["hybrid"], [5, 6])


class NativeFinishTests(unittest.TestCase):
    def test_stop_token_present(self):
        self.assertEqual(eval_accuracy.native_finish([1, 2, 99], {99}, 8), "stop")

    def test_length_truncation(self):
        self.assertEqual(eval_accuracy.native_finish([1, 2, 3, 4], {99}, 4), "length")

    def test_short_no_stop_is_stop(self):
        self.assertEqual(eval_accuracy.native_finish([1, 2], {99}, 8), "stop")


class ManifestCoverageTests(unittest.TestCase):
    def _corpus(self, td, manifest_lines, build, requests):
        root = Path(td)
        (root / "requests").mkdir()
        (root / "build.json").write_text(json.dumps(build))
        for rid, spec in requests.items():
            (root / "requests" / f"{rid}.json").write_text(json.dumps(spec))
        import hashlib
        lines = []
        for name in manifest_lines:
            data = (root / name).read_bytes()
            lines.append(f"{hashlib.sha256(data).hexdigest()}  {name}")
        (root / "MANIFEST.sha256").write_text("\n".join(lines) + ("\n" if lines else ""))
        return root

    def test_empty_manifest_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            root = self._corpus(td, [], {"requests": [{"id": "a"}]}, {"a": {"id": "a"}})
            with self.assertRaises(ValueError):
                bsv.load_verified_corpus(root)

    def test_uncovered_request_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            # manifest covers build.json only, not the request file
            root = self._corpus(td, ["build.json"], {"requests": [{"id": "a"}]}, {"a": {"id": "a"}})
            with self.assertRaises(ValueError) as exc:
                bsv.load_verified_corpus(root)
            self.assertIn("does not cover", str(exc.exception))

    def test_id_mismatch_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            root = self._corpus(td, ["build.json", "requests/a.json"],
                                {"requests": [{"id": "a"}]}, {"a": {"id": "b"}})
            with self.assertRaises(ValueError) as exc:
                bsv.load_verified_corpus(root)
            self.assertIn("id mismatch", str(exc.exception))

    def test_valid_corpus_accepted(self):
        with tempfile.TemporaryDirectory() as td:
            root = self._corpus(td, ["build.json", "requests/a.json"],
                                {"requests": [{"id": "a"}]}, {"a": {"id": "a"}})
            sha, specs, build = bsv.load_verified_corpus(root)
            self.assertEqual(len(sha), 64)
            self.assertEqual(specs[0]["id"], "a")


class KldSelfCompareTests(unittest.TestCase):
    def test_self_comparison_rejected(self):
        try:
            import eval_kld
        except ImportError:
            self.skipTest("eval_kld requires numpy, unavailable in this interpreter")
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            ref = root / "ref.q4lg"
            n, v = 4, 8
            ref.write_bytes(struct.pack("<4I", eval_kld.Q4LG_MAGIC, n, v, 16) + b"\x00" * (n * v * 2))
            meta = root / "meta.json"
            meta.write_text(json.dumps({"sequences": [{"ids": [1, 2, 3], "track": "all"}]}))

            class Args:
                pass
            args = Args()
            args.meta = str(meta)
            args.ref = str(ref)
            args.cand = [f"self={ref}"]
            args.out = None
            with self.assertRaises(SystemExit) as exc:
                eval_kld.cmd_compare(args)
            self.assertIn("self-comparison", str(exc.exception))


if __name__ == "__main__":
    unittest.main()