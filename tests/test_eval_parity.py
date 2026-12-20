import io
import os
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
import eval_longctx  # noqa: E402

PASSKEY = "7319402"  # first passkey for a single --lengths entry
GOOD = [ord(c) for c in "PASSKEY: " + PASSKEY + " ok"]


class FakeTok:
    def encode(self, s, add_special_tokens=False):
        return [ord(c) for c in s]

    def decode(self, ids):
        return "".join(chr(i) for i in ids)


# Faithful engine doubles:
# - both/dflash2: [DFLASH2] + ALL_DFLASH2_IDS:
# - hybrid-both/hybrid (real IQ engine_iq.cu:4315-4320, Metal identical):
#   [HYBRID] stat line but fixed ALL_DFLASH2_IDS: label
# - all (Blackwell engine.cu:5795-5839): nospec + dflash2 + hybrid arms,
#   hybrid with ALL_HYBRID_IDS:
FAKE_ENGINE = r'''#!/usr/bin/env python3
import os, sys
assert "--model" in sys.argv, "engine model path was swallowed by --model-dir"
mode = sys.argv[sys.argv.index("--mode") + 1]

def emit(tag, ids_tag, key):
    ids = os.environ.get("FAKE_" + key)
    if ids is None:
        return
    print(f"[{tag}] {len(ids.split(',')) if ids else 0} tokens | 10.0 tok/s | "
          f"avg_accept=1.000 | prefill=100.0 tok/s (ttft=0.100s)", flush=True)
    print(f"ALL_{ids_tag}_IDS:" + ids, flush=True)

print("=== PROMPT_IDX 0 (1 tokens) ===", flush=True)
if mode in ("nospec", "both", "hybrid-both", "all"):
    emit("NOSPEC", "NOSPEC", "NOSPEC")
if mode in ("dflash2", "both"):
    emit("DFLASH2", "DFLASH2", "DFLASH2")
if mode in ("hybrid", "hybrid-both"):
    emit("HYBRID", "DFLASH2", "HYBRID")  # real IQ/Metal mislabel, must compat
if mode == "all":
    emit("DFLASH2", "DFLASH2", "DFLASH2")
    emit("HYBRID", "HYBRID", "HYBRID")  # Blackwell label
'''


def run_longctx(mode, nospec=None, dflash2=None, hybrid=None, kv=None, engine_source=FAKE_ENGINE):
    """Run eval_longctx.main against the fake engine; return (exit_code, output)."""
    env = {}
    for key, val in (("FAKE_NOSPEC", nospec), ("FAKE_DFLASH2", dflash2), ("FAKE_HYBRID", hybrid)):
        if val is not None:
            env[key] = ",".join(map(str, val))
    with tempfile.TemporaryDirectory() as td:
        engine = Path(td) / "fake_engine.py"
        engine.write_text(engine_source)
        engine.chmod(0o755)
        argv = ["eval_longctx.py", "--lengths", "64", "--mode", mode,
                "--bin", str(engine), "--model-dir", "unused", "--model", "model.q4iq"]
        if kv:
            argv += ["--kv", kv]
        out = io.StringIO()
        code = 0
        with patch.object(eval_longctx, "load_tokenizer", return_value=FakeTok()), \
                patch.object(sys, "argv", argv), \
                patch.dict(os.environ, env), \
                redirect_stdout(out):
            try:
                eval_longctx.main()
            except SystemExit as e:
                code = e.code if isinstance(e.code, int) else 1
        return code, out.getvalue()


class LongctxParityTests(unittest.TestCase):
    def test_both_equal_passes(self):
        code, out = run_longctx("both", GOOD, GOOD)
        self.assertEqual(code, 0, out)
        self.assertIn("Needle: 1/1", out)
        self.assertIn("DFlash2 Dec", out)

    def test_passkey_inside_larger_number_fails(self):
        for text in ('1' + PASSKEY + '2', ' ' * (120 - len(PASSKEY)) + PASSKEY + '0'):
            wrong = list(map(ord, text))
            code, out = run_longctx('both', wrong, wrong)
            self.assertNotEqual(code, 0)
            self.assertIn('NEEDLE MISS', out)

    def test_duplicate_or_truncated_records_fail_with_equal_ids(self):
        for source in (FAKE_ENGINE + 'print("ALL_DFLASH2_IDS:" + os.environ["FAKE_DFLASH2"])',
                       FAKE_ENGINE + 'print("[PARITY] DIFF")',
                       FAKE_ENGINE.replace('if ids else 0', '+ 1 if ids else 0')):
            code, out = run_longctx('both', GOOD, GOOD, engine_source=source)
            self.assertEqual(code, 1, out)
            self.assertIn('PARITY FAIL', out)

    def test_empty_lengths_do_not_pass(self):
        with patch.object(sys, 'argv', ['eval_longctx.py', '--lengths', ',']), \
                redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as exc:
            eval_longctx.main()
        self.assertNotEqual(exc.exception.code, 0)

    def test_both_token_mismatch_fails(self):
        bad = GOOD[:-1] + [999]
        code, out = run_longctx("both", GOOD, bad)
        self.assertEqual(code, 1)
        self.assertIn("PARITY FAIL", out)

    def test_both_length_mismatch_fails(self):
        code, out = run_longctx("both", GOOD, GOOD[:-1])
        self.assertEqual(code, 1)
        self.assertIn("PARITY FAIL", out)

    def test_both_missing_spec_fails(self):
        code, out = run_longctx("both", GOOD, None)
        self.assertEqual(code, 1)
        self.assertIn("PARITY FAIL", out)

    def test_both_empty_spec_fails(self):
        code, _ = run_longctx("both", GOOD, [])
        self.assertEqual(code, 1)

    # Real IQ/Metal hybrid-both: [HYBRID] + ALL_DFLASH2_IDS:
    def test_hybrid_both_real_iq_labels_pass(self):
        code, out = run_longctx("hybrid-both", GOOD, hybrid=GOOD)
        self.assertEqual(code, 0, out)
        self.assertIn("Hybrid Dec", out)

    def test_hybrid_both_real_iq_labels_mismatch_fails(self):
        code, out = run_longctx("hybrid-both", GOOD, hybrid=GOOD[:-1] + [999])
        self.assertEqual(code, 1)
        self.assertIn("PARITY FAIL", out)

    # Blackwell --mode all: must match nospec AND dflash2 AND hybrid.
    def test_all_equal_passes(self):
        code, out = run_longctx("all", GOOD, GOOD, GOOD)
        self.assertEqual(code, 0, out)
        self.assertIn("Parity: 1/1", out)
        self.assertIn("Hybrid Dec", out)  # last spec arm shown

    def test_all_missing_hybrid_fails(self):
        code, out = run_longctx("all", GOOD, GOOD, None)
        self.assertEqual(code, 1)
        self.assertIn("PARITY FAIL", out)

    def test_all_missing_dflash2_fails(self):
        code, out = run_longctx("all", GOOD, None, GOOD)
        self.assertEqual(code, 1)
        self.assertIn("PARITY FAIL", out)

    def test_all_dflash2_differs_fails(self):
        code, out = run_longctx("all", GOOD, GOOD[:-1] + [999], GOOD)
        self.assertEqual(code, 1)
        self.assertIn("PARITY FAIL", out)

    def test_all_hybrid_differs_fails(self):
        code, out = run_longctx("all", GOOD, GOOD, GOOD[:-1] + [999])
        self.assertEqual(code, 1)
        self.assertIn("PARITY FAIL", out)

    def test_single_nospec_parity_na(self):
        code, out = run_longctx("nospec", GOOD)
        self.assertEqual(code, 0, out)
        self.assertIn("Parity: N/A (single mode)", out)

    def test_single_hybrid_parity_na_and_header(self):
        code, out = run_longctx("hybrid", hybrid=GOOD)
        self.assertEqual(code, 0, out)
        self.assertIn("Hybrid Dec", out)
        self.assertIn("N/A", out)

    def test_single_dflash2_parity_na_and_header(self):
        code, out = run_longctx("dflash2", dflash2=GOOD)
        self.assertEqual(code, 0, out)
        self.assertIn("DFlash2 Dec", out)
        self.assertIn("N/A", out)

    def test_kv_int8_accepted_for_iq(self):
        code, out = run_longctx("both", GOOD, GOOD, kv="int8")
        self.assertEqual(code, 0, out)

    def test_needle_miss_fails_separately(self):
        code, out = run_longctx("both", [65, 66], [65, 66])
        self.assertEqual(code, 1)
        self.assertIn("Needle: 0/1", out)
        self.assertIn("Parity: 1/1", out)


if __name__ == "__main__":
    unittest.main()
