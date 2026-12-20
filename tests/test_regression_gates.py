"""Offline regression tests. Never launch an engine or execute HumanEval answers."""
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from unittest.mock import patch

from tools import bench_iq_3090_4070 as bench, eval_accuracy as accuracy, eval_engine as engine


class Tokenizer:
    def encode(self, text, **kwargs):
        return list(map(ord, text))

    def decode(self, ids, **kwargs):
        return "".join(map(chr, ids))

    def convert_tokens_to_ids(self, token):
        return 0


def invoke(module, *args):
    log = io.StringIO()
    with patch.object(sys, "argv", [module.__name__, *args]), redirect_stdout(log), redirect_stderr(log):
        try:
            module.main()
        except SystemExit as exc:
            if isinstance(exc.code, int):
                return exc.code, log.getvalue()
            return 1, log.getvalue() + str(exc)
    return 0, log.getvalue()


def batch(*records):
    return "".join(f"=== PROMPT_IDX {i} (5 tokens) ===\n{record}" for i, record in enumerate(records))


NS = "ALL_NOSPEC_IDS:49,50\n"
DF = "ALL_DFLASH2_IDS:49,50\n"
HY = "ALL_HYBRID_IDS:49,50\n"
IQ_HY = "[HYBRID] 2 tokens | 10.0 tok/s\n" + DF


class ParityTests(unittest.TestCase):
    def check_engine(self, output, *args):
        with patch.object(engine, "load_tokenizer", return_value=Tokenizer()), \
             patch.object(subprocess, "run", return_value=subprocess.CompletedProcess([], 0, output)):
            return invoke(engine, *args)

    def test_quick_single_prompt_and_three_way_parity(self):
        code, log = self.check_engine(NS + DF, "--quick")
        self.assertEqual(code, 0, log)
        code, log = self.check_engine(NS + DF + HY, "--quick", "--all")
        self.assertEqual(code, 0, log)
        self.assertIn("nospec vs hybrid", log)
        for output in (NS + DF, NS + HY, DF + HY, NS + DF + HY.replace("50", "51")):
            with self.subTest(output=output):
                self.assertNotEqual(self.check_engine(output, "--quick", "--all")[0], 0)

    def test_bad_or_missing_results_never_report_bit_exact(self):
        for output in ("", NS, NS + DF.replace(",50", ""), NS + DF.replace("50", "51"),
                       (NS + DF).replace("49,50", ""), NS + DF + DF, NS + DF.replace(",", ",,"),
                       NS + "[DFLASH2] 3 tokens\n" + DF, batch(NS + DF) * 2,
                       "[DFLASH2] 2 tokens\n" + NS + DF, NS + DF.replace("49", "-1")):
            with self.subTest(output=output):
                code, log = self.check_engine(output, "--quick")
                self.assertNotEqual(code, 0, log)
                self.assertNotIn("BIT-EXACT", log)
        self.assertNotEqual(self.check_engine(batch(NS + DF))[0], 0)
        self.assertNotEqual(self.check_engine(NS + DF, "0", "--quick")[0], 0)
        with patch.object(engine, "PROMPTS", []):
            self.assertNotEqual(self.check_engine("")[0], 0)

    def check_bench(self, output, mode, *args, rc=0):
        with patch.object(bench, "_load_tok", return_value=Tokenizer()), \
             patch.object(bench, "_run_stream", return_value=(rc, output)):
            return invoke(bench, "--mode", mode, *args)

    def test_board_checks_every_requested_arm_and_prompt(self):
        for mode, record in (("both", NS + DF), ("hybrid-both", NS + IQ_HY), ("all", NS + DF + HY),
                             ("nospec", NS), ("hybrid", IQ_HY), ("dflash2", DF)):
            with self.subTest(mode=mode):
                code, log = self.check_bench(batch(*([record] * 4)), mode)
                self.assertEqual(code, 0, log)
                self.assertNotEqual(self.check_bench(batch(*([record] * 3)), mode)[0], 0)
        for record in (NS, NS + DF.replace(",50", ""), NS + DF.replace("50", "51"),
                       NS + DF + "[PARITY] 2/2 exact match (DIFF)\n"):
            self.assertNotEqual(self.check_bench(batch(NS + DF, NS + DF, NS + DF, record), "both")[0], 0)
        self.assertNotEqual(self.check_bench(batch(*([NS + DF] * 4)), "hybrid-both")[0], 0)
        self.assertEqual(self.check_bench("", "both", rc=7)[0], 7)

    def test_needle_requires_both_exact_parity_and_the_passkey(self):
        ids = ",".join(map(str, Tokenizer().encode("7492813")))
        good = (NS + DF).replace("49,50", ids)
        code, log = self.check_bench(good, "both", "--needle-len", "64")
        self.assertEqual(code, 0, log)
        self.assertIn("NEEDLE_RESULT: PASS", log)
        for bad in (NS + DF, good.replace(ids, ids + ",48"), good.replace(ids, "49", 1), ""):
            self.assertNotEqual(self.check_bench(bad, "both", "--needle-len", "64")[0], 0)


class AccuracyTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.prefix = Path(temp.name) / "result"
        self.gsm = [{"question": "q", "answer": "#### 12"}, {"question": "q2", "answer": "#### 13"}]
        self.he = [{"prompt": "stub", "test": "", "entry_point": "unused", "task_id": "test"}]

    def measure(self, outputs, *args, suite="gsm8k", configs="REF", he_passed=True):
        replies = [subprocess.CompletedProcess([], 0, output) for output in outputs]
        with patch.object(accuracy, "load_tokenizer", return_value=Tokenizer()), \
             patch.object(accuracy, "load_gsm8k", return_value=self.gsm), \
             patch.object(accuracy, "load_humaneval", return_value=self.he), \
             patch.object(accuracy, "check_humaneval_solution", return_value=(he_passed, "")), \
             patch.object(subprocess, "run", side_effect=replies):
            return invoke(accuracy, "--suite", suite, "--configs", configs, "--gsm-limit", "2",
                          "--he-limit", "1", "--out-prefix", str(self.prefix), *args)

    def test_measurement_has_no_self_comparison(self):
        code, log = self.measure([batch(DF, DF)])
        self.assertEqual(code, 0, log)
        self.assertIn("MEASUREMENT ONLY", log)
        self.assertNotIn("QUALITY GATE: PASS", log)
        self.assertIn("exact_vs_ref = N/A", log)
        summary = json.loads(Path(f"{self.prefix}_gsm8k2.json").read_text())
        self.assertNotIn("exact_seq_vs_ref", summary["REF"])
        self.assertEqual(summary["REF"]["correct"], 1)

    def test_gates_use_unrounded_counts_for_every_configuration(self):
        perfect = batch(DF, DF.replace("50", "51"))
        self.assertEqual(self.measure([perfect], "--min-gsm-correct", "2")[0], 0)
        code, log = self.measure([perfect, batch(DF, DF)], "--min-gsm-correct", "2", configs="REF,FAST4")
        self.assertEqual(code, 1, log)
        self.assertIn("FAST4: 1/2, minimum 2 => FAIL", log)
        self.assertIn("exact_vs_ref = 1/2", log)
        for ok in (False, True):
            code, log = self.measure([DF, perfect], "--min-he-passed", "1", "--min-gsm-correct", "2",
                                     suite="all", he_passed=ok)
            self.assertEqual(code, 0 if ok else 1, log)
            self.assertIn("QUALITY GATE: PASS" if ok else "QUALITY GATE: FAIL", log)

    def test_empty_or_partial_observations_are_fatal_even_without_thresholds(self):
        for output in (batch(DF), batch(DF) * 2, batch(DF, NS), batch(DF, "ALL_DFLASH2_IDS:\n"),
                       batch(DF, DF, DF), batch(DF, "[DFLASH2] 3 tokens\n" + DF)):
            with self.subTest(output=output):
                self.assertNotEqual(self.measure([output])[0], 0)
        self.assertNotEqual(self.measure([""], suite="humaneval")[0], 0)
        self.gsm.pop()
        self.assertNotEqual(self.measure([])[0], 0)

    def test_empty_configs_invalid_or_missing_thresholds_fail_before_measurement(self):
        for configs in (" , ", "REF,REF", "UNKNOWN"):
            self.assertEqual(self.measure([], configs=configs)[0], 2)
        for args in (("--require-gate",), ("--min-gsm-correct", "0"), ("--min-gsm-correct", "3"),
                     ("--gsm-limit", "0"), ("--min-he-passed", "1")):
            self.assertEqual(self.measure([], *args)[0], 2)
        self.assertEqual(self.measure([], "--min-he-passed", "1", suite="all")[0], 2)
