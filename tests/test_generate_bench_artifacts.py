"""Exercise the saved benchmark logs without writing to the published dataset."""
import io
import json
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

from tools import generate_bench_artifacts as bench


class BenchmarkArtifactsTest(unittest.TestCase):
    def setUp(self):
        path = bench.ROOT / "web/src/data/benchmarks.json"
        self.published = json.loads(path.read_text(encoding="utf-8"))

    def test_preserves_published_rows_order_and_metadata(self):
        ids = {row["id"] for row in self.published["gpus"]}
        historical = {"rtx3070", "rtx4070", "rtx3090_ud_iq4xs", "rtx5090_fp4", "rtx5090_fp6", "m2pro_16gb"}
        self.assertFalse(historical - ids)
        with redirect_stderr(io.StringIO()):
            rebuilt = bench.build_dataset(self.published)
            self.assertEqual(rebuilt, self.published)
            self.assertEqual(bench.build_dataset(rebuilt), rebuilt)

    def test_appends_new_ids_once_and_reports_conflicts(self):
        rows = self.published["gpus"]
        new = next(row for row in rows if row["id"] == "rtx4090")
        base = {**self.published, "gpus": [row for row in rows if row != new]}
        with redirect_stderr(io.StringIO()) as warnings:
            rebuilt = bench.build_dataset(base)
            self.assertEqual(bench.build_dataset(rebuilt), rebuilt)
        self.assertEqual(rebuilt["gpus"][:-1], base["gpus"])
        self.assertEqual(rebuilt["gpus"][-1], {**new, "benchSimilarTo": f"HE-164 {new['hePass1']}"})
        self.assertIn("rtx5090_fp4", warnings.getvalue())

    def test_incomplete_new_record_is_not_published(self):
        row = self.published["gpus"].pop()
        del row["prefill"]
        with patch.object(bench, "collect_records", return_value=[row]):
            with self.assertRaisesRegex(ValueError, "Incomplete"):
                bench.build_dataset(self.published)

    def test_duplicate_published_id_is_an_error(self):
        self.published["gpus"].append(self.published["gpus"][0])
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            bench.build_dataset(self.published)

    def test_unchanged_cli_skips_write_and_prints_actual_scores(self):
        with patch.object(Path, "write_text") as write, redirect_stdout(io.StringIO()) as out, \
                redirect_stderr(io.StringIO()):
            bench.main()
        write.assert_not_called()
        tables = out.getvalue()
        self.assertNotIn("Haiku", tables)
        for row in self.published["gpus"]:
            if row["category"] == "apple_silicon":
                continue
            line = next(line for line in tables.splitlines() if line.startswith(f"| **{row['name']}** |"))
            self.assertTrue(line.endswith(f"| {row['hePass1'] or 'Not measured'} |"), line)
