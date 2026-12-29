"""Check the command-line interface using the public examples."""

import subprocess
import sys
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


class CommandLineTests(unittest.TestCase):
    def run_cli(self, *args):
        return subprocess.run(
            [sys.executable, "-m", "apriori", *args],
            cwd=ROOT, capture_output=True, text=True, timeout=10,
        )

    def test_csv_example(self):
        result = self.run_cli(
            "examples/usage.csv", "--min-support", "0.40", "--min-confidence", "0.90"
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(
            result.stdout.strip(),
            "Memory is High => CPU is High  (support 41.67%, confidence 100.00%)",
        )

    def test_limit_with_all_terms(self):
        result = self.run_cli("db1", "--max-size", "2", "--all-terms")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(len(result.stdout.splitlines()), 6)
        self.assertNotIn("&&", result.stdout)
        self.assertIn("DB is Middle => MIS is High", result.stdout)

    def test_empty_result_is_successful(self):
        result = self.run_cli("db2", "--min-confidence", "0.70")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.strip(), "No rules meet the thresholds.")

    def test_invalid_input_is_a_usage_error(self):
        result = self.run_cli("db2", "--max-size", "1")
        self.assertEqual(result.returncode, 2)
        self.assertIn("at least 2", result.stderr)
        self.assertNotIn("Traceback", result.stderr)
