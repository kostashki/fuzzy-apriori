"""Regression tests for the original examples and the fuzzy mining semantics."""

import unittest
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

from apriori import loadDb, mine_file, mine_rules
from apriori.apriori import apriori, getMembershipValues, rulesToStr


HIGH = {"High": [(0, 0), (1, 1)]}


class ExampleTests(unittest.TestCase):
    def test_db2_rules_and_scores(self):
        expected = [
            ("DB", "High", "DS", "Middle", 139 / 600, 139 / 200),
            ("DS", "Middle", "OOP", "High", 4 / 15, 16 / 23),
            ("OOP", "High", "DS", "Middle", 4 / 15, 16 / 23),
        ]
        rules = mine_file("db2")
        self.assertEqual(len(rules), len(expected))
        for rule, (a, x, b, y, support, confidence) in zip(rules, expected):
            self.assertEqual(rule.antecedent, ((a, x),))
            self.assertEqual(rule.consequent, ((b, y),))
            self.assertAlmostEqual(rule.support, support)
            self.assertAlmostEqual(rule.confidence, confidence)
        self.assertEqual(mine_file("db2", min_confidence=0.70), [])

    def test_original_db1_rules(self):
        self.assertEqual(set(rulesToStr(apriori("db1")).splitlines()), {
            "DB is High => DS is Middle",
            "DS is Middle => DB is High",
            "OOP is High => DB is High",
            "DS is Middle => OOP is High",
            "OOP is High => DS is Middle",
            "DB is High && DS is Middle => OOP is High",
            "DB is High && OOP is High => DS is Middle",
            "DS is Middle && OOP is High => DB is High",
        })

    def test_inclusive_support_despite_float_rounding(self):
        self.assertEqual(len(mine_file("db1", min_support=0.34)), 2)
        self.assertEqual(mine_file("db1", min_support=0.34001), [])

    def test_db2_leave_one_out_results(self):
        db = loadDb("db2")
        occurrences = Counter()
        for omitted in db.transactions:
            rows = {k: row for k, row in db.transactions.items() if k != omitted}
            rules = mine_rules(rows, db.linguisticTerms, db.minFuzzySupport, db.minFuzzyConfidence)
            occurrences.update((rule.antecedent, rule.consequent) for rule in rules)
        self.assertEqual(
            [occurrences[r.antecedent, r.consequent] for r in mine_file("db2")],
            [8, 6, 8],
        )

    def test_extra_db1_rule_when_all_terms_are_allowed(self):
        default = mine_file("db1")
        expanded = mine_file("db1", all_terms=True)
        self.assertEqual((len(default), len(expanded)), (8, 9))
        extra, = set(expanded) - set(default)
        self.assertEqual(extra.antecedent, (("DB", "Middle"),))
        self.assertEqual(extra.consequent, (("MIS", "High"),))
        self.assertAlmostEqual(extra.support, 5 / 24)
        self.assertEqual(extra.confidence, 1)


class MiningTests(unittest.TestCase):
    def test_curves_overlap_and_stop_at_endpoints(self):
        terms = loadDb("db2").linguisticTerms
        self.assertEqual(getMembershipValues(terms, 0), {"Low": 1})
        self.assertEqual(getMembershipValues(terms, 100), {"High": 1})
        self.assertEqual(getMembershipValues(terms, 101), {})
        self.assertEqual(getMembershipValues(terms, 65), {"Low": 0.4, "Middle": 0.2})
        self.assertEqual(getMembershipValues(terms, 73), {"Middle": 1})

    def test_minimum_and_missing_values(self):
        rows = {1: [("A", 0.5), ("B", 0.75)], 2: [("A", 0.5)]}
        rules = mine_rules(rows, HIGH, 0.25, 0.5)
        self.assertEqual([rule.support for rule in rules], [0.25, 0.25])
        self.assertEqual([rule.confidence for rule in rules], [0.5, 2 / 3])

    def test_dense_four_attribute_case_has_no_duplicates(self):
        rows = {1: [(name, 1) for name in "ABCD"]}
        rules = mine_rules(rows, HIGH, 1, 1)
        # Each attribute is absent, on the left, or on the right. Both sides must be nonempty.
        self.assertEqual(len(rules), 3**4 - 2 * 2**4 + 1)
        self.assertEqual(len({(r.antecedent, r.consequent) for r in rules}), 50)

    def test_size_limit_includes_both_sides(self):
        rows = {1: [(name, 1) for name in "ABCD"]}
        all_rules = mine_rules(rows, HIGH, 1, 1)
        for size in (2, 3, 4):
            limited = mine_rules(rows, HIGH, 1, 1, max_size=size)
            self.assertEqual(limited, [
                rule for rule in all_rules
                if len(rule.antecedent) + len(rule.consequent) <= size
            ])
        for bad_size in (1, 2.5, True):
            with self.assertRaisesRegex(ValueError, "Maximum rule size"):
                mine_rules(rows, HIGH, 1, 1, max_size=bad_size)

    def test_no_rules_for_empty_disjoint_or_zero_memberships(self):
        for rows in [{}, {1: [("A", 1)]}, {1: [("A", 1)], 2: [("B", 1)]},
                     {1: [("A", 0), ("B", 0)]}]:
            self.assertEqual(mine_rules(rows, HIGH, 0, 0), [])

    def test_ties_use_term_order_and_never_repeat_an_attribute(self):
        terms = {"Z": [(0, 1), (1, 0)], **HIGH}
        rows = {1: [("B", 0.5), ("A", 0.5)]}
        rules = mine_rules(rows, terms, 0.5, 1)
        self.assertEqual([r.antecedent for r in rules], [(("A", "Z"),), (("B", "Z"),)])
        expanded = mine_rules(rows, terms, 0.5, 1, all_terms=True)
        self.assertEqual(len(expanded), 8)
        for rule in expanded:
            self.assertNotEqual(rule.antecedent[0][0], rule.consequent[0][0])

    def test_input_validation(self):
        for points in [[(0, 0)], [(0, 1), (0, 0)], [(0, 0), (1, 2)]]:
            with self.assertRaises(ValueError):
                mine_rules({}, {"Bad": points}, 0, 0)
        for threshold in [-1, 20, float("nan")]:
            with self.assertRaises(ValueError):
                mine_rules({}, HIGH, threshold, 0)
        with self.assertRaisesRegex(ValueError, "Repeated attribute"):
            mine_rules({1: [("A", 1), ("A", 0)]}, HIGH, 0, 0)


class FileTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name)

    def test_csv_blank_cell_is_missing_and_zero_is_a_score(self):
        path = self.path / "scores.csv"
        path.write_text("A,B\n0,0\n,0\n", encoding="utf-8")
        rule, = mine_file(path)
        self.assertEqual(rule.antecedent, (("A", "Low"),))
        self.assertEqual((rule.support, rule.confidence), (0.5, 1))

    def test_malformed_csv(self):
        path = self.path / "bad.csv"
        for text in ["A,A\n1,2", "A,B\n1", "A,B\n1,word", "A,B\n1,inf"]:
            path.write_text(text, encoding="utf-8")
            with self.assertRaises(ValueError):
                mine_file(path)

    def test_load_exact_path_and_reread_edits(self):
        path = self.path / "db2.py"
        source = Path(__file__).resolve().parents[1] / "apriori" / "db1.py"
        path.write_text(source.read_text(encoding="utf-8"), encoding="utf-8")
        self.assertEqual(mine_file(path), mine_file("db1"))
        path.write_text(source.read_text(encoding="utf-8").replace("0.68", "1.0"), encoding="utf-8")
        self.assertEqual(mine_file(path), [])

    def test_python_input_is_parsed_as_data(self):
        path = self.path / "computed.py"
        path.write_text("transactions = dict()\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "literal"):
            mine_file(path)
        path.write_text("import sys\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "literal"):
            mine_file(path)

    def test_repeated_row_ids_do_not_silently_discard_data(self):
        path = self.path / "repeated.py"
        path.write_text("transactions = {1: [], 1: []}\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "Duplicate key"):
            mine_file(path)


if __name__ == "__main__":
    unittest.main()
