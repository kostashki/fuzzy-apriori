"""Run the fuzzy Apriori miner from the command line."""

import argparse

from . import mine_file


def main(*, prog=None):
    parser = argparse.ArgumentParser(prog=prog, description="Find fuzzy association rules.")
    parser.add_argument("dataset", help="db1, db2, or a path to a CSV or literal .py dataset")
    parser.add_argument("--min-support", type=float, help="minimum support, e.g. 0.20")
    parser.add_argument("--min-confidence", type=float, help="minimum confidence, e.g. 0.68")
    parser.add_argument(
        "--max-size", type=int,
        help="maximum attributes across both sides of a rule (at least 2)",
    )
    parser.add_argument(
        "--all-terms", action="store_true",
        help="consider every frequent term per attribute instead of only the strongest",
    )
    args = parser.parse_args()
    try:
        rules = mine_file(
            args.dataset,
            min_support=args.min_support,
            min_confidence=args.min_confidence,
            all_terms=args.all_terms,
            max_size=args.max_size,
        )
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    if not rules:
        print("No rules meet the thresholds.")
    for rule in rules:
        print(rule)


if __name__ == "__main__":
    main(prog="python3 -m apriori")
