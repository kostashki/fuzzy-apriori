"""Fuzzy association rules for quantitative transactions."""

import ast
import csv
from collections import defaultdict
from dataclasses import dataclass
from itertools import combinations, groupby
from math import fsum, isclose, isfinite
from pathlib import Path
from types import SimpleNamespace


Item = tuple[str, str]  # (attribute, linguistic term)
Itemset = tuple[Item, ...]  # always sorted by attribute


def _format_pair(left, right):
    def describe(items):
        return " && ".join(f"{attribute} is {term}" for attribute, term in items)

    return f"{describe(left)} => {describe(right)}"


@dataclass(frozen=True)
class Rule:
    antecedent: Itemset
    consequent: Itemset
    support: float
    confidence: float

    def __str__(self):
        return (
            f"{_format_pair(self.antecedent, self.consequent)}"
            f"  (support {self.support:.2%}, confidence {self.confidence:.2%})"
        )


def _number(value, name):
    try:
        valid = type(value) in (int, float) and isfinite(value)
    except OverflowError:
        valid = False
    if not valid:
        raise ValueError(f"{name} must be a finite number")
    return value


def _fraction(value, name):
    if not 0 <= _number(value, name) <= 1:
        raise ValueError(f"{name} must be between 0 and 1")


def _meets(value, threshold):
    # Keep inclusive thresholds despite rounding, e.g. 3.4 / 10 vs 0.34.
    return value >= threshold or isclose(value, threshold, rel_tol=1e-15)


def _pairs(values, name):
    if not isinstance(values, (tuple, list)):
        raise ValueError(f"{name} must be a sequence of pairs")
    for pair in values:
        if not isinstance(pair, (tuple, list)) or len(pair) != 2:
            raise ValueError(f"Expected a pair in {name}")
        yield pair


def _validate_terms(terms):
    if not isinstance(terms, dict) or not terms:
        raise ValueError("Provide at least one linguistic term")
    for term, points in terms.items():
        if not isinstance(term, str) or not term.strip():
            raise ValueError("Term names must be nonempty strings")
        previous = None
        for x, degree in _pairs(points, term):
            _number(x, f"Coordinate in {term}")
            _fraction(degree, f"Membership in {term}")
            if previous is not None and x <= previous:
                raise ValueError(f"Coordinates in {term} must be strictly increasing")
            previous = x
        if len(points) < 2:
            raise ValueError(f"{term} needs at least two points")


def getMembershipValues(linguisticTerms, x):
    """Interpolate each curve at x, omitting zero memberships."""
    result = {}
    for term, points in linguisticTerms.items():
        for (x0, y0), (x1, y1) in zip(points, points[1:]):
            if not x0 <= x <= x1:
                continue
            if x == x0:
                degree = y0
            elif x == x1:
                degree = y1
            else:
                degree = y0 + (y1 - y0) * ((x - x0) / (x1 - x0))
            if degree > 0:
                result[term] = degree
            break
    return result


def _columns(transactions, terms):
    """Store only positive degrees, indexed by item and transaction ID."""
    columns = defaultdict(dict)
    for tid, row in transactions.items():
        seen = set()
        for attribute, value in _pairs(row, f"transaction {tid}"):
            if not isinstance(attribute, str) or not attribute.strip():
                raise ValueError("Attribute names must be nonempty strings")
            if attribute in seen:
                raise ValueError(f"Repeated attribute {attribute} in transaction {tid}")
            seen.add(attribute)
            _number(value, f"{attribute} in transaction {tid}")
            for term, degree in getMembershipValues(terms, value).items():
                columns[attribute, term][tid] = degree
    return columns


def _candidates(level):
    """Join sorted k-itemsets with a common prefix and prune missing subsets."""
    for _, group in groupby(sorted(level), key=lambda items: items[:-1]):
        for left, right in combinations(group, 2):
            if left[-1][0] == right[-1][0]:
                continue  # never combine two terms of the same attribute
            candidate = left + (right[-1],)
            if all(subset in level for subset in combinations(candidate, len(left))):
                yield candidate, left, right


def _intersect(left, right):
    if len(left) > len(right):
        left, right = right, left
    return {tid: min(degree, right[tid]) for tid, degree in left.items() if tid in right}


def _first_level(columns, linguistic_terms, size, min_support, all_terms):
    totals = {item: fsum(column.values()) for item, column in columns.items()}
    level = {}
    counts = {}
    for attribute in sorted({item[0] for item in columns}):
        items = [(attribute, t) for t in linguistic_terms if (attribute, t) in columns]
        if not all_terms:
            # max breaks ties in the order the terms were defined.
            items = [max(items, key=totals.get)]
        for item in items:
            if _meets(totals[item] / size, min_support):
                level[(item,)] = columns[item]
                counts[(item,)] = totals[item]
    return level, counts


def _split_rules(items, counts, support, min_confidence):
    for length in range(1, len(items)):
        for antecedent in combinations(items, length):
            confidence = counts[items] / counts[antecedent]
            if _meets(confidence, min_confidence):
                consequent = tuple(item for item in items if item not in antecedent)
                yield Rule(antecedent, consequent, support, confidence)


def mine_rules(
    transactions, linguistic_terms, min_support, min_confidence, *,
    all_terms=False, max_size=None,
):
    """Return scored rules, optionally limiting the total attributes on both sides."""
    _fraction(min_support, "Minimum support")
    _fraction(min_confidence, "Minimum confidence")
    if max_size is not None and (type(max_size) is not int or max_size < 2):
        raise ValueError("Maximum rule size must be an integer of at least 2")
    _validate_terms(linguistic_terms)
    if not isinstance(transactions, dict):
        raise ValueError("Transactions must be a dictionary")
    if not transactions:
        return []

    row_count = len(transactions)
    level, counts = _first_level(
        _columns(transactions, linguistic_terms), linguistic_terms, row_count, min_support, all_terms
    )
    rules = []
    level_size = 1
    while level and (max_size is None or level_size < max_size):
        following = {}
        for candidate, left, right in _candidates(level):
            column = _intersect(level[left], level[right])
            count = fsum(column.values())
            support = count / row_count
            if count == 0 or not _meets(support, min_support):
                continue
            following[candidate] = column
            counts[candidate] = count
            rules.extend(_split_rules(candidate, counts, support, min_confidence))
        level = following
        level_size += 1
    return rules


def _csv_row(names, cells, line):
    if len(cells) != len(names):
        raise ValueError(f"Expected {len(names)} columns on line {line}")
    values = []
    for name, cell in zip(names, cells):
        if not cell.strip():
            continue
        try:
            values.append((name, float(cell)))
        except ValueError as exc:
            raise ValueError(f"Expected a number for {name} on line {line}") from exc
    return values


def _read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream, strict=True)
        try:
            names = [name.strip() for name in next(reader, [])]
            if not names or not all(names) or len(set(names)) != len(names):
                raise ValueError("CSV needs a header with distinct, nonempty names")
            return {
                reader.line_num: _csv_row(names, row, reader.line_num)
                for row in reader if row
            }
        except csv.Error as exc:
            raise ValueError(f"Invalid CSV on line {reader.line_num}: {exc}") from exc


def load_db(database):
    """Load a numeric CSV or four literal assignments without importing a file."""
    path = Path(database)
    if path.suffix.lower() == ".csv":
        db = load_db("db2")
        db.transactions = _read_csv(path)
        return db
    if str(database) in ("db1", "db2", "apriori.db1", "apriori.db2"):
        sample = str(database).removeprefix("apriori.")
        path = Path(__file__).with_name(f"{sample}.py")
    fields = {"transactions", "linguisticTerms", "minFuzzySupport", "minFuzzyConfidence"}
    values = {}
    try:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    except SyntaxError as exc:
        raise ValueError(f"{path}, line {exc.lineno}: {exc.msg}") from exc
    for node in tree.body:
        if not (
            isinstance(node, ast.Assign)
            and len(node.targets) == 1
            and isinstance(node.targets[0], ast.Name)
        ):
            raise ValueError(f"Only literal assignments are allowed on line {node.lineno}")
        name = node.targets[0].id
        if name not in fields or name in values:
            raise ValueError(f"Unexpected or repeated field {name}")
        try:
            values[name] = ast.literal_eval(node.value)
        except (ValueError, TypeError) as exc:
            raise ValueError(f"{name} must be a literal value") from exc
        if isinstance(node.value, ast.Dict) and len(values[name]) != len(node.value.keys):
            raise ValueError(f"Duplicate key in {name}")
    missing = fields - values.keys()
    if missing:
        raise ValueError(f"Missing fields: {', '.join(sorted(missing))}")
    return SimpleNamespace(**values)


loadDb = load_db  # Keep the original API available to existing scripts.


def mine_file(
    database, *, min_support=None, min_confidence=None, all_terms=False, max_size=None
):
    """Mine an example name or file path, optionally overriding its thresholds."""
    db = load_db(database)
    return mine_rules(
        db.transactions, db.linguisticTerms,
        db.minFuzzySupport if min_support is None else min_support,
        db.minFuzzyConfidence if min_confidence is None else min_confidence,
        all_terms=all_terms,
        max_size=max_size,
    )


def apriori(database):
    """Return the original list of unscored [antecedent, consequent] pairs."""
    return [[list(rule.antecedent), list(rule.consequent)] for rule in mine_file(database)]


def rulesToStr(rules):
    """Format the pairs returned by apriori()."""
    return "".join(_format_pair(left, right) + "\n" for left, right in rules)
