# Fuzzy Apriori

Mine fuzzy association rules from numeric CSV files or Python data. A value
can belong to several labels at once. For example, a score of 65 has membership
0.4 in `Low` and 0.2 in `Middle` with the example curves. This lets a value near
a boundary contribute gradually to a rule.

I originally implemented the fuzzy Apriori algorithm for a course in my
master's degree program. You can use this project to explore small numeric
datasets and see how label definitions and thresholds affect the rules you find.

## Run the example

Run the following command from the project root with Python 3.9 or later.
The command line and tests use only the standard library. No installation
is needed to try the examples.

```sh
python3 -m apriori db2
```

```text
DB is High => DS is Middle  (support 23.17%, confidence 69.50%)
DS is Middle => OOP is High  (support 26.67%, confidence 69.57%)
OOP is High => DS is Middle  (support 26.67%, confidence 69.57%)
```

The first rule associates high database scores with middle-range data
structures scores. **Support** measures how strongly both conditions occur
together across all rows. **Confidence** measures how much of the left side's
total membership also satisfies the right side. Neither score establishes
causation or predicts an individual's outcome.

Run `python3 -m apriori --help` for all command-line options.

To make the command available from other directories, install the project
in a virtual environment. From the project root, run these commands with
the environment activated.

```sh
python3 -m pip install .
fuzzy-apriori db2
```

For a desktop view, run `python3 -m apriori.gui` and choose **File → Open**.
Select `apriori/db2.py` or a CSV file. The viewer needs Tkinter and a graphical
display. It uses the dataset's default thresholds and term selection.

## Compare the two datasets

[db1.py](apriori/db1.py) and [db2.py](apriori/db2.py) each contain ten rows of
scores from 0 to 100. Only the database scores differ. The other columns are
statistics (`ST`), object-oriented programming (`OOP`), data structures (`DS`)
and management information systems (`MIS`).

| Experiment | Command | Rules |
| --- | --- | ---: |
| Reproduce the original worked example | `python3 -m apriori db2` | 3 |
| Raise minimum confidence from 68% to 70% | `python3 -m apriori db2 --min-confidence 0.70` | 0 |
| Change the database scores | `python3 -m apriori db1` | 8 |
| Restrict the search to pairs | `python3 -m apriori db1 --max-size 2` | 5 |
| Keep every frequent label | `python3 -m apriori db1 --all-terms` | 9 |

By default, the miner keeps the label with the largest **sum of memberships
across the entire dataset** for each attribute. Ties go to the first label
defined. In `db1`, `High` wins for `DB`. With `--all-terms`, `Middle` also
passes the support threshold, revealing one more rule.

```text
DB is Middle => MIS is High  (support 20.83%, confidence 100.00%)
```

Here, 100% confidence means that wherever `DB is Middle` has positive membership,
`MIS is High` has at least that much membership. The joint support is only
20.83%. With ten rows, treat the rule as a hypothesis to check on fresh data.

**How stable are the three original rules?** Removing one row at a time from
`db2` and mining the remaining nine rows with the default settings gives ten
runs. In the order shown above, the rules reappear in 8, 6 and 8 runs. Even
the two directions of the same association respond differently to a missing
observation.

## Try your own data

The included [usage.csv](examples/usage.csv) records three observations of
CPU and memory usage in percent.

```csv
CPU,Memory
90,95
84,81
50,58
```

```sh
python3 -m apriori examples/usage.csv --min-support 0.40 --min-confidence 0.90
```

```text
Memory is High => CPU is High  (support 41.67%, confidence 100.00%)
```

- Use a UTF-8 CSV with a header of unique attribute names. Omit IDs and timestamps.
- Each cell must be a finite number or blank. A missing value contributes zero
  membership to conditions on that attribute. A numeric zero is a measured value.
- CSV files use the curves and defaults in `db2.py`. The thresholds are inclusive
  fractions from 0 to 1. The defaults are 0.20 support and 0.68 confidence.
- The same curves apply to every column. Rescale measurements with different
  units before combining them. Values outside all curves contribute nothing.
- For wide tables, start with `--max-size 2`. This limits the total number of
  conditions across both sides of each rule and skips larger combinations.

Keep local inputs under `.private/` when working in a Git checkout. Git ignores
that folder and CSV files other than the included example. Share only data
you have reviewed.

### Customize the membership curves

Copy `apriori/db2.py` to a new file, edit its four assignments and pass the path
to the command line or viewer. The loader reads literal data only. Imports,
function calls and computed assignments are rejected.

| Field | Meaning |
| --- | --- |
| `transactions` | Dictionary mapping each row ID to a list of `(attribute, value)` pairs, once per attribute |
| `linguisticTerms` | Dictionary mapping each label to at least two `(value, membership)` points |
| `minFuzzySupport` | Smallest joint support to keep |
| `minFuzzyConfidence` | Smallest confidence to keep for each direction |

Point values must increase strictly and memberships must be between 0 and 1.
The miner interpolates linearly between points and assigns zero outside the
curve's endpoints. Memberships across labels need not sum to one.

For an existing CSV, you can supply curves directly in Python.

```python
from apriori import load_db, mine_rules

rows = load_db("examples/usage.csv").transactions
terms = {"Busy": [(0, 0), (50, 0), (90, 1), (100, 1)]}
for rule in mine_rules(rows, terms, min_support=0.4, min_confidence=0.9):
    print(rule.antecedent, rule.consequent, rule.support, rule.confidence)
```

Use `mine_file("db2")` from the `apriori` package to get the scored rules with
the file's settings. Both `mine_file` and `mine_rules` accept `max_size=2` for
pairs and `all_terms=True` to consider all frequent labels. They return a list
of `Rule` objects, or an empty list when no rules qualify.

The original `apriori()` and `rulesToStr()` functions remain available from
`apriori.apriori` for unscored output. Use a file path for custom datasets.
Invalid input raises `ValueError` and file access errors raise `OSError`.

## How the calculation works

1. Convert each measurement into membership degrees. Keep the strongest label
   per attribute by default, or every frequent label with `--all-terms`.
2. For a set of conditions, take the **minimum** membership in each row. Sum
   those minima to obtain its fuzzy count. Divide the count by the total
   number of rows to obtain support.
3. Join frequent sets one attribute at a time. Skip a candidate if any of its
   immediate subsets is infrequent. Adding conditions can only decrease or
   preserve the row minimum. A candidate never repeats an attribute.
4. Split each frequent set into every possible nonempty left and right side.
   For `A => B`, divide the joint count by the count of `A` to obtain confidence.
   Only positive-count sets participate, even at zero minimum support.

For the first `db2` rule, the joint count is about 2.3167 and the count of
`DB is High` is about 3.3333. Dividing 2.3167 by 10 gives 23.17% support.
Dividing 2.3167 by 3.3333 gives approximately 69.50% confidence.

The [implementation](apriori/apriori.py) stores positive memberships by row ID
and intersects matching rows when extending a set. The number of possible
rules still grows exponentially with the number of attributes. Start with a
few related columns and check whether results persist as thresholds change.

## Tests and background

```sh
python3 -m unittest discover -s tests -v
```

The tests cover the original rules, fuzzy scores, threshold boundaries,
duplicate prevention, overlapping labels, missing data, file validation
and command-line examples. The [GitHub Actions workflow](.github/workflows/tests.yml)
also installs the package and runs it from outside the source directory.

The candidate generation follows the join and prune steps in
[Fast Algorithms for Mining Association Rules](https://www.vldb.org/conf/1994/P487.PDF#page=3).
The default one-label selection follows the approach described in
[A fuzzy AprioriTid mining algorithm with reduced computational time](https://doi.org/10.1016/j.asoc.2004.03.009).

## License

Fuzzy Apriori is available under the [MIT License](LICENSE).
