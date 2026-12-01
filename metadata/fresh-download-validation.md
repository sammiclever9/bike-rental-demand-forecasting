# Fresh-download validation

## Procedure

Downloaded and extracted a fresh repository ZIP.
Created a separate Python 3.13 environment and installed
the recorded dependencies.

Placed the unchanged source hour.csv in data/raw/.
Preserved the published CSVs before running scripts/analysis.py.

Ran scripts/verify_reproduction.py to compare the regenerated
exports with the preserved copies.

## Results

- Validation model comparison: all 8 rows matched.
- Held-out test model comparison: both rows matched.
- Held-out hourly predictions: all 4,306 rows matched.

Record identifiers were compared exactly. Numeric values were
compared with relative and absolute tolerances of 1e-12.

Final confirmation:

> Fresh-download reproduction checks passed.

## Scope

Validation and test results were checked separately.
The fixed model configuration was reproduced without further
selection or tuning using test results.

This confirms reproduction in the tested local environment.
