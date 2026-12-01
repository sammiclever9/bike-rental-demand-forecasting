from pathlib import Path

import pandas as pd

# Locate the preserved and regenerated exports.
project_dir = Path(__file__).resolve().parents[1]
published_dir = project_dir / ".verification" / "published"
results_dir = project_dir / "results"

checks = [
    (
        "Validation model comparison",
        "validation_model_comparison.csv",
        "method",
        8,
    ),
    (
        "Held-out test model comparison",
        "test_model_comparison.csv",
        "method",
        2,
    ),
    (
        "Held-out hourly predictions",
        "test_hourly_predictions.csv",
        "timestamp",
        4306,
    ),
]

for label, filename, key, expected_rows in checks:
    # Read the original and regenerated results.
    published = pd.read_csv(published_dir / filename)
    regenerated = pd.read_csv(results_dir / filename)

    # Check structure and unique record identifiers.
    assert len(published) == expected_rows, filename
    assert len(regenerated) == expected_rows, filename
    assert published.columns.equals(regenerated.columns), filename
    assert published[key].notna().all(), filename
    assert regenerated[key].notna().all(), filename
    assert published[key].is_unique, filename
    assert regenerated[key].is_unique, filename

    # Align records before comparing.
    published = published.sort_values(key).reset_index(drop=True)
    regenerated = regenerated.sort_values(key).reset_index(drop=True)

    pd.testing.assert_series_equal(
        published[key],
        regenerated[key],
        check_exact=True,
    )

    # Allow small floating-point differences.
    pd.testing.assert_frame_equal(
        published,
        regenerated,
        check_exact=False,
        rtol=1e-12,
        atol=1e-12,
    )

    print(f"PASS: {label} — {expected_rows:,} rows match.")

print("\nFresh-download reproduction checks passed.")