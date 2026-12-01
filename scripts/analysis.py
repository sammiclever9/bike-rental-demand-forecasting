"""Audit hourly data, compare validation models, and reproduce frozen test results."""

from pathlib import Path

import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.base import clone
from sklearn.ensemble import RandomForestRegressor

# 1. Load and audit the source data.
project_dir = Path(__file__).resolve().parents[1]
input_file = project_dir / "data" / "raw" / "hour.csv"

# Check that the input exists.
if not input_file.is_file():
    raise FileNotFoundError(f"Missing input file: {input_file}")

# Load the raw data without changing it.
bike = pd.read_csv(input_file)

# Show the number of rows and columns.
print("\nDataset dimensions")
print(f"Rows: {bike.shape[0]:,}")
print(f"Columns: {bike.shape[1]}")

# Display the column names.
print("\nColumn names")
print(bike.columns.tolist())

required_columns = {
    "instant", "dteday", "season", "yr", "mnth", "hr", "holiday",
    "weekday", "workingday", "weathersit", "temp", "atemp", "hum",
    "windspeed", "casual", "registered", "cnt",
}
assert set(bike.columns) == required_columns, "Unexpected source columns."
assert len(bike) == 17379, "Unexpected source row count."

# Preview selected fields.
print("\nFirst five records")
print(
    bike[
        ["instant", "dteday", "hr", "casual", "registered", "cnt"]
    ].head().to_string(index=False)
)

# Inspect the imported data types.
print("\nData types")
print(bike.dtypes)

print("\nHourly data loaded successfully.")

# Count missing values in every column.
print("\nMissing values by column")
print(bike.isna().sum())

# Count blank or whitespace-only text.
text_columns = bike.select_dtypes(include=["object", "string"]).columns
blank_counts = bike[text_columns].apply(
    lambda column: column.str.strip().eq("").sum()
)

print("\nBlank text values")
print(blank_counts)

# Check that rental counts are valid whole numbers.
count_columns = ["casual", "registered", "cnt"]
counts = bike[count_columns]

count_audit = pd.DataFrame({
    "missing": counts.isna().sum(),
    "negative": counts.lt(0).sum(),
    "fractional": counts.mod(1).ne(0).where(counts.notna(), False).sum(),
})

print("\nRental-count audit")
print(count_audit)

# Stop if source completeness or count checks fail.
assert not bike.isna().any().any(), "Missing source values."
assert blank_counts.eq(0).all(), "Blank source values."
assert count_audit.eq(0).all().all(), "Invalid rental counts."
assert not counts.isin([float("inf"), float("-inf")]).any().any()

# Check that the components equal total rentals.
mismatch = bike["casual"] + bike["registered"] != bike["cnt"]

print("\nRental-total mismatches")
print(int(mismatch.sum()))
assert not mismatch.any(), "Rental components do not equal the total."

# Show any inconsistent rental totals.
print("\nRecords needing count review")
print(
    bike.loc[
        mismatch,
        ["instant", "dteday", "hr", "casual", "registered", "cnt"]
    ].head(10).to_string(index=False)
)

# Validate dates and hour codes.
dates = pd.to_datetime(
    bike["dteday"],
    format="%Y-%m-%d",
    errors="coerce"
)

valid_hours = (
    bike["hr"].notna()
    & bike["hr"].between(0, 23)
    & bike["hr"].mod(1).eq(0)
)

print("\nDate and hour audit")
print(pd.Series({
    "invalid_dates": int(dates.isna().sum()),
    "invalid_hours": int((~valid_hours).sum()),
}))

# Stop before constructing invalid timestamps.
if dates.isna().any() or not valid_hours.all():
    raise ValueError("Review invalid dates or hours before continuing.")

# Combine the date and hour.
timestamps = dates + pd.to_timedelta(bike["hr"], unit="h")

print("\nRecorded date range")
print(f"First hour: {timestamps.min()}")
print(f"Last hour:  {timestamps.max()}")

# Count extra rows with repeated identifiers or hours.
print("\nDuplicate audit")
print(pd.Series({
    "extra_duplicate_ids": int(bike["instant"].duplicated().sum()),
    "extra_duplicate_hours": int(timestamps.duplicated().sum()),
    "chronological_order": timestamps.is_monotonic_increasing,
}))

# Inspect all rows belonging to repeated hours.
repeated_hours = timestamps.duplicated(keep=False)
assert not bike["instant"].duplicated().any(), "Repeated record IDs."
assert not repeated_hours.any(), "Repeated hourly timestamps."
assert timestamps.is_monotonic_increasing, "Source hours are out of order."

print("\nRepeated-hour records")
print(
    bike.loc[
        repeated_hours,
        ["instant", "dteday", "hr", "cnt"]
    ].head(10).to_string(index=False)
)

# Compare recorded hours with a continuous hourly timeline.
expected_hours = pd.date_range(
    start=timestamps.min(),
    end=timestamps.max(),
    freq="h"
)

recorded_hours = pd.DatetimeIndex(timestamps).unique()
missing_hours = expected_hours.difference(recorded_hours)

print("\nHourly coverage")
print(pd.Series({
    "expected_hours_between_endpoints": len(expected_hours),
    "unique_recorded_hours": len(recorded_hours),
    "unrecorded_hours": len(missing_hours),
}))

# Preview hours absent from the file.
print("\nFirst ten unrecorded hours")
print(missing_hours[:10])

# 2. Inspect gaps and build the complete timeline.
gap_details = pd.DataFrame({"timestamp": missing_hours})
gap_details["year"] = gap_details["timestamp"].dt.year
gap_details["month"] = gap_details["timestamp"].dt.strftime("%Y-%m")
gap_details["hour"] = gap_details["timestamp"].dt.hour

# Count gaps by year.
print("\nUnrecorded hours by year")
print(gap_details.groupby("year").size())

# Show every hour of the day, including zero gap counts.
gaps_by_hour = (
    gap_details.groupby("hour")
    .size()
    .reindex(range(24), fill_value=0)
)

print("\nUnrecorded hours by hour of day")
print(gaps_by_hour)

# Count gaps by calendar month.
print("\nUnrecorded hours by month")
print(gap_details.groupby("month").size())

# Identify consecutive stretches of unrecorded hours.
new_gap_block = (
    gap_details["timestamp"].diff() != pd.Timedelta(hours=1)
)
gap_details["gap_block"] = new_gap_block.cumsum()

gap_blocks = (
    gap_details.groupby("gap_block")
    .agg(
        first_missing=("timestamp", "min"),
        last_missing=("timestamp", "max"),
        hours_missing=("timestamp", "size"),
    )
    .reset_index(drop=True)
)

print("\nTen longest gaps")
print(
    gap_blocks.sort_values(
        ["hours_missing", "first_missing"],
        ascending=[False, True],
    ).head(10).to_string(index=False)
)

# Reconcile the gap counts.
assert gaps_by_hour.sum() == len(missing_hours)
assert gap_blocks["hours_missing"].sum() == len(missing_hours)

print("\nGap summaries reconcile with the hourly coverage audit.")

# Build a working copy with an hourly index.
bike_hourly = bike.copy()
bike_hourly["timestamp"] = timestamps

bike_hourly = (
    bike_hourly
    .set_index("timestamp")
    .reindex(expected_hours)
)

bike_hourly.index.name = "timestamp"

# Mark whether each hour appeared in the source.
bike_hourly["source_row_present"] = bike_hourly.index.isin(
    recorded_hours
)

# Reconcile recorded and unrecorded hours.
timeline_checks = pd.Series({
    "timeline_rows": len(bike_hourly),
    "recorded_hours": int(bike_hourly["source_row_present"].sum()),
    "unrecorded_hours": int(
        (~bike_hourly["source_row_present"]).sum()
    ),
    "unknown_rental_counts": int(bike_hourly["cnt"].isna().sum()),
})

print("\nComplete hourly timeline")
print(timeline_checks)

# Confirm that reindexing preserved the recorded counts.
original_counts = pd.Series(
    bike["cnt"].to_numpy(),
    index=pd.DatetimeIndex(timestamps, name="timestamp"),
    name="cnt",
)

pd.testing.assert_series_equal(
    bike_hourly.loc[original_counts.index, "cnt"],
    original_counts,
    check_dtype=False,
    check_freq=False,
)

# Verify that absent hours still have unknown outcomes.
assert len(bike_hourly) == len(expected_hours)
assert bike_hourly["cnt"].isna().sum() == len(missing_hours)

print("\nTimeline checks passed. Recorded rental counts are unchanged.")

# Audit calendar codes on recorded rows only.
calendar_checks = pd.Series({
    "year_mismatch": int(
        bike["yr"].ne(dates.dt.year - 2011).sum()
    ),
    "month_mismatch": int(
        bike["mnth"].ne(dates.dt.month).sum()
    ),
    "unexpected_season": int(
        (~bike["season"].isin([1, 2, 3, 4])).sum()
    ),
    "unexpected_weekday": int(
        (~bike["weekday"].isin(range(7))).sum()
    ),
    "unexpected_holiday": int(
        (~bike["holiday"].isin([0, 1])).sum()
    ),
    "unexpected_workingday": int(
        (~bike["workingday"].isin([0, 1])).sum()
    ),
})

print("\nCalendar-code audit")
print(calendar_checks)
assert calendar_checks.eq(0).all(), "Calendar-code audit failed."

# Compare weekday codes with named calendar days.
weekday_reference = pd.DataFrame({
    "weekday_code": bike["weekday"],
    "day_name": dates.dt.day_name(),
})

day_order = [
    "Sunday", "Monday", "Tuesday", "Wednesday",
    "Thursday", "Friday", "Saturday",
]

weekday_table = pd.crosstab(
    weekday_reference["weekday_code"],
    weekday_reference["day_name"],
).reindex(columns=day_order, fill_value=0)

print("\nWeekday-code mapping")
print(weekday_table)

# Check working-day flags against dates and holiday flags.
expected_workingday = (
    dates.dt.day_of_week.lt(5)
    & bike["holiday"].eq(0)
).astype(int)

workingday_mismatch = bike["workingday"].ne(
    expected_workingday
)

print("\nWorking-day mismatches")
print(int(workingday_mismatch.sum()))
assert not workingday_mismatch.any(), "Working-day flags are inconsistent."

# Show any inconsistent working-day records.
print("\nWorking-day records needing review")
print(
    bike.loc[
        workingday_mismatch,
        ["instant", "dteday", "hr", "holiday", "workingday"]
    ].head(10).to_string(index=False)
)

# 3. Define chronological partitions and past-hour features.
bike_hourly["partition"] = "test"

bike_hourly.loc[
    bike_hourly.index < pd.Timestamp("2012-07-01"),
    "partition",
] = "validation"

bike_hourly.loc[
    bike_hourly.index < pd.Timestamp("2012-01-01"),
    "partition",
] = "train"

# Count hourly slots and observed outcomes separately.
partition_summary = (
    bike_hourly.groupby("partition")
    .agg(
        hourly_slots=("source_row_present", "size"),
        observed_targets=("cnt", "count"),
    )
    .reindex(["train", "validation", "test"])
)

partition_summary["unknown_targets"] = (
    partition_summary["hourly_slots"]
    - partition_summary["observed_targets"]
)

print("\nChronological partition summary")
print(partition_summary)

# Reconcile partitions with the complete timeline.
assert partition_summary["hourly_slots"].sum() == 17544
assert partition_summary["observed_targets"].sum() == 17379
assert partition_summary["unknown_targets"].sum() == 165

print("\nPartition counts reconcile with the timeline audit.")

# Add calendar features known before the target hour.
bike_hourly["target_hour"] = bike_hourly.index.hour
bike_hourly["target_weekday"] = bike_hourly.index.day_of_week
bike_hourly["target_month"] = bike_hourly.index.month

# Create features from earlier completed hours.
lag_hours = {
    "rentals_lag_1h": 1,
    "rentals_lag_24h": 24,
    "rentals_lag_168h": 168,
}

for feature, hours in lag_hours.items():
    bike_hourly[feature] = bike_hourly["cnt"].shift(hours)

# Verify each lag against its exact source timestamp.
for feature, hours in lag_hours.items():
    source_times = (
        bike_hourly.index - pd.Timedelta(hours=hours)
    )

    expected_values = bike_hourly["cnt"].reindex(source_times)
    expected_values.index = bike_hourly.index

    pd.testing.assert_series_equal(
        bike_hourly[feature],
        expected_values,
        check_names=False,
        check_freq=False,
    )

    assert (source_times < bike_hourly.index).all()

print("\nLag timing checks passed.")

# Count rows with all three history features available.
lag_columns = list(lag_hours)
bike_hourly["history_available"] = (
    bike_hourly[lag_columns].notna().all(axis=1)
)

bike_hourly["target_and_history_available"] = (
    bike_hourly["cnt"].notna()
    & bike_hourly["history_available"]
)

feature_availability = (
    bike_hourly.groupby("partition")
    .agg(
        hourly_slots=("source_row_present", "size"),
        complete_history=("history_available", "sum"),
        target_and_history=(
            "target_and_history_available", "sum"
        ),
    )
    .reindex(["train", "validation", "test"])
)

print("\nFeature availability by partition")
print(feature_availability)

# Preview the target and its past-hour features.
print("\nFirst five rows with complete history")
print(
    bike_hourly.loc[
        bike_hourly["target_and_history_available"],
        ["cnt"] + lag_columns + ["partition"],
    ].head().to_string()
)

# 4. Compare baselines and candidate models on validation data.
validation_rows = bike_hourly.loc[
    bike_hourly["partition"].eq("validation")
    & bike_hourly["target_and_history_available"]
].copy()

assert len(validation_rows) == 4328

# Compare three simple forecasting rules.
baseline_features = {
    "Previous hour": "rentals_lag_1h",
    "Previous day": "rentals_lag_24h",
    "Previous week": "rentals_lag_168h",
}

baseline_records = []

for name, feature in baseline_features.items():
    errors = validation_rows[feature] - validation_rows["cnt"]

    baseline_records.append({
        "baseline": name,
        "validation_hours": len(validation_rows),
        "mae": errors.abs().mean(),
        "rmse": (errors.pow(2).mean()) ** 0.5,
        "bias": errors.mean(),
    })

baseline_results = pd.DataFrame(baseline_records)

# Rank methods using mean absolute error.
baseline_results = baseline_results.sort_values(
    ["mae", "baseline"]
).reset_index(drop=True)

print("\nValidation baseline results")
print(
    baseline_results.round(2).to_string(index=False)
)

# Report validation coverage explicitly.
observed_validation = int(
    partition_summary.loc["validation", "observed_targets"]
)

print("\nValidation evaluation coverage")
print(
    f"{len(validation_rows):,} of "
    f"{observed_validation:,} observed validation hours"
)

print("\nBaseline comparison completed. Test errors were not evaluated.")

# Select training hours with complete targets and history.
training_rows = bike_hourly.loc[
    bike_hourly["partition"].eq("train")
    & bike_hourly["target_and_history_available"]
].copy()

assert len(training_rows) == 8263
assert training_rows.index.max() < validation_rows.index.min()

# Start with the three verified lag features.
regression_features = list(lag_hours)

X_train = training_rows[regression_features]
y_train = training_rows["cnt"]

X_validation = validation_rows[regression_features]
y_validation = validation_rows["cnt"]

# Fit using training data only.
lag_regression = LinearRegression()
lag_regression.fit(X_train, y_train)

# Predict the same hours used for the baselines.
validation_predictions = lag_regression.predict(X_validation)

# Check predictions and count negative values.
prediction_series = pd.Series(
    validation_predictions,
    index=validation_rows.index,
)

assert prediction_series.notna().all()

print("\nNegative regression predictions")
print(int(prediction_series.lt(0).sum()))

# Evaluate raw predictions without clipping.
regression_errors = prediction_series - y_validation

regression_result = pd.DataFrame([{
    "baseline": "Lag regression",
    "validation_hours": len(validation_rows),
    "mae": regression_errors.abs().mean(),
    "rmse": regression_errors.pow(2).mean() ** 0.5,
    "bias": regression_errors.mean(),
}])

# Compare regression with the existing baselines.
model_comparison = pd.concat(
    [baseline_results, regression_result],
    ignore_index=True,
).rename(columns={"baseline": "method"})

print("\nValidation model comparison")
print(
    model_comparison.sort_values("mae")
    .round(2)
    .to_string(index=False)
)

# Inspect the fitted lag coefficients.
print("\nRegression coefficients")
print(pd.Series(
    lag_regression.coef_,
    index=regression_features,
).round(4))

print(f"\nRegression intercept: {lag_regression.intercept_:.4f}")
print("\nRegression evaluated on validation data only.")

# Inspect predictions below zero.
negative_review = pd.DataFrame({
    "actual_rentals": y_validation,
    "raw_prediction": prediction_series,
})

print("\nNegative prediction review")
print(
    negative_review.loc[
        negative_review["raw_prediction"].lt(0)
    ].round(2).to_string()
)

# Apply the nonnegative rental-count constraint.
clipped_predictions = prediction_series.clip(lower=0)

# Evaluate on the same validation hours.
clipped_errors = clipped_predictions - y_validation

clipped_result = pd.DataFrame([{
    "method": "Lag regression, clipped",
    "validation_hours": len(validation_rows),
    "mae": clipped_errors.abs().mean(),
    "rmse": clipped_errors.pow(2).mean() ** 0.5,
    "bias": clipped_errors.mean(),
}])

# Keep both raw and clipped regression results.
model_comparison = pd.concat(
    [model_comparison, clipped_result],
    ignore_index=True,
)

print("\nValidation comparison with nonnegative predictions")
print(
    model_comparison.sort_values("mae")
    .round(2)
    .to_string(index=False)
)

# Check the constraint and preserve the evaluation sample.
assert clipped_predictions.ge(0).all()
assert clipped_predictions.index.equals(y_validation.index)

print("\nNonnegative forecasts verified. Test errors remain unevaluated.")

# Define history and calendar predictors.
calendar_features = [
    "target_hour",
    "target_weekday",
    "target_month",
]

all_features = regression_features + calendar_features

# Encode calendar categories using training data only.
calendar_preprocessor = ColumnTransformer(
    transformers=[
        (
            "calendar",
            OneHotEncoder(
                drop="first",
                handle_unknown="ignore",
            ),
            calendar_features,
        ),
        (
            "history",
            "passthrough",
            regression_features,
        ),
    ]
)

# Combine preprocessing and regression.
calendar_regression = Pipeline([
    ("preprocessor", calendar_preprocessor),
    ("regression", LinearRegression()),
])

# Fit using the existing training sample.
calendar_regression.fit(
    training_rows[all_features],
    training_rows["cnt"],
)

# Predict the same validation hours.
calendar_raw_predictions = pd.Series(
    calendar_regression.predict(validation_rows[all_features]),
    index=validation_rows.index,
)

assert calendar_raw_predictions.notna().all()

print("\nNegative calendar-regression predictions")
print(int(calendar_raw_predictions.lt(0).sum()))

# Apply the same nonnegative forecast rule.
calendar_predictions = calendar_raw_predictions.clip(lower=0)
calendar_errors = calendar_predictions - y_validation

calendar_result = pd.DataFrame([{
    "method": "Lag + calendar regression, clipped",
    "validation_hours": len(validation_rows),
    "mae": calendar_errors.abs().mean(),
    "rmse": calendar_errors.pow(2).mean() ** 0.5,
    "bias": calendar_errors.mean(),
}])

# Compare all methods on identical validation hours.
model_comparison = pd.concat(
    [model_comparison, calendar_result],
    ignore_index=True,
)

print("\nValidation comparison with calendar features")
print(
    model_comparison.sort_values("mae")
    .round(2)
    .to_string(index=False)
)

# Verify the sample and prediction constraint.
assert calendar_predictions.index.equals(y_validation.index)
assert calendar_predictions.ge(0).all()

print("\nCalendar regression evaluated on validation data only.")

# Reuse the feature design with separate preprocessing.
forest_model = Pipeline([
    ("preprocessor", clone(calendar_preprocessor)),
    (
        "regression",
        RandomForestRegressor(
            n_estimators=200,
            min_samples_leaf=5,
            random_state=42,
            n_jobs=-1,
        ),
    ),
])

# Fit using training data only.
forest_model.fit(
    training_rows[all_features],
    training_rows["cnt"],
)

# Predict the same validation hours.
forest_predictions = pd.Series(
    forest_model.predict(validation_rows[all_features]),
    index=validation_rows.index,
)

# Check that predictions are complete and nonnegative.
assert forest_predictions.notna().all()
assert forest_predictions.ge(0).all()
assert forest_predictions.index.equals(y_validation.index)

# Calculate the existing evaluation metrics.
forest_errors = forest_predictions - y_validation

forest_result = pd.DataFrame([{
    "method": "Random forest",
    "validation_hours": len(validation_rows),
    "mae": forest_errors.abs().mean(),
    "rmse": forest_errors.pow(2).mean() ** 0.5,
    "bias": forest_errors.mean(),
}])

# Compare methods on the common validation sample.
model_comparison = pd.concat(
    [model_comparison, forest_result],
    ignore_index=True,
)

print("\nValidation comparison with random forest")
print(
    model_comparison.sort_values("mae")
    .round(2)
    .to_string(index=False)
)

print("\nRandom forest evaluated on validation data only.")

# Collect validation predictions for error analysis.
validation_review = pd.DataFrame({
    "actual": y_validation,
    "calendar_prediction": calendar_predictions,
    "forest_prediction": forest_predictions,
})

validation_review["hour"] = validation_review.index.hour

# Calculate hourly errors for each model.
for model in ["calendar", "forest"]:
    error = (
        validation_review[f"{model}_prediction"]
        - validation_review["actual"]
    )

    validation_review[f"{model}_error"] = error
    validation_review[f"{model}_absolute_error"] = error.abs()

# Compare errors across hours of the day.
hourly_error_summary = (
    validation_review.groupby("hour")
    .agg(
        evaluated_hours=("actual", "size"),
        actual_mean=("actual", "mean"),
        calendar_mae=("calendar_absolute_error", "mean"),
        forest_mae=("forest_absolute_error", "mean"),
        calendar_bias=("calendar_error", "mean"),
        forest_bias=("forest_error", "mean"),
    )
)

print("\nValidation errors by hour")
print(hourly_error_summary.round(2).to_string())

# Inspect the forest's largest underpredictions.
print("\nTen largest forest underpredictions")
print(
    validation_review.nsmallest(10, "forest_error")[
        ["actual", "calendar_prediction", "forest_prediction"]
    ].round(2).to_string()
)

print("\nError analysis uses validation data only.")

# Identify each hour within the seven-day week.
for rows in [training_rows, validation_rows]:
    rows["target_hour_of_week"] = (
        rows.index.day_of_week * 24
        + rows.index.hour
    )

# Replace separate hour and weekday effects with their interaction.
interaction_calendar_features = [
    "target_hour_of_week",
    "target_month",
]

interaction_features = (
    regression_features + interaction_calendar_features
)

interaction_preprocessor = ColumnTransformer(
    transformers=[
        (
            "calendar",
            OneHotEncoder(
                drop="first",
                handle_unknown="ignore",
            ),
            interaction_calendar_features,
        ),
        (
            "history",
            "passthrough",
            regression_features,
        ),
    ]
)

# Fit a regression with weekday-specific hourly patterns.
interaction_regression = Pipeline([
    ("preprocessor", interaction_preprocessor),
    ("regression", LinearRegression()),
])

interaction_regression.fit(
    training_rows[interaction_features],
    training_rows["cnt"],
)

# Predict the same validation hours.
interaction_raw_predictions = pd.Series(
    interaction_regression.predict(
        validation_rows[interaction_features]
    ),
    index=validation_rows.index,
)

print("\nNegative interaction-regression predictions")
print(int(interaction_raw_predictions.lt(0).sum()))

# Apply the existing nonnegative forecast rule.
interaction_predictions = interaction_raw_predictions.clip(lower=0)

assert interaction_predictions.notna().all()
assert interaction_predictions.ge(0).all()
assert interaction_predictions.index.equals(y_validation.index)

# Calculate comparable validation errors.
interaction_errors = interaction_predictions - y_validation

interaction_result = pd.DataFrame([{
    "method": "Lag + weekday-hour regression, clipped",
    "validation_hours": len(validation_rows),
    "mae": interaction_errors.abs().mean(),
    "rmse": interaction_errors.pow(2).mean() ** 0.5,
    "bias": interaction_errors.mean(),
}])

model_comparison = pd.concat(
    [model_comparison, interaction_result],
    ignore_index=True,
)

print("\nValidation comparison with weekday-hour interaction")
print(
    model_comparison.sort_values("mae")
    .round(2)
    .to_string(index=False)
)

print("\nInteraction regression evaluated on validation data only.")

# 5. Refit the frozen model and reproduce held-out test results.
development_rows = bike_hourly.loc[
    bike_hourly["partition"].isin(["train", "validation"])
    & bike_hourly["target_and_history_available"]
].copy()

# Reserve eligible test hours for final evaluation.
test_rows = bike_hourly.loc[
    bike_hourly["partition"].eq("test")
    & bike_hourly["target_and_history_available"]
].copy()

# Build the same calendar interaction for both samples.
for rows in [development_rows, test_rows]:
    rows["target_hour_of_week"] = (
        rows.index.day_of_week * 24
        + rows.index.hour
    )

# Check sample sizes and chronological separation.
assert len(development_rows) == 12591
assert len(test_rows) == 4306
assert development_rows.index.max() < test_rows.index.min()
assert test_rows.index.min() >= pd.Timestamp("2012-07-01")

# Clone the selected pipeline and refit before test prediction.
final_model = clone(interaction_regression)

final_model.fit(
    development_rows[interaction_features],
    development_rows["cnt"],
)

# Generate rolling one-hour test forecasts.
test_raw_predictions = pd.Series(
    final_model.predict(test_rows[interaction_features]),
    index=test_rows.index,
)

assert test_raw_predictions.notna().all()

test_predictions = test_raw_predictions.clip(lower=0)

# Keep predictions and outcomes together for later reporting.
test_prediction_table = pd.DataFrame({
    "actual": test_rows["cnt"],
    "previous_week_prediction": test_rows["rentals_lag_168h"],
    "model_prediction": test_predictions,
})

# Evaluate both methods on identical test hours.
test_records = []

for method, column in [
    ("Previous week", "previous_week_prediction"),
    ("Selected regression, clipped", "model_prediction"),
]:
    errors = (
        test_prediction_table[column]
        - test_prediction_table["actual"]
    )

    test_records.append({
        "method": method,
        "test_hours": len(test_prediction_table),
        "mae": errors.abs().mean(),
        "rmse": errors.pow(2).mean() ** 0.5,
        "bias": errors.mean(),
    })

test_results = pd.DataFrame(test_records)

print("\nFinal test results")
print(test_results.round(2).to_string(index=False))

# Report coverage and the clipping count.
print("\nTest evaluation coverage")
print(
    f"{len(test_rows):,} of "
    f"{partition_summary.loc['test', 'observed_targets']:,} "
    "observed test hours"
)

print("\nNegative raw test predictions")
print(int(test_raw_predictions.lt(0).sum()))

print("\nFinal test evaluation completed using the frozen model choice.")

# 6. Export and verify the results.
results_dir = project_dir / "results"
results_dir.mkdir(exist_ok=True)

# Save full-precision validation and test metrics separately.
validation_file = results_dir / "validation_model_comparison.csv"
test_file = results_dir / "test_model_comparison.csv"
predictions_file = results_dir / "test_hourly_predictions.csv"

model_comparison.to_csv(validation_file, index=False)
test_results.to_csv(test_file, index=False)

# Verify the saved validation comparison.
pd.testing.assert_frame_equal(
    pd.read_csv(validation_file),
    model_comparison,
    check_exact=False,
    rtol=1e-12,
    atol=1e-12,
)

# Save timestamps with the evaluated test forecasts.
test_prediction_table.to_csv(
    predictions_file,
    index=True,
    index_label="timestamp",
)

# Verify the saved test metrics.
pd.testing.assert_frame_equal(
    pd.read_csv(test_file),
    test_results,
    check_exact=False,
    rtol=1e-12,
    atol=1e-12,
)

# Verify timestamps and forecast values after export.
saved_predictions = pd.read_csv(
    predictions_file,
    index_col="timestamp",
    parse_dates=["timestamp"],
)

pd.testing.assert_index_equal(
    saved_predictions.index,
    test_prediction_table.index,
    exact=False,
)

pd.testing.assert_frame_equal(
    saved_predictions.reset_index(drop=True),
    test_prediction_table.reset_index(drop=True),
    check_exact=False,
    rtol=1e-12,
    atol=1e-12,
)

print("\nResults saved. Test metrics and hourly forecasts verified.")
