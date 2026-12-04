# Bike-Rental Demand Forecasting

Rolling one-hour forecasts of system-wide bike rentals using
Python, historical rental counts, and calendar features.

## Power BI dashboard

[Download the editable Power BI report](bike-rental-demand-dashboard.pbix)

### Reconnect and refresh the Power BI report

1. Download and extract the repository ZIP.
2. Open bike-rental-demand-dashboard.pbix in Power BI Desktop.
3. Select File → Options and settings → Data source settings.
4. Under Data sources in current file, select each CSV source.
5. Click Change Source → Browse and select the matching file
   from the extracted repository's results folder.

| Query | CSV file |
|---|---|
| validation_model_comparison | results/validation_model_comparison.csv |
| test_model_comparison | results/test_model_comparison.csv |
| test_hourly_predictions | results/test_hourly_predictions.csv |

Keep all three queries separate.

If Change Source is unavailable, select Home → Transform data,
choose the query, and use the gear beside its Source step
to update the path. Select Close & Apply afterward.

After updating all sources, close source settings, apply pending
changes if prompted, and select Home → Refresh.

### Verify validation results

On Validation — model selection, confirm:

- Eight methods.
- 4,328 validation hours per method.
- Selected-model MAE of 35.07.

These summaries describe model selection during January–June
2012 and remain unaffected by the test-date slicer.

### Verify held-out test results

On Test — forecast performance, select July–December 2012:

- Model MAE: 40.42.
- Previous-week baseline MAE: 62.61.
- MAE reduction: 35.4%.
- Evaluated test hours: 4,306.

For July 1–7, 2012, confirm:

- Model MAE: 42.24.
- Previous-week baseline MAE: 66.89.
- MAE reduction: 36.9%.
- Evaluated test hours: 168.

Reset the slicer to the full test period and save the report.

Refresh reloads the exported estimates and forecasts.
To regenerate them, run scripts/analysis.py before refreshing.
Changing dashboard filters does not retrain the model.

CSV reconnection and refresh were tested locally.
Both validation and held-out test page checks passed.

### Held-out test performance

![Held-out test dashboard with forecast accuracy cards, actual-versus-predicted rentals, and errors by hour](figures/test-forecast-performance.png)

*July–December 2012. The selected regression achieved MAE 40.42
versus 62.61 for the previous-week baseline, a 35.4% reduction
across 4,306 eligible test hours. Forecasts are rolling one-hour
predictions. The model choice was fixed before test evaluation.*

### Validation — model selection

![Validation dashboard comparing eight forecasting methods on a common evaluation sample](figures/validation-model-selection.png)

*January–June 2012. Eight methods were compared on 4,328 common
validation hours. The weekday-hour regression had the lowest
validation MAE, 35.07, and was selected before held-out test
evaluation. The selected pipeline was subsequently refitted on
eligible training and validation hours.*

## Held-out test results

| Method | Hours | MAE | RMSE | Bias |
|---|---:|---:|---:|---:|
| Previous-week baseline | 4,306 | 62.61 | 106.49 | 6.34 |
| Selected regression, clipped | 4,306 | 40.42 | 61.35 | -1.78 |

The selected model reduced test MAE by approximately 35%
relative to the previous-week baseline.

Metrics are in rentals per hour. Bias is prediction minus actual.
Displayed values are rounded; CSV exports retain full precision.

## Forecast design

- Training: 2011.
- Validation: January–June 2012.
- Test: July–December 2012.
- Predictors: rental counts 1, 24, and 168 hours earlier,
  hour-of-week category, and month.
- Negative regression forecasts are clipped to zero.
- Model selection used validation results, before test evaluation.

Forecasting assumes the preceding hour's count is immediately
available. Earlier completed test-hour counts can inform later
one-hour predictions.

Evaluation covers 4,306 of 4,376 observed test hours.
Missing targets and required lag values are not replaced with zero.

See [forecast design and limitations](metadata/forecast-design.md).

## Reproduce locally on Windows

The local analysis was run with Python 3.13.14.

1. Download and extract this repository.
2. Download the UCI dataset described in
   [dataset provenance](metadata/data-source.md).
3. Place hour.csv in data/raw/.
4. Open a PowerShell terminal in the project root.
5. Run the following commands:

```powershell
# Create an isolated environment.
# Confirm Python 3.13 before creating the environment.
python --version
python -m venv .venv

# Install the recorded dependencies.
.\.venv\Scripts\python.exe -m pip install -r requirements.txt

# Run the complete analysis.
.\.venv\Scripts\python.exe scripts\analysis.py
```

The script regenerates:

- results/validation_model_comparison.csv
- results/test_model_comparison.csv
- results/test_hourly_predictions.csv

Successful execution ends with:

```text
Results saved. Test metrics and hourly forecasts verified.
```

The script reruns the fixed model comparisons and final evaluation.
It does not use test results to select or tune the model.

Small floating-point differences may occur across environments.

## Reproduction validation

A fresh-download test reproduced all eight validation comparison
rows, both held-out test comparison rows, and all 4,306 test-hour
predictions.


See the [fresh-download validation record](metadata/fresh-download-validation.md).

The [Python environment record](metadata/python-environment.txt)
documents the Python version, operating system, and installed
packages used for the successful local reproduction test.

Validation model comparisons and held-out test results were
verified separately.
