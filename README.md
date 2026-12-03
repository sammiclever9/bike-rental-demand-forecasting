# Bike-Rental Demand Forecasting

Rolling one-hour forecasts of system-wide bike rentals using
Python, historical rental counts, and calendar features.

## Power BI dashboard

[Download the editable Power BI report](bike-rental-demand-dashboard.pbix)

Open the downloaded file in Power BI Desktop. Reconnect its
three CSV sources to the files in your local results folder.

The validation page presents model-selection results.
The held-out test page presents final forecast performance.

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
