# Forecast design and evaluation

## Business question

Can past rental activity and calendar information predict
system-wide bike rentals during the next hour?

These data do not support station-level demand forecasts.

## Forecast timing

Predictions are made at the start of each target hour.

The analysis assumes the preceding hour's completed rental
count is immediately available. A production system would
need to verify reporting latency.

Evaluation simulates rolling one-hour forecasts. Actual counts
from earlier test hours can inform later predictions after
those hours have finished.

## Inputs

- Rentals 1, 24, and 168 calendar hours before the target.
- Target hour-of-week category.
- Target month category.

Same-hour weather, casual rentals, and registered rentals
are excluded from the predictors.

## Missing hours

The complete timeline contains 17,544 hourly slots.
The source contains 17,379 recorded hours.

The 165 unrecorded hours remain unknown, not zero.
Evaluation requires an observed target and all three lags.

## Chronological partitions

- Training: January–December 2011.
- Validation: January–June 2012.
- Test: July–December 2012.

Models were compared on 4,328 common validation hours.
The weekday-hour regression was selected using validation
performance, with MAE as the main metric.

## Final model

Linear regression combines the three lags with one-hot-encoded
hour-of-week and month categories.

Negative forecasts are clipped to zero. This rule was chosen
before test evaluation.

After model selection, the pipeline was refitted on 12,591
eligible training-plus-validation hours.

## Held-out test results

| Method | Hours | MAE | RMSE | Bias |
|---|---:|---:|---:|---:|
| Previous-week baseline | 4,306 | 62.61 | 106.49 | 6.34 |
| Selected regression, clipped | 4,306 | 40.42 | 61.35 | -1.78 |

Errors are measured in rentals per hour.
Bias is prediction minus actual rentals.
Displayed metrics are rounded; exports retain full precision.

Evaluation covered 4,306 of 4,376 observed test hours.
Seventy observed hours lacked required history.
Another 40 calendar hours had unknown test targets.

There were 63 negative raw test predictions before clipping.

The model choice was frozen before test evaluation.
Test results were not used for further tuning.

## Scope

Results describe historical performance on the evaluated hours.
They do not establish performance for missing hours, individual
stations, or current demand.