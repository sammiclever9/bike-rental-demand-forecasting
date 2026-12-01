# Dataset provenance

## Source and attribution

Fanaee-T, H. (2013). Bike Sharing [Dataset].
UCI Machine Learning Repository.
https://doi.org/10.24432/C5W894

Dataset page:
https://archive.ics.uci.edu/dataset/275/bike-sharing-dataset

License: Creative Commons Attribution 4.0 International.
https://creativecommons.org/licenses/by/4.0/

## Files used

The downloaded archive contains hour.csv, day.csv, and Readme.txt.
This analysis uses hour.csv, covering Capital Bikeshare activity
during 2011–2012.

Download and extract the archive from UCI. Place its files in
data/raw/ without editing them.

The raw files are downloaded separately and are excluded from Git.

## Preparation

The hourly file contains 17,379 records and 17 columns.
A complete hourly grid contains 17,544 slots.

The 165 absent hours remain unknown. They are not filled with zero.

The analysis creates historical rental lags and calendar features.
Same-hour casual and registered rental counts are excluded because
they sum to the prediction target, cnt.

See forecast-design.md for forecast timing, chronological
partitions, evaluation coverage, and limitations.
