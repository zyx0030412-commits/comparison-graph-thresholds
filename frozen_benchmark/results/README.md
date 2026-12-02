# Frozen-feature benchmark

Figure 1a, Table 3 and F.

loss_curves.csv contains loss curves averaged at each width. predictions.json holds the transferred curves. predictor_errors.csv, baseline_summary.csv and criteria_summary.csv and text_criteria.json record how the forecasts score. han_coverage.csv gives the rank and reference coverage, and observed_separation.csv records the first recession widths. The source and generation files identify model inputs and sampling settings. benchmark_shard contains the original first calibration sequence.

Calculation scripts include [design.py](../code/design.py), [forecast.py](../code/forecast.py), [outcome.py](../code/outcome.py), [evaluate.py](../code/evaluate.py).
