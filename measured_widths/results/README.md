# Measured separability widths

Table 13 and I.1.

The dev and heldout JSON files contain measurements at both model sizes. Table 13 uses only the PRISM records. calibration.json records the constants chosen on development data. measurements.csv gives each projection and its peaks at three ridges. unit_summary.csv aggregates by person or graph rank. metrics.csv and sensitivity.csv distinguish width error from peak error. paired.csv contains clustered intervals and check.csv records coverage.

Calculation scripts include [run.py](../code/run.py), [calibrate.py](../code/calibrate.py), [analyze.py](../code/analyze.py).
