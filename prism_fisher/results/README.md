# Fisher locations, calibration and learning on PRISM

§5, Table 12, I.1.

widths and geometry files describe the score at nested widths. forecast files record the floating-point maximum and the first maximum at a tolerance. scales.csv contains the development multipliers. peak_errors.csv.gz and peak_summary.csv report per-user and median errors. The learning files give losses, accuracy and paired differences for personal, population and constant predictors.

Calculation scripts include [fisher_check.py](../code/fisher_check.py), [learning.py](../code/learning.py), [summary.py](../code/summary.py).
