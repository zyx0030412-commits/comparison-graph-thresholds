# Deterministic feature prefixes

Table 4, Figure 6 and F.4–F.5.

curves.csv contains losses by coordinate basis, teacher dimension, target and width. peaks.csv gives the candidate, height and shoulder differences. The two selection files store calibrated teacher scales and ridge choices. deployment.csv and oracle.csv supply the losses and teacher entropies used to compute learning gains.

Calculation scripts include [calibrate_scale.py](../code/calibrate_scale.py), [experiment.py](../code/experiment.py), [summary.py](../code/summary.py).
