# Cross-validation on frozen comparisons

F.5.

selected_lambda.csv.gz contains the chosen regularization by fold rule, instance and width. loss_curves.csv.gz contains the associated held-out losses. benchmark_inference checks both exports against the per-instance bound comparison.

Calculation scripts include [selection.py](../code/selection.py), [risk.py](../code/risk.py), [summarize.py](../code/summarize.py).
