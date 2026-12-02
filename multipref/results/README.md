# Model ratings and human votes

Table 11, Figure 10 and H.2.

splits.json and the training and test CSVs give the prompt split, training edge targets and prompt-level test inputs. forecasts, calibration and LP files contain width forecasts and recession indicators. curves.csv, peaks.csv and criteria.csv give observed risks, peaks and forecast errors by model and target. cones.json contains the component-cone forecast. The two feature matrices are in the adjacent data directory.

Calculation scripts include [prepare.py](../code/prepare.py), [predict.py](../code/predict.py), [outcome.py](../code/outcome.py), [summarize.py](../code/summarize.py).
