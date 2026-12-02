# Comparison with the printed tables

[comparison.csv](comparison.csv) pairs every numerical entry and every missing-value mark in Tables 1–11 of the paper with the corresponding entry in the CPU replay. Separate values in a cell, including interval endpoints and count denominators, have separate entries. Values come from the read-only [table replay](../code/replay/tables.py).

Of 598 compared entries, 597 agree at the displayed precision. The remaining entry is a value that lies exactly halfway between two tenths:

| Table and row | Quantity | Paper | Replay | Value before formatting |
|---|---|---:|---:|---:|
| 9, constant, 1.5B | Median peak error (%) | 31.3 | 31.2 | 31.25 |

The paper rounds halves up, and the replay rounds halves to even.

The caption of Table 8 summarizes 16 further replay values, the errors of the Fisher forecast at the largest computed score, by their ranges: 17.8–37.8% on ratings and 35.1–131.0% on choices. The replay prints them in its Table 8 block.
