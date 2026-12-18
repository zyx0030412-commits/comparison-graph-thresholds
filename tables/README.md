# Comparison with the printed tables

[comparison.csv](comparison.csv) pairs every numerical entry and every missing-value mark in Tables 1–6 and 10–12 with the corresponding entry in the CPU replay. Separate values in a cell, including interval endpoints and count denominators, have separate entries. Values come from the read-only [table replay](../code/replay/tables.py).

Of 521 compared entries, 520 agree at the displayed precision. The remaining value lies exactly halfway between two tenths.

| Table and row | Quantity | Paper | Replay | Value before formatting |
|---|---|---:|---:|---:|
| 12, constant, 1.5B | Median peak error (%) | 31.3 | 31.2 | 31.25 |

The paper rounds halves up, and the replay rounds halves to even.

The caption of Table 11 summarizes 16 further replay values, the errors of the Fisher forecast at the largest computed score, as 18–38% on ratings and 35–131% on choices. The corresponding replay ranges are 17.8–37.8% and 35.1–131.0%. The replay prints them in its Table 11 block.
