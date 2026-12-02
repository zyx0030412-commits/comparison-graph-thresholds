"""Read the numerical records distributed with the paper."""
from pathlib import Path
import json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]

def data(study, filename):
    return ROOT / study / "results" / filename

def frame(study, filename):
    return pd.read_csv(data(study, filename), dtype={"tag": str, "model": str, "u": str, "unit": str})

def document(study, filename):
    return json.loads(data(study, filename).read_bytes())

def print_tables(tables):
    for number, (columns, rows) in sorted(tables.items()):
        print(f"\nTable {number}")
        print(" | ".join(columns))
        for row in rows:
            print(" | ".join(map(str, row)))
