"""Check a recomputed frame against the corresponding distributed CSV."""
from io import StringIO
import pandas as pd

def compare_frame(path, records):
    frame = pd.DataFrame(records)
    expected = pd.read_csv(path, dtype={"tag":str,"u":str,"unit":str,"model":str})
    computed = pd.read_csv(StringIO(frame.to_csv(index=False)), dtype={"tag":str,"u":str,"unit":str,"model":str})
    if "group" in expected:
        sort_keys = [c for c in ("tag","group","condition","seed","eps") if c in expected]
        expected = expected.sort_values(sort_keys).reset_index(drop=True)
        computed = computed.sort_values(sort_keys).reset_index(drop=True)
    pd.testing.assert_frame_equal(computed, expected, check_dtype=False, rtol=1e-9, atol=1e-11)
    print(f"{path.name}  {len(expected)} rows")
