"""Count individual users by rank and head width (Table 11)."""
from pathlib import Path
import pandas as pd

def main():
    root = Path(__file__).resolve().parents[1] / "results"
    rows = []
    for source in ("multi","prism"):
        users = pd.read_csv(root/f"participants_{source}.csv")
        for condition, group in users.groupby("condition"):
            for width in sorted(pd.read_csv(root/"personal_capacity.csv").d.unique()):
                above = group.q > 2*width
                below = group.q < width/2
                for label, count in (("above",above.sum()),("below",below.sum()),("near",(~(above|below)).sum())):
                    rows.append(dict(condition=condition,d=width,regime=label,participants=count,total=len(group),fraction=count/len(group)))
    keys = ["condition","d","regime"]
    result = pd.DataFrame(rows).sort_values(keys).reset_index(drop=True)
    expected = pd.read_csv(root/"personal_capacity.csv").sort_values(keys).reset_index(drop=True)
    pd.testing.assert_frame_equal(result,expected,check_dtype=False)
    print(result[(result.regime=="near") & result.d.isin([8,16,32,64])].to_string(index=False))

if __name__ == "__main__":
    main()
