"""Redraw Figure 9 from archived peaks and cone forecasts for the five graph designs."""
from analysis import figure
from study import R, read


if __name__ == "__main__":
    import argparse
    from pathlib import Path
    parser = argparse.ArgumentParser()
    parser.add_argument("--output",type=Path)
    args = parser.parse_args()
    summary = read(Path(__file__).resolve().parents[1] / "results/summary.json")
    forecasts = [dict(protocol="hard", method="separation", q=int(q), predicted=d)
                 for q, d in summary["hard_forecasts"].items()]
    figure(summary["peaks"], forecasts, summary["slopes"], args.output)
