"""Integer-arithmetic CDFs for the two fair-sign graphs in cone section 7."""
import json
from fractions import Fraction
from math import comb
from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / "results"


def polynomial_power(base, power):
    coeffs = [1]
    for _ in range(power):
        result = [0]*(len(coeffs)+len(base)-1)
        for i, a in enumerate(coeffs):
            for j, b in enumerate(base):
                result[i+j] += a*b
        coeffs = result
    return coeffs


def summarize(cdf):
    q = len(cdf)
    get = lambda d: cdf[min(d, q)-1]
    median = next(d for d in range(1,q+1) if get(d) >= Fraction(1,2))
    grid = range(4,97,4)
    return dict(q=q, integer_median=median, grid_median=next(d for d in grid if get(d)>=Fraction(1,2)),
                nearest_tie_low=min(grid, key=lambda d: abs(d-median)), infinity_mass=str(1-get(q)),
                censored_mean=float(1+sum(1-p for p in cdf)),
                around_median={d:float(get(d)) for d in [28,29,30,31,32]},
                cdf=[str(p) for p in cdf])


def main():
    weights = polynomial_power([38,19,6,1],12)
    assert sum(weights) == 64**12
    k4 = [Fraction(2*sum(weights[36-d+1::2]),64**12) for d in range(1,37)]
    assert 1-k4[-1] == Fraction(24,64)**12
    forest = [Fraction(sum(comb(59,i) for i in range(d)),2**59) for d in range(1,61)]
    assert forest[29] == Fraction(1,2)
    (OUT/"holdout_counts.json").write_text(json.dumps(dict(K4=summarize(k4), forest=summarize(forest)),indent=2)+"\n")


if __name__ == "__main__":
    main()
