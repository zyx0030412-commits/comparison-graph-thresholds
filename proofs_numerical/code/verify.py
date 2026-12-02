"""Recompute the exact fair-vote counts and validate stored Gaussian checks."""
import json
import math
from fractions import Fraction
from pathlib import Path
from holdout_counts import polynomial_power

ROOT = Path(__file__).resolve().parents[1]
def main():
    counts = json.loads((ROOT/"results/holdout_counts.json").read_bytes())
    weights = polynomial_power([38,19,6,1],12)
    clique = [Fraction(2*sum(weights[37-d::2]),64**12) for d in range(1,37)]
    forest = [Fraction(sum(math.comb(59,i) for i in range(d)),2**59) for d in range(1,61)]
    for key, values in [("K4",clique),("forest",forest)]:
        assert values == list(map(Fraction,counts[key]["cdf"]))
        print(key, "integer median", next(i for i,x in enumerate(values,1) if x >= Fraction(1,2)))
    import subprocess
    import shutil
    import os
    import sys
    from tempfile import TemporaryDirectory
    with TemporaryDirectory(dir=ROOT) as work:
        local = Path(work)
        shutil.copytree(ROOT/"code",local/"code")
        (local/"results").mkdir()
        env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
                   PYTHONDONTWRITEBYTECODE="1", TMP=work, TEMP=work, TMPDIR=work, MPLCONFIGDIR=work)
        for script in ("cones","soft","ridge"):
            subprocess.run([sys.executable,"-B",str(local/"code"/(script+".py")),"--check"],
                           cwd=local,env=env,check=True,stdout=subprocess.DEVNULL)
        print("Cone, soft-label and ridge numerical checks passed.")
    checks = json.loads((ROOT/"results/verification.json").read_bytes())
    assert checks["graph_scores_equal"] and all(checks["matches"].values())
    print("Stored Gaussian and cone checks agree across the two calculations.")

if __name__ == "__main__":
    main()
