"""Independent linear programs for the aggregate frontier, using SciPy/HiGHS."""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linprog

DATA = Path(__file__).resolve().parents[1] / "results"


def verify():
    draws = pd.read_csv(DATA / "history-counts.csv.gz")
    assert len(draws) == 144 * 64
    f = draws[[f"count{j}" for j in range(17)]].to_numpy(dtype=float)
    mass = (f / f.sum(axis=1, keepdims=True)).mean(axis=0)
    price = np.arange(len(mass)) / 16
    hits = mass * price
    expected = pd.read_csv(DATA / "pooled-frontier.csv")
    checks = []
    for row in expected.itertuples():
        # b[j] is accuracy assigned to examples with j old successes.
        inv = linprog(
            mass,
            A_ub=[-hits],
            b_ub=[row.negative / 100 - hits.sum()],
            bounds=(0, 1),
            method="highs",
        )
        low = linprog(
            -hits, A_eq=[mass], b_eq=[row.accuracy / 100],
            bounds=(0, 1), method="highs"
        )
        assert inv.success and low.success
        checks.append(
            dict(
                weight=row.weight,
                formula_required=row.minimum_accuracy,
                lp_required=100 * inv.fun,
                formula_floor=row.pooled_floor,
                lp_floor=100 * (hits.sum() + low.fun),
            )
        )
    out = pd.DataFrame(checks)
    assert len(out) == 5
    np.testing.assert_allclose(
        out[["formula_required", "formula_floor"]],
        out[["lp_required", "lp_floor"]], atol=1e-7, rtol=0
    )
    out.to_csv(DATA / "linear-program-check.csv", index=False, float_format="%.9f")
    print(out.to_string(index=False, float_format=lambda z: f"{z:.9f}"))


if __name__ == "__main__":
    verify()
