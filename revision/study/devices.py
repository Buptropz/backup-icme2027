"""Original 144 GPU fits versus same-seed CPU recomputation across all draws."""

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
a = pd.read_csv(ROOT / "results/main-draws.csv.gz")
a = a[(a.group == "feats") & a["head"].isin(["blend", "ridge"])]
b = pd.read_csv(ROOT / "cache/repeated-draws.csv.gz")
keys = ["ds", "net", "head", "k", "draw"]
a = a.set_index(keys).sort_index()
b = b.set_index(keys).sort_index()
assert len(a) == 9216 and a.index.equals(b.index)
rows = []
for field in a.select_dtypes(include="number"):
    error = (a[field] - b[field]).abs()
    rows.append(
        dict(
            metric=field,
            original=a[field].mean(),
            repeat=b[field].mean(),
            abs_diff_mean=abs(a[field].mean() - b[field].mean()),
            mae_draw=error.mean(),
            max_draw=error.max(),
            max_cell=(a[field] - b[field])
            .groupby(level=[0, 1, 2, 3])
            .mean()
            .abs()
            .max(),
        )
    )
d = pd.DataFrame(rows)
d.to_csv(ROOT / "results/cpu-all.csv", index=False, float_format="%.10f")
print(
    d.query('metric in ["full","neg25","below25","effect25","acc25","old","loss"]')
    .round(7)
    .to_string(index=False)
)
assert d.abs_diff_mean.max() < 0.001
