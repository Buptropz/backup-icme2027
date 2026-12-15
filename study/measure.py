"""All rates stored in percentage points. Each row is one independently drawn union."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from fetch import CACHE, HOME


def lower(counts, h, acc):
    """Fractional knapsack relaxation, exact for the evaluated history panel."""
    n = counts.shape[-1]
    freq = np.stack([np.bincount(row, minlength=h + 1) for row in counts])
    wrong = np.clip((1 - acc) * n, 0, n)
    chosen = np.minimum(
        freq, np.maximum(0, wrong[:, None] - freq.cumsum(axis=1) + freq)
    )
    return (chosen * np.arange(h + 1)).sum(axis=1) / (n * h)


def summarize(file, raw=False):
    group, ds, net, k, head = file.stem.split("--")
    with np.load(file, allow_pickle=False) as f:
        a = {key: f[key] for key in f.files}
    if not raw:
        excluded = json.loads((HOME / "results" / "exclude.json").read_text())[
            group + "--" + ds
        ]
        if excluded:
            a = {
                key: np.delete(v, excluded, axis=1) if v.ndim == 2 else v
                for key, v in a.items()
            }
    h = int(a["h"])
    cnt = a["old"]
    p = cnt.astype(float) / h
    b = a["full"].astype(float)
    r, n = p.shape
    assert r > 1 and np.all((p >= 0) & (p <= 1)) and np.all((b == 0) | (b == 1))

    def avg(x):
        return x.mean(1)

    o, u = avg(p), avg(b)
    lost = avg(p * (1 - b))
    pos = avg((1 - p) * b)
    assert np.allclose(pos - lost, u - o)
    lb = lower(cnt, h, u)
    assert np.all(lost >= lb - 1.0e-12)
    v = dict(
        old=o,
        full=u,
        gain=u - o,
        loss=lost,
        rescue=pos,
        lower=lb,
        slack=lost - lb,
        redraw=avg(p * (1 - (b.sum(axis=0) - b) / (r - 1))),
        dual=avg(np.minimum(p, 0.5)) - 0.5 * u,
    )
    v["gap"] = v["redraw"] - lost
    for num in [2, 4, 8, 16, 32, 64, 128]:
        name = "sub" + str(num)
        if name not in a:
            continue
        part = a[name]
        v["low" + str(num)] = lower(part, num, u)
        if num == 2:
            d = avg(part == 1)
            # Two possible histories. D/4 - (new-old)/2,
            # with non-negativity and the total accuracy difference.
            delta = u - avg(part) / 2
            assert np.allclose(
                v["low2"], np.maximum.reduce([np.zeros(r), -delta, d / 4 - delta / 2])
            )
    for z in ["10", "25", "50"]:
        if "correct" + z not in a:
            continue
        prob = a["correct" + z].astype(float) / h
        acc = avg(prob)
        loss = avg(a["lost" + z]) / h
        rand = avg(p * (1 - prob))
        floor = lower(cnt, h, acc)
        dual = avg(np.minimum(p, 0.5)) - 0.5 * acc
        assert np.all(rand >= floor - 1.0e-12)
        assert np.all(dual <= floor + 1.0e-12)
        assert np.all(loss >= o - acc - 1.0e-12) and np.all(loss >= 0)
        v.update(
            {
                key + z: val
                for key, val in dict(
                    acc=acc,
                    drop=u - acc,
                    neg=loss,
                    rand=rand,
                    effect=rand - loss,
                    floor=floor,
                    below=floor - loss,
                    dualbelow=dual - loss,
                    save=lost - loss,
                    net=acc - o,
                ).items()
            }
        )
    df = pd.DataFrame(
        dict(
            group=group,
            ds=ds,
            net=net,
            k=int(k),
            head=head,
            draw=np.arange(r),
            n=n,
            h=h,
        )
    )
    return pd.concat([df, pd.DataFrame(v) * 100], axis=1)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--src", type=Path, default=CACHE / "runs")
    p.add_argument("--name", default="main")
    p.add_argument("--raw", action="store_true")
    args = p.parse_args()
    path = HOME / "results"
    path.mkdir(exist_ok=True)
    files = [
        f for f in sorted(args.src.glob("*.npz")) if not f.name.endswith(".tmp.npz")
    ]
    with ProcessPoolExecutor(max_workers=5) as pool:
        df = pd.concat(
            list(pool.map(summarize, files, [args.raw] * len(files))), ignore_index=True
        )
    df.to_csv(
        path / (args.name + "-draws.csv.gz"),
        index=False,
        float_format="%.9f",
        compression={"method": "gzip", "mtime": 0},
    )
    cells = (
        df.drop(columns=["draw"])
        .groupby(["group", "ds", "net", "k", "head"])
        .mean(numeric_only=True)
    )
    cells.to_csv(path / (args.name + "-cells.csv"), float_format="%.7f")
    print("rows", len(df), "cells", len(cells))
    metrics = [
        x
        for x in [
            "old",
            "full",
            "gain",
            "loss",
            "redraw",
            "lower",
            "slack",
            "drop25",
            "neg25",
            "rand25",
            "below25",
            "dualbelow25",
            "below50",
        ]
        if x in df
    ]
    print(df.groupby(["group", "head"])[metrics].mean().round(3).to_string())


if __name__ == "__main__":
    main()
