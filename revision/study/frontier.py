"""The accuracy/negative-flip frontier for a mixture of history panels.

Each row of a frequency matrix is a probability distribution over j/H.
Keeping rows separated is essential for the per-union bound. The aggregate
bound uses their weighted mean, never a mean of individual optima.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from fetch import CACHE, HOME

DATA = HOME / "results"
KEYS = ["ds", "net", "k", "head", "draw"]
HIST = ["count" + str(j) for j in range(17)]


def histogram(counts, h):
    counts = np.atleast_2d(counts)
    assert (
        np.issubdtype(counts.dtype, np.integer)
        and counts.min() >= 0
        and counts.max() <= h
    )
    return np.stack([np.bincount(row, minlength=h + 1) for row in counts])


def intercept(mass):
    # For threshold t=j/H, the intercept is E[min(p,t)].
    f = np.atleast_2d(mass)
    assert np.all(f >= 0) and np.allclose(f.sum(1), 1.0)
    grid = np.linspace(0, 1, f.shape[1])
    return f @ np.minimum.outer(grid, grid)


def lower_from_intercept(c, a):
    t = np.linspace(0, 1, c.shape[-1])
    return np.max(c - np.asarray(a)[..., None] * t, axis=-1)


def needed(c, n):
    # Minimum accuracy among blind rules whose negative-flip rate is <= n.
    assert np.all(np.asarray(n) >= -1.0e-12)
    t = np.linspace(0, 1, c.shape[-1])[1:]
    return np.maximum(0, np.max((c[..., 1:] - np.asarray(n)[..., None]) / t, axis=-1))


def make_histograms(src):
    files = sorted(Path(src).glob("feats--*.npz"))
    exclude = json.loads((DATA / "exclude.json").read_text())
    pieces = []
    for file in files:
        group, ds, net, k, head = file.stem.split("--")
        if head not in ("blend", "ridge"):
            continue
        with np.load(file) as u:
            h = int(u["h"])
            old = np.delete(u["old"], exclude[group + "--" + ds], axis=1)
        assert h == 16 and len(old) == 64
        data = pd.DataFrame(histogram(old, h), columns=HIST)
        for c, v in zip(KEYS, [ds, net, int(k), head, np.arange(64)]):
            data[c] = v
        pieces.append(data[KEYS + HIST])
    allrows = pd.concat(pieces, ignore_index=True)
    assert len(allrows) == 9216
    allrows.to_csv(
        DATA / "history-counts.csv.gz",
        index=False,
        compression={"method": "gzip", "mtime": 0},
    )


def primary():
    d = pd.read_csv(DATA / "main-draws.csv.gz")
    d = d[(d.group == "feats") & d["head"].isin(["blend", "ridge"])].copy()
    h = pd.read_csv(DATA / "history-counts.csv.gz")
    d = d.merge(h, how="inner", on=KEYS, validate="1:1")
    assert len(d) == 9216
    raw = d[HIST].to_numpy()
    assert np.array_equal(raw.sum(1), d.n.to_numpy())
    f = raw / d.n.to_numpy()[:, None]
    grid = np.arange(17) / 16
    c = intercept(f)
    assert np.allclose(c[:, -1] * 100, d.old, atol=2e-8, rtol=0)
    assert np.allclose(
        lower_from_intercept(c, d.acc25.to_numpy() / 100) * 100,
        d.floor25,
        atol=2e-8,
        rtol=0,
    )
    d["copy_B"] = 100 * lower_from_intercept(c, d.old.to_numpy() / 100)
    d["copy_I"] = 100 * f @ (grid * (1 - grid))
    d["positive25"] = d.net25 + d.neg25
    d["missed25"] = d.rescue - d.positive25
    return d, c


def summary():
    d, c = primary()
    a = d.mean(numeric_only=True) / 100
    z = c.mean(0)
    rows = []
    for j in [0, 10, 25, 50, 100]:
        if j == 0:
            acc, neg = a.full, a.loss
        elif j == 100:
            acc, neg = a.old, 0.0
        else:
            acc, neg = a["acc" + str(j)], a["neg" + str(j)]
        req = needed(z, neg)
        rows.append(
            dict(
                weight=j,
                accuracy=100 * acc,
                negative=100 * neg,
                positive=100 * (neg + acc - a.old),
                pooled_floor=100 * lower_from_intercept(z, acc),
                minimum_accuracy=100 * req,
                above_refit=100 * (req - a.full),
                above_policy=100 * (req - acc),
            )
        )
    tab = pd.DataFrame(rows)
    print(tab.round(5).to_string(index=False))
    tab.to_csv(DATA / "pooled-frontier.csv", index=False, float_format="%.9f")
    x = d.groupby("ds")[
        [
            "full",
            "loss",
            "old",
            "acc25",
            "neg25",
            "positive25",
            "missed25",
            "copy_B",
            "copy_I",
        ]
    ].mean()
    ds_c = np.stack([c[(d.ds == name).values].mean(0) for name in x.index])
    rng = np.random.default_rng(82738)
    w = rng.multinomial(len(x), [1 / len(x)] * len(x), size=100000) / len(x)
    w = np.concatenate([np.full((1, len(x)), 1 / len(x)), w])
    agg = w @ ds_c
    draws = pd.DataFrame(w @ x.to_numpy(), columns=x.columns)
    draws["required"] = 100 * needed(agg, draws.neg25.to_numpy() / 100)
    draws["extra_over_refit"] = draws.required - draws.full
    draws["extra_over_policy"] = draws.required - draws.acc25
    draws["aggregate_lower_at_refit"] = 100 * lower_from_intercept(
        agg, draws.full.to_numpy() / 100
    )
    draws["aggregate_lower"] = 100 * lower_from_intercept(
        agg, draws.acc25.to_numpy() / 100
    )
    draws["aggregate_gap"] = draws.aggregate_lower - draws.neg25
    draws["gap_at_refit"] = draws.aggregate_lower_at_refit - draws.neg25
    draws["prob_keep"] = (draws.full - draws.acc25) / (draws.full - draws.old)
    draws["uniform_neg"] = (1 - draws.prob_keep) * draws.loss
    draws["uniform_gap"] = draws.uniform_neg - draws.neg25
    tbl = pd.DataFrame(
        {
            "value": draws.iloc[0],
            "lo": draws.iloc[1:].quantile(0.025),
            "hi": draws.iloc[1:].quantile(0.975),
        }
    )
    tbl.to_csv(DATA / "frontier-intervals.csv", float_format="%.9f")
    print(tbl.round(4).to_string())
    # The weighted distribution permits an exact inverse and the optimum
    # threshold is recomputed in every paired dataset resample.
    assert np.allclose(
        lower_from_intercept(agg, draws.required.to_numpy() / 100),
        draws.neg25.to_numpy() / 100,
        atol=1e-10,
    )
    cell = d.groupby(KEYS[:-1], as_index=False).mean(numeric_only=True)
    cell["r"] = cell.drop25 / cell.gain
    cell.loc[~cell.r.between(0, 1), "r"] = np.nan
    cell["uniform_negative"] = (1 - cell.r) * cell.loss
    cell["uniform_gap"] = cell.uniform_negative - cell.neg25
    cell[
        KEYS[:-1]
        + [
            "full",
            "old",
            "loss",
            "rescue",
            "acc25",
            "neg25",
            "positive25",
            "copy_I",
            "copy_B",
            "r",
            "uniform_negative",
            "uniform_gap",
        ]
    ].to_csv(DATA / "policy-cells.csv", index=False, float_format="%.9f")
    print("Drop > 0, .5, 1 pp", [(cell.drop25 > b).sum() for b in (0, 0.5, 1)])
    print("Feasible", cell.r.notna().sum(), "wins", (cell.uniform_gap > 0).sum())
    print("Copy B>0", sum(cell.copy_B > 0))
    print(
        "Dual maximizing threshold",
        np.argmax((z[1:] - a.neg25) / (np.arange(1, 17) / 16)) + 1,
        "of 16",
    )


if __name__ == "__main__":
    opt = argparse.ArgumentParser()
    opt.add_argument("--histograms", action="store_true")
    opt.add_argument("--src", type=Path, default=CACHE / "runs")
    args = opt.parse_args()
    if args.histograms:
        make_histograms(args.src)
    summary()
