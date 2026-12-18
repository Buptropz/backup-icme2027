"""Retagging a fixed archive with supports from adjacent acquisition periods.

Every support in the early batch predates the second batch. For each union,
sample a hypothetical old half separately as a descriptive sensitivity test.
One actual chronology per union supplies no within-union shuffle null.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from contrasts import write_gz
from experiment import ridge
from fetch import CACHE, HOME

NAMES = ("clear", "camera")
ROOT = CACHE / "stream"
OUT = HOME / "results"
WEIGHTS = (10, 25, 50)
REPS = 64


def draws(train, period, y, years, k, seed):
    """Sample independent balanced batches, preserving common unions."""
    g = np.random.default_rng(seed)
    c = int(y.max() + 1)
    sets = []
    for timepoint in years:
        batch = []
        for label in range(c):
            pool = np.flatnonzero(train & (period == timepoint) & (y == label))
            u = g.random((REPS, len(pool))).argsort(axis=1)[:, :k]
            assert u.shape == (REPS, k)
            batch.append(pool[u])
        sets.append(np.stack(batch, axis=1))
    union = np.concatenate(sets, axis=2)
    assert np.all(np.diff(np.sort(union, axis=-1), axis=-1) > 0)
    assert train[union].all()
    assert np.all(period[union[:, :, :k]] < period[union[:, :, k:]])
    assert (y[union] == np.arange(c)[None, :, None]).all()
    random = g.random(union.shape).argsort(axis=2)[:, :, :k]
    return union, np.take_along_axis(union, random, axis=2)


def summarize(pred, truth, weights):
    ok = pred["old"] == truth
    out = {"old": 100 * (ok @ weights)}
    for rule in pred:
        if rule == "old":
            continue
        good = pred[rule] == truth
        n = 100 * ((ok & ~good) @ weights)
        p = 100 * ((~ok & good) @ weights)
        acc = 100 * (good @ weights)
        assert np.allclose(acc - out["old"], p - n, rtol=0, atol=1e-8)
        out[rule] = acc
        out["negative_" + rule] = n
        out["positive_" + rule] = p
        if rule in ("mix25", "rank"):
            out["edits_" + rule] = 100 * ((pred["old"] != pred[rule]) @ weights)
    for a, b in zip(("refit", "mix10", "mix25"), ("mix10", "mix25", "mix50")):
        assert np.all(out["negative_" + a] + 1e-9 >= out["negative_" + b])
    return out


def fit(head, features, t):
    if head == "blend":
        return F.normalize(features.mean(2), dim=2) + t
    return ridge(features, t)


def query_weights(target, when, first):
    past = (when <= first).astype(float)
    assert past.sum() > 0
    balanced = 1 / np.bincount(target)[target].astype(float)
    return {
        "archive": np.full(len(target), 1 / len(target)),
        "past": past / past.sum(),
        "balanced": balanced / balanced.sum(),
    }


@torch.inference_mode()
def evaluate(name, device, source=ROOT):
    with np.load(source / (name + "-emb.npz")) as f:
        y, period, tr, rm = [f[k] for k in ("y", "period", "train", "remove")]
        x, t = [torch.as_tensor(f[k], device=device) for k in ("x", "t")]
        labels = f["labels"].tolist()
        sn = float(f["sim"].max())
        nmatch = int(f["exact"].sum())
    assert not np.any(tr & rm)
    test = ~tr & ~rm
    q = y[test]
    z = x[torch.as_tensor(test, device=device)]
    periods = sorted(np.unique(period[tr]))
    assert len(periods) == (10 if name == "clear" else 4)
    assert np.all(np.diff(periods) == 1)
    assert len(np.unique(q)) == len(labels)
    audit = []
    for i, c in enumerate(labels):
        for p in np.unique(period):
            select = (period == p) & (y == i)
            audit.append(
                dict(
                    ds=name,
                    label=c,
                    period=p,
                    train=int((tr & select).sum()),
                    test=int((test & select).sum()),
                    removed=int((rm & select).sum()),
                )
            )
    print(
        name,
        len(q),
        "ordered query rows, exact",
        nmatch,
        "removed",
        rm.sum(),
        "largest cosine",
        sn,
        flush=True,
    )
    pieces = []
    for early, late in zip(periods[:-1], periods[1:]):
        scopes = query_weights(q, period[test], early)
        for k in [1, 2, 4]:
            seed = [20261218, NAMES.index(name), int(early), k]
            u, rnd = draws(tr, period, y, (early, late), k, seed)
            ux = x[torch.as_tensor(u, device=device)]
            rx = x[torch.as_tensor(rnd, device=device)]
            for head in ["blend", "ridge"]:
                refit = fit(head, ux, t) @ z.T
                f = refit.argmax(1).cpu().numpy()
                for sample, sub in [("ordered", ux[:, :, :k]), ("random", rx)]:
                    old = fit(head, sub, t) @ z.T
                    pred = {"old": old.argmax(1).cpu().numpy(), "refit": f}
                    for j in WEIGHTS:
                        pred["mix" + str(j)] = (
                            (refit * (1 - j / 100) + old * (j / 100))
                            .argmax(1)
                            .cpu()
                            .numpy()
                        )
                    # Resolve an exact number of edits on the fixed query archive.
                    # Do not consult the labels when choosing edits.
                    b = pred["old"]
                    m = pred["mix25"]
                    advantage = (
                        (
                            refit.amax(1)
                            - refit.gather(
                                1, torch.as_tensor(b[:, None, :], device=device)
                            ).squeeze(1)
                        )
                        .cpu()
                        .numpy()
                    )
                    rank = b.copy()
                    for row in range(len(rank)):
                        changed = np.flatnonzero(b[row] != f[row])
                        edit_count = np.count_nonzero(b[row] != m[row])
                        idx = advantage[row, changed].argsort(kind="stable")
                        selected = changed[idx[len(changed) - edit_count :]]
                        rank[row, selected] = f[row, selected]
                    assert np.array_equal((b != rank).sum(1), (b != m).sum(1))
                    pred["rank"] = rank
                    for scope, weights in scopes.items():
                        if scope != "archive" and sample != "ordered":
                            continue
                        d = summarize(pred, q, weights)
                        rows = dict(
                            ds=name,
                            early=early,
                            late=late,
                            k=k,
                            head=head,
                            partition=sample,
                            scope=scope,
                            n_nonzero=np.count_nonzero(weights),
                            draw=np.arange(REPS),
                        )
                        pieces.append(pd.DataFrame({**rows, **d}))
        print(name, early, "to", late, flush=True)
    df = pd.concat(pieces, ignore_index=True)
    assert len(df) == (len(periods) - 1) * 3 * 2 * 4 * REPS
    return df, pd.DataFrame(audit)


def combine(dest):
    frames = [pd.read_csv(dest / (name + "-draws.csv.gz")) for name in NAMES]
    d = pd.concat(frames, ignore_index=True)
    assert len(d) == 18432
    cols = ["ds", "scope", "partition", "early", "late", "k", "head", "draw"]
    assert not d.duplicated(cols).any()
    write_gz(d, dest / "dated-draws.csv.gz")
    counts = pd.concat([pd.read_csv(dest / (s + "-counts.csv")) for s in NAMES])
    counts.to_csv(dest / "dated-counts.csv", index=False)
    print(counts.groupby("ds")[["train", "test", "removed"]].sum().to_string())
    for x in frames:
        print(
            x.groupby(["ds", "scope", "partition"])[
                [
                    "old",
                    "refit",
                    "positive_refit",
                    "negative_refit",
                    "mix25",
                    "positive_mix25",
                    "negative_mix25",
                ]
            ]
            .mean()
            .round(3)
            .to_string()
        )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--names", nargs="+", default=list(NAMES), choices=NAMES)
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    parser.add_argument("--source", type=Path, default=ROOT)
    parser.add_argument("--dest", type=Path, default=OUT)
    parser.add_argument("--collect-only", action="store_true")
    args = parser.parse_args()
    args.dest.mkdir(parents=True, exist_ok=True)
    torch.backends.cuda.matmul.allow_tf32 = False
    if str(args.device).startswith("cuda"):
        torch.cuda.set_per_process_memory_fraction(0.16)
    if not args.collect_only:
        for name in args.names:
            d, counts = evaluate(name, args.device, args.source)
            write_gz(d, args.dest / (name + "-draws.csv.gz"))
            counts.to_csv(args.dest / (name + "-counts.csv"), index=False)
    if len(args.names) == len(NAMES):
        combine(args.dest)


if __name__ == "__main__":
    main()
