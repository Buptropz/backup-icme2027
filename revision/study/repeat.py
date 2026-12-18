"""Independent, float64, CPU replication on an additional support sample.

The eight query archives are unchanged. Seeds, matrix construction, support
indexing, policy ranking and bound calculations are independent of the Torch
runners. This is a Monte Carlo check, not a second test population.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from fetch import CACHE, DATASETS, HOME, MODELS


def normalized(a):
    b = a.astype(np.float64, copy=False)
    return b / np.linalg.norm(b, axis=-1, keepdims=True)


def features(ds, net):
    loc = CACHE / "feats"

    def get(name):
        return np.load(loc / (ds + "__" + name), allow_pickle=False)

    x = normalized(get("train__" + net + ".feat.npy"))
    y = get("train.labels.npy")
    q = get("test.labels.npy")
    valid = np.ones(len(q), dtype=bool)
    valid[json.loads((HOME / "results/exclude.json").read_text())["feats--" + ds]] = (
        False
    )
    test = normalized(get("test__" + net + ".feat.npy")[valid])
    with get("text.npz") as text:
        t = normalized(text[net + "|ds"])
    groups = [np.flatnonzero(y == cls) for cls in range(len(t))]
    return x, groups, test, q[valid], t


def fit(s, t, head):
    histories, c, k, d = s.shape
    if head == "blend":
        return normalized(s.mean(axis=2)) + t
    w = []
    ids = np.eye(c).repeat(k, axis=0)
    for a in s:
        x = a.reshape(c * k, d)
        # Solve positive definite systems without forming a matrix inverse.
        if c * k <= d:
            lhs = x @ x.T
            lhs.flat[:: len(lhs) + 1] += 1
            solution = t.T + x.T @ np.linalg.solve(lhs, ids - x @ t.T)
        else:
            lhs = x.T @ x
            lhs.flat[:: len(lhs) + 1] += 1
            solution = np.linalg.solve(lhs, x.T @ ids + t.T)
        w.append(solution.T)
    return np.stack(w)


def predictions(w, z, chunk=2048):
    h, c, d = w.shape
    score = np.ascontiguousarray(w.reshape(h * c, d)).T
    result = []
    for start in range(0, len(z), chunk):
        raw = (z[start : start + chunk] @ score).reshape(-1, h, c)
        base, ref = raw[:, :-1], raw[:, -1]
        old = base.argmax(-1)
        full = ref.argmax(-1)
        mix = (base + 3 * ref[:, None, :]).argmax(-1)
        gap = ref.max(1)[:, None] - np.take_along_axis(ref, old, axis=1)
        result.append((old, full, mix, gap))
    old, full, mix, gap = [np.concatenate(v, axis=0).T for v in zip(*result)]
    # Start with stored labels. Edit only the largest positive gaps, giving
    # the earliest index tie priority for retention as in the policy runner.
    rank = old.copy()
    for i in range(h - 1):
        d0 = np.flatnonzero(old[i] != full)
        num = int(np.count_nonzero(old[i] != mix[i]))
        change = d0[gap[i, d0].argsort(kind="stable")[len(d0) - num :]]
        rank[i, change] = full[change]
    assert np.array_equal(np.sum(rank != old, 1), np.sum(mix != old, 1))
    return old, full, mix, rank


def metrics(pred, q):
    old, full, mix, rank = pred
    ok = old == q
    counts = ok.sum(0)
    mass = np.bincount(counts, minlength=17)
    p = counts / 16
    curve = np.cumsum(mass[::-1]) / len(q)
    assert len(mass) == 17
    out = {"old": 100 * ok.mean(), "edits": 100 * (mix != old).mean()}
    for label, answer in [("full", full), ("mix", mix), ("rank", rank)]:
        correct = answer == q
        a = correct.mean()
        n = (ok & ~correct).mean()
        pfix = (~ok & correct).mean()
        assert abs(a - ok.mean() + n - pfix) < 1.0e-10
        out[label + "_acc"] = 100 * a
        out[label + "_negative"] = 100 * n
        out[label + "_positive"] = 100 * pfix
        if label == "mix":
            swap = (p * (1 - correct.mean(0))).mean()
            # At accuracy a, put successes on the largest old probabilities.
            highest = np.arange(16, -1, -1) / 16
            placed = np.minimum(
                mass[::-1] / len(q), np.maximum(0, a - np.r_[0, curve[:-1]])
            )
            bound = p.mean() - highest @ placed
            assert bound <= swap + 1.0e-10
            out["I"] = 100 * (swap - n)
            out["B"] = 100 * (bound - n)
    out.update({"count" + str(i): int(num) for i, num in enumerate(mass)})
    return out


def run(ds, net, k, data, draws, seed):
    train, pool, z, q, t = data
    results = []
    for draw in range(draws):
        g = np.random.default_rng([seed, DATASETS.index(ds), k, draw])
        u = np.array([g.choice(row, 2 * k, replace=False) for row in pool])
        # Complementary samples are adjacent in the reference protocol.
        layout = g.random((8, len(pool), 2 * k)).argsort(axis=-1)
        sub = np.stack([np.take_along_axis(u, o, axis=1) for o in layout])
        sub = np.stack([sub[:, :, :k], sub[:, :, k:]], axis=1).reshape(16, len(pool), k)
        for head in ("blend", "ridge"):
            w = np.concatenate([fit(train[sub], t, head), fit(train[u][None], t, head)])
            m = metrics(predictions(w, z), q)
            results.append(dict(ds=ds, net=net, k=k, head=head, draw=draw, **m))
    return pd.DataFrame(results)


def main():
    opt = argparse.ArgumentParser()
    opt.add_argument("--seed", type=int, default=20261219)
    opt.add_argument("--draws", type=int, default=64)
    opt.add_argument("--nets", nargs="+", default=MODELS[:3])
    opt.add_argument("--datasets", nargs="+", default=DATASETS)
    opt.add_argument("--ks", nargs="+", type=int, default=[1, 2, 4])
    opt.add_argument("--dir", type=Path, default=CACHE / "repeat")
    a = opt.parse_args()
    start = time.time()
    a.dir.mkdir(exist_ok=True, parents=True)
    files = []
    for net in a.nets:
        for ds in a.datasets:
            inputs = features(ds, net)
            for k in a.ks:
                path = a.dir / f"{ds}--{net}--{k}--{a.draws}--{a.seed}.csv"
                files.append(path)
                if path.exists():
                    continue
                t = time.time()
                frame = run(ds, net, k, inputs, a.draws, a.seed)
                tmp = path.with_suffix(".part")
                frame.to_csv(tmp, index=False, float_format="%.9f")
                tmp.replace(path)
                print(
                    path.name,
                    "seconds",
                    round(time.time() - t, 2),
                    "total",
                    round(time.time() - start),
                    flush=True,
                )
    data = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    print(data.mean(numeric_only=True).iloc[:14].round(6).to_string())
    if a.draws == 64 and len(files) == 72 and a.seed == 20261219:
        assert len(data) == 9216
        data.to_csv(
            HOME / "results/repeat.csv.gz",
            float_format="%.9f",
            index=False,
            compression={"method": "gzip", "mtime": 0},
        )


if __name__ == "__main__":
    main()
