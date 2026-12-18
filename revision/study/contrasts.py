"""Matched comparisons on the same support draws, predecessors and queries.

The first 16 of 64 histories reproduce the main sequence. All policy choices
use scores or predictions, never the target vector. Chunking bounds device use.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from experiment import load, ridge, sample
from fetch import CACHE, DATASETS, HOME, MODELS
from measure import lower
from torch.nn.functional import normalize

SIZES = (2, 4, 8, 16, 32, 64)
RATES = (10, 25, 50)
EDIT_RATES = (50, 75, 90)
KEYS = ["ds", "net", "k", "head", "draw"]
OUT = HOME / "results"


def retain_low_margin(margin, rate):
    n = len(margin)
    keep = np.zeros(n, dtype=bool)
    keep[np.argsort(margin, kind="stable")[: n * rate // 100]] = True
    return keep


def limit_changes(old, full, mixed, gaps, allowed_pct=None):
    # When old and refit agree their convex score mixture must also agree.
    # The per-history number of allowed edits can be read without labels.
    disagreement = old != full
    total = disagreement.sum(1)
    budget = (
        (old != mixed).sum(1) if allowed_pct is None else (total * allowed_pct) // 100
    )
    keep_count = total - budget
    assert (keep_count >= 0).all()
    rank = np.where(disagreement, gaps, np.inf).argsort(axis=1, kind="stable")
    keep = np.empty_like(disagreement)
    np.put_along_axis(
        keep, rank, np.arange(old.shape[1])[None, :] < keep_count[:, None], axis=1
    )
    chosen = np.where(keep, old, full)
    assert np.array_equal((chosen != old).sum(1), budget)
    return chosen


def flips(old_correct, pred, target):
    good = pred == target
    n = (old_correct & ~good).mean()
    p = (~old_correct & good).mean()
    return 100 * good.mean(), 100 * n, 100 * p


def panel_rows(old, mix, tally=None):
    # Compute all nested counts from the same predictions and image set.
    oldcum = np.cumsum(old, axis=0, dtype=np.uint8)
    mixcum = np.cumsum(mix, axis=0, dtype=np.uint8)
    lostcum = np.cumsum(old & ~mix, axis=0, dtype=np.uint8)
    result = []
    for h in SIZES:
        cnt = oldcum[h - 1]
        if tally is not None:
            tally[h] += np.bincount(cnt, minlength=h + 1)
        p = cnt / h
        q = mixcum[h - 1] / h
        n = lostcum[h - 1].mean() / h
        a = q.mean()
        sw = np.mean(p * (1 - q))
        lb = lower(cnt[None], h, np.array([a]))[0]
        v = np.mean(p * (1 - p))
        assert sw + 1e-12 >= lb and sw - n <= v + 1e-12
        result.append(
            [h] + [100 * z for z in (p.mean(), a, n, sw, lb, sw - n, lb - n, v)]
        )
    return np.asarray(result)


def labels(z, w, chunk):
    # w has 64 predecessor heads followed by one common refit.
    # No test labels enter this function.
    keep = []
    for zz in z.split(chunk):
        s = w @ zz.T
        old, new = s[:-1], s[-1]
        before = old.argmax(1)
        refit = new.argmax(0)
        mixed = (0.75 * new + 0.25 * old).argmax(1)
        top = new.topk(2, dim=0).values
        margin = top[0] - top[1]
        gaps = top[0] - torch.gather(new, 0, before[:16])
        keep.append([v.cpu().numpy() for v in (before, refit, mixed, margin, gaps)])
    return [np.concatenate(v, axis=-1) for v in zip(*keep)]


def analyze(z, w, q0, allowed, chunk, tally):
    old, ref, mixed, margin, gaps = [item[..., allowed] for item in labels(z, w, chunk)]
    q = q0[allowed]
    panels = panel_rows(old == q, mixed == q, tally)
    old = old[:16]
    mixed = mixed[:16]
    eligible = old == q
    # rank image-level uncertainty for the common refit
    rules = {"refit": ref, "mix25": mixed}
    for frac in RATES:
        k = retain_low_margin(margin, frac)
        rules["defer" + str(frac)] = np.where(k, old, ref)
    rules["same_edits"] = limit_changes(old, ref, mixed, gaps)
    for rate in EDIT_RATES:
        rules["edit" + str(rate)] = limit_changes(old, ref, mixed, gaps, rate)
    policies = []
    for key, pred in rules.items():
        a, n, p = flips(eligible, pred, q)
        edits = 100 * (pred != old).mean()
        assert abs(a - np.mean(eligible) * 100 - p + n) < 1.0e-8
        policies.append([key, a, n, p, edits])
    return panels, policies


@torch.inference_mode()
def run(ds, net, k, data, args, allowed):
    x, pool, z, q, t = data
    c = len(pool)
    target = q.cpu().numpy()
    panels, records = [], []
    counts = {
        head: {h: np.zeros(h + 1, dtype=np.int64) for h in SIZES}
        for head in ("blend", "ridge")
    }
    for r in range(args.draws):
        u, j = sample(pool, k, 64, [20261215, DATASETS.index(ds), k, r])
        union = x[torch.as_tensor(u, device=x.device)]
        j = torch.as_tensor(j, device=x.device)
        sub = union[torch.arange(c, device=x.device)[None, :, None], j]
        for head in ("blend", "ridge"):
            if head == "blend":
                means = torch.cat([sub.mean(2), union.mean(1)[None]], 0)
                w = normalize(means, dim=2) + t
            else:
                w = torch.cat([ridge(sub, t), ridge(union[None], t)])
            a, b = analyze(z, w, target, allowed, args.chunk, counts[head])
            key = [ds, net, k, head, r]
            panels.extend(key + [int(row[0])] + list(row[1:]) for row in a)
            records.extend(key + row for row in b)
        if args.pause:
            time.sleep(args.pause)
    hist = []
    for head in counts:
        for h, tally in counts[head].items():
            assert tally.sum() == allowed.sum() * args.draws
            hist.append([ds, net, k, head, h] + list(np.pad(tally, (0, 64 - h))))
    return panels, records, hist


def write_gz(d, f):
    d.to_csv(
        f, index=False, float_format="%.9f", compression={"method": "gzip", "mtime": 0}
    )


def collect(directory):
    frames = []
    for typ in ("panels", "policies"):
        files = sorted(directory.glob(typ + "--*.csv.gz"))
        d = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
        expected = len(SIZES) if typ == "panels" else 3 + len(EDIT_RATES) + len(RATES)
        assert (
            len(d) == 64 * 144 * expected
            and not d.duplicated(KEYS + ["h" if typ == "panels" else "rule"]).any()
        )
        write_gz(d, OUT / (typ + ".csv.gz"))
        frames.append(d)
    panels, rules = frames
    hist = pd.concat(
        [pd.read_csv(f) for f in sorted(directory.glob("hist--*.csv.gz"))],
        ignore_index=True,
    )
    assert len(hist) == 144 * 6 and not hist.duplicated(KEYS[:-1] + ["h"]).any()
    write_gz(hist, OUT / "panel-counts.csv.gz")
    orig = pd.read_csv(OUT / "main-draws.csv.gz")
    orig = orig[(orig.group == "feats") & orig["head"].isin(["blend", "ridge"])]
    m = orig.merge(
        panels[panels.h == 16], on=KEYS, suffixes=("", "_repeat"), validate="1:1"
    )
    assert len(m) == 9216
    print("16-history maximum absolute difference by draw (pp)")
    for i, j in [
        ("old", "old_repeat"),
        ("acc25", "acc"),
        ("neg25", "negative"),
        ("below25", "B"),
        ("effect25", "I"),
    ]:
        residual = (m[i] - m[j]).abs()
        print(i, j, residual.max(), residual.mean())
        assert residual.mean() < 0.001
    print(panels.groupby("h")[["acc", "negative", "I", "B"]].mean().to_string())
    print(
        rules.groupby("rule")[["acc", "negative", "positive", "edits"]]
        .mean()
        .to_string()
    )


def main():
    opt = argparse.ArgumentParser()
    opt.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    opt.add_argument("--datasets", nargs="+", default=DATASETS)
    opt.add_argument("--nets", nargs="+", default=MODELS[:3])
    opt.add_argument("--draws", type=int, default=64)
    opt.add_argument("--chunk", type=int, default=3072)
    opt.add_argument("--ks", type=int, nargs="+", default=[1, 2, 4])
    opt.add_argument("--dir", type=Path, default=CACHE / "contrasts")
    opt.add_argument("--pause", type=float, default=0.0)
    opt.add_argument("--collect-only", action="store_true")
    args = opt.parse_args()
    if args.collect_only:
        collect(args.dir)
        return
    args.dir.mkdir(exist_ok=True, parents=True)
    torch.backends.cuda.matmul.allow_tf32 = False
    if str(args.device).startswith("cuda"):
        torch.cuda.set_per_process_memory_fraction(0.16)
        print("GPU", torch.cuda.get_device_name(), flush=True)
    print(args, flush=True)
    excluded = json.loads((OUT / "exclude.json").read_text())
    start = time.time()
    for net in args.nets:
        for ds in args.datasets:
            data = load("feats", ds, net, args.device)
            allowed = np.ones(len(data[3]), dtype=bool)
            allowed[excluded["feats--" + ds]] = False
            for k in args.ks:
                tail = f"--{ds}--{net}--{k}.csv.gz"
                targets = [
                    args.dir / (prefix + tail)
                    for prefix in ["panels", "policies", "hist"]
                ]
                if all(p.is_file() for p in targets):
                    continue
                panel, pol, hist = run(ds, net, k, data, args, allowed)
                for p, rows, cols in zip(
                    targets,
                    [panel, pol, hist],
                    [
                        ["h", "old", "acc", "negative", "swap", "bound", "I", "B", "V"],
                        ["rule", "acc", "negative", "positive", "edits"],
                        ["h"] + ["count" + str(i) for i in range(65)],
                    ],
                ):
                    tmp = p.with_suffix(".part")
                    write_gz(
                        pd.DataFrame(
                            rows, columns=(KEYS[:-1] if rows is hist else KEYS) + cols
                        ),
                        tmp,
                    )
                    tmp.replace(p)
                peak = (
                    torch.cuda.max_memory_allocated() / 2**20
                    if str(args.device).startswith("cuda")
                    else 0
                )
                print(
                    tail,
                    "seconds",
                    round(time.time() - start),
                    "peak MB",
                    round(peak),
                    flush=True,
                )
    if (
        args.draws == 64
        and args.datasets == DATASETS
        and args.nets == MODELS[:3]
        and args.ks == [1, 2, 4]
    ):
        collect(args.dir)


if __name__ == "__main__":
    main()
