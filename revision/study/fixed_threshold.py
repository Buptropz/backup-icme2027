"""A fresh sample for one fixed threshold under uniform random support splits.

Each draw is shared across the six classifier/encoder combinations. Only the
6144 independent draw averages enter the product. All values are fractions
until the last conversion to percentages. Summary mode needs no GPU or Torch.
"""
import argparse
import json
import time

import numpy as np
import pandas as pd
from fetch import CACHE, DATASETS, HOME, MODELS

SEED, REPEATS, H, J = 20261220, 256, 16, 7
THRESHOLD = J / H
GAMMA, ALPHA = 0.3, 0.05
BASE = HOME / "results"
RECORD = BASE / "fixed-threshold.csv.gz"
KEYS = ["ds", "k", "draw"]
HEADS = ("blend", "ridge")


def lower_limit(z, gamma=GAMMA, alpha=ALPHA):
    """Fixed-sample lower limit on the average expectation of independent z_i.

    For nonnegative W_i=1+gamma*z_i the expectation of prod W_i is at
    most (1+gamma*mean E[z_i])**m by independence and AM-GM. Apply Markov.
    """
    z = np.asarray(z, dtype=float)
    if not (z.ndim == 1 and len(z) > 0 and 0 < alpha < 1 and gamma > 0):
        raise ValueError("Invalid input to product bound")
    if not np.all(1 + gamma * z > 0):
        raise ValueError("Each factor must be strictly positive")
    return np.expm1(np.log1p(gamma * z).mean() + np.log(alpha) / len(z)) / gamma


def summarize():
    d = pd.read_csv(RECORD)
    assert len(d) == 144 * REPEATS
    assert not d.duplicated(KEYS + ["net", "head"]).any()
    assert set(d.ds) == set(DATASETS) and set(d.k) == {1, 2, 4}
    assert set(d.draw) == set(range(REPEATS))
    assert set(d.net) == set(MODELS[:3]) and set(d["head"]) == set(HEADS)
    assert (d.groupby(KEYS).size() == 6).all()
    assert (d.groupby("ds").n.nunique() == 1).all()
    assert d.groupby("ds").n.first().sum() == 59763
    assert d.refit_ok.between(0, d.n).all()
    assert d.capped_hits.between(0, d.n * J).all()
    assert d.lost.between(0, d.n * H).all()
    assert (d.capped_hits * H >= J * d.lost).all()
    d["refit"] = d.refit_ok / d.n
    d["negative"] = d.lost / (d.n * H)
    d["intercept"] = d.capped_hits / (d.n * H)
    d["required_fixed"] = (d.intercept - d.negative) / THRESHOLD
    d["difference"] = d.required_fixed - d.refit
    assert d.difference.between(-1 / THRESHOLD, 1).all()
    fields = ["refit", "negative", "intercept", "required_fixed", "difference"]
    blocks = d.groupby(KEYS)[fields].mean()
    x = blocks.difference.to_numpy()
    assert len(x) == 8 * 3 * REPEATS
    report = (blocks.mean() * 100).to_dict()
    report["lower95"] = 100 * lower_limit(x)
    within = blocks.groupby(level=["ds", "k"]).difference.var()
    report["mcse"] = 100 * np.sqrt(within.sum() / REPEATS) / len(within)
    assert report["lower95"] <= report["difference"]
    frame = pd.Series(report, name="percentage_or_pp")
    print("Independent support units", len(x), "Fixed threshold", THRESHOLD)
    print(frame.to_string(float_format=lambda x: f"{x:.9f}"))
    frame.to_csv(BASE / "fixed-threshold-summary.csv", float_format="%.9f")

    # Descriptive contributions at the one frozen threshold. Only the
    # aggregate receives a confidence limit.
    from report import NAMES, save_tex
    by_ds = blocks.groupby(level="ds").mean() * 100
    by_ds.to_csv(BASE / "fixed-by-dataset.csv", float_format="%.9f")
    cols = ["refit", "negative", "required_fixed", "difference"]
    rows = [[NAMES[key]] + list(row) for key, row in by_ds[cols].iterrows()]
    rows.append([r"\midrule All"] + [report[col] for col in cols])
    save_tex("fixed-by-dataset", rows)


def sufficient(bits, n):
    # Input rows are H old classifiers, one full refit and H interpolations.
    assert bits.shape == (2 * H + 1, n)
    old = bits[:H]
    successes = old.sum(0)
    clipped = np.minimum(successes, J).sum()
    lost = (old & ~bits[H + 1 :]).sum()
    return int(bits[H].sum()), int(clipped), int(lost)


def sample_all(device):
    import torch
    from experiment import load, predict, ridge, sample
    from torch.nn.functional import normalize

    completed = CACHE / "fixed-threshold"
    completed.mkdir(exist_ok=True, parents=True)
    torch.backends.cuda.matmul.allow_tf32 = False
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    if str(device).startswith("cuda"):
        torch.cuda.set_per_process_memory_fraction(0.12)
        print("GPU", torch.cuda.get_device_name(), flush=True)
    excluded = json.loads((BASE / "exclude.json").read_text())
    columns = KEYS + ["net", "head", "n", "refit_ok", "capped_hits", "lost"]
    parts = []
    start = time.time()
    with torch.inference_mode():
        for net in MODELS[:3]:
            for di, ds in enumerate(DATASETS):
                x, pool, z, q, t = load("feats", ds, net, device)
                keep = np.ones(len(q), dtype=bool)
                keep[excluded["feats--" + ds]] = False
                c = len(pool)
                select = torch.arange(c, device=device)[None, :, None]
                n = int(keep.sum())
                for k in (1, 2, 4):
                    dst = completed / f"{ds}--{net}--{k}--{REPEATS}--{SEED}.csv"
                    parts.append(dst)
                    if dst.is_file():
                        continue
                    rows = []
                    for r in range(REPEATS):
                        u, j = sample(pool, k, H, [SEED, di, k, r])
                        union = x[torch.as_tensor(u, device=device)]
                        sub = union[select, torch.as_tensor(j, device=device)]
                        for head in HEADS:
                            if head == "blend":
                                centers = torch.cat([sub.mean(2), union.mean(1)[None]])
                                w = normalize(centers, dim=2) + t
                            else:
                                w = torch.cat([ridge(sub, t), ridge(union[None], t)])
                            bits = predict(z, q, w, [25]).cpu().numpy()[:, keep]
                            rows.append(
                                [ds, k, r, net, head, n, *sufficient(bits, n)]
                            )
                    temp = dst.with_suffix(".part")
                    pd.DataFrame(rows, columns=columns).to_csv(temp, index=False)
                    temp.replace(dst)
                    print(len(parts), "/ 72", dst.name, "seconds",
                          round(time.time() - start), flush=True)
    df = pd.concat([pd.read_csv(f) for f in parts], ignore_index=True)
    df.to_csv(RECORD, index=False, compression={"method": "gzip", "mtime": 0})


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--fit", action="store_true")
    p.add_argument("--device")
    a = p.parse_args()
    if a.fit:
        sample_all(a.device)
    summarize()
