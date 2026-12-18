"""Stress test the pooled bound after excluding high-similarity queries."""

import json

import numpy as np
import pandas as pd
import torch
from experiment import load
from fetch import CACHE, DATASETS, HOME, MODELS
from frontier import histogram, intercept, needed
from measure import lower

THRESHOLDS = (1.01, 0.999, 0.995, 0.98)


@torch.inference_mode()
def similarity(ds, device):
    best = None
    for net in MODELS:
        x, _, z, _, _ = load("feats", ds, net, device)
        current = torch.cat([(b @ x.T).amax(dim=1) for b in z.split(512)]).cpu().numpy()
        best = current if best is None else np.maximum(best, current)
    return best


def main():
    torch.backends.cuda.matmul.allow_tf32 = False
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.15)
    ex = json.loads((HOME / "results/exclude.json").read_text())
    rows = []
    for ds in DATASETS:
        best = similarity(ds, device)
        retain = np.ones(len(best), dtype=bool)
        retain[ex["feats--" + ds]] = False
        print(
            ds, [(v, int((retain & (best >= v)).sum())) for v in THRESHOLDS], flush=True
        )
        for net in MODELS[:3]:
            for head in ("blend", "ridge"):
                for k in (1, 2, 4):
                    path = CACHE / "runs" / f"feats--{ds}--{net}--{k}--{head}.npz"
                    with np.load(path) as a:
                        counts, full, win, loss = [
                            a[t] for t in ["old", "full", "correct25", "lost25"]
                        ]
                    for v in THRESHOLDS:
                        mask = retain & (best < v)
                        n = mask.sum()
                        cnt = counts[:, mask]
                        p = cnt / 16
                        q = win[:, mask] / 16
                        neg = loss[:, mask].mean(1) / 16
                        s = (p * (1 - q)).mean()
                        lb = lower(cnt, 16, q.mean(1))
                        freq = histogram(cnt, 16).sum(0)
                        info = dict(
                            ds=ds,
                            net=net,
                            head=head,
                            k=k,
                            threshold=v,
                            n=n,
                            full=100 * full[:, mask].mean(),
                            acc=100 * q.mean(),
                            negative=100 * neg.mean(),
                            I=100 * (s - neg.mean()),
                            B=100 * (lb - neg).mean(),
                        )
                        info.update(
                            {"count" + str(j): int(b) for j, b in enumerate(freq)}
                        )
                        rows.append(info)
    t = pd.DataFrame(rows)
    t.to_csv(HOME / "results/similarity.csv", index=False, float_format="%.9f")
    print(summary(t).round(4).to_string(index=False))


def summary(t):
    results = []
    for threshold, d in t.groupby("threshold", sort=False):
        hist = d.filter(regex="^count[0-9]+$").to_numpy()
        c = intercept((hist / hist.sum(1)[:, None]).mean(0))[0]
        n = int(d.groupby("ds").n.first().sum())
        assert len(d) == 144
        results.append(
            dict(
                threshold=threshold,
                n=n,
                removed=59763 - n,
                accuracy=d.acc.mean(),
                negative=d.negative.mean(),
                I=d.I.mean(),
                B=d.B.mean(),
                wins=int((d.B > 0).sum()),
                required=100 * needed(c, d.negative.mean() / 100),
            )
        )
    return pd.DataFrame(results)


if __name__ == "__main__":
    main()
