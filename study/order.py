"""Sensitivity to class-wise annotation order. Uses the same final set for all policies."""

import json

import numpy as np
import pandas as pd
import torch
from experiment import load, predict, ridge
from fetch import DATASETS, HOME
from measure import lower
from torch.nn.functional import normalize as unit


@torch.inference_mode()
def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.backends.cuda.matmul.allow_tf32 = False
    rows = []
    h = 16
    net = "ViT-B-16"
    excludes = json.loads((HOME / "results" / "exclude.json").read_text())
    for name in DATASETS:
        x, pool, z, q, t = load("feats", name, net, device)
        keep = np.ones(len(q), bool)
        keep[excludes["feats--" + name]] = False
        q, z = q[keep], z[keep]
        c = len(pool)
        for k in [1, 2, 4]:
            for r in range(32):
                g = np.random.default_rng([20261217, DATASETS.index(name), k, r])
                ids = np.stack([g.choice(v, 2 * k, replace=False) for v in pool])
                u = x[torch.as_tensor(ids, device=device)]
                scores = u @ t.T
                cls = torch.arange(c, device=device)
                v = scores[cls, :, cls]
                scores[cls, :, cls] = -torch.inf
                margin = (v - scores.amax(2)).cpu().numpy()
                ranking = np.argsort(-margin, axis=1, kind="stable")
                random = g.random((h, c, 2 * k)).argsort(axis=-1)[:, :, :k]
                coin = g.random((h, c, 1))
                for bias in [0.0, 0.5, 0.9, 1.0, -0.5, -0.9, -1.0]:
                    canonical = ranking[:, :k] if bias >= 0 else ranking[:, k:]
                    idx = np.where(coin < abs(bias), canonical[None], random)
                    # Sorting cancels summation-order differences for identical subsets.
                    sub = u[
                        cls[None, :, None],
                        torch.as_tensor(np.sort(idx, axis=-1), device=device),
                    ]
                    centers = torch.cat([sub.mean(2), u.mean(1)[None]], 0)
                    for name_head, weights in [
                        ("blend", unit(centers, dim=2) + t),
                        ("ridge", torch.cat([ridge(sub, t), ridge(u[None], t)])),
                    ]:
                        bits = predict(z, q, weights, [25]).cpu().numpy()
                        old = bits[:h]
                        full = bits[h]
                        matched = bits[h + 1 :]
                        ct = old.sum(0)
                        p = ct / h
                        acc = matched.mean()
                        lost = (old & ~matched).mean()
                        shuffled = (p * (1 - matched.mean(0))).mean()
                        floor = lower(ct[None], h, np.array([acc]))[0]
                        var = (p * (1 - p)).mean()
                        assert (
                            shuffled - lost <= var + 1.0e-10
                            and shuffled >= floor - 1.0e-10
                        )
                        if abs(bias) == 1:
                            assert abs(shuffled - lost) < 1.0e-10 and var == 0
                        rec = dict(
                            old=p.mean(),
                            full=full.mean(),
                            refit=(p * (1 - full)).mean(),
                            acc=acc,
                            neg=lost,
                            swap=shuffled,
                            effect=shuffled - lost,
                            bound=floor,
                            below=floor - lost,
                            variance=var,
                        )
                        rows.append(
                            dict(
                                ds=name,
                                k=k,
                                draw=r,
                                head=name_head,
                                bias=bias,
                                **{i: 100 * a for i, a in rec.items()},
                            )
                        )
        print(name, flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(
        HOME / "results" / "order.csv.gz",
        index=False,
        float_format="%.9f",
        compression={"method": "gzip", "mtime": 0},
    )
    print(df.groupby("bias").mean(numeric_only=True).round(4).to_string())


if __name__ == "__main__":
    main()
