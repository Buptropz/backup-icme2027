"""Separate experiment. Interpolate earlier releases, force a common final classifier."""

import json

import numpy as np
import pandas as pd
import torch
from experiment import load, ridge
from fetch import DATASETS, HOME, MODELS
from torch.nn.functional import normalize as unit


@torch.inference_mode()
def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.backends.cuda.matmul.allow_tf32 = False
    excluded = json.loads((HOME / "results" / "exclude.json").read_text())
    output = []
    for net in MODELS[:3]:
        for ds in DATASETS:
            x, pool, z, q, t = load("feats", ds, net, device)
            keep = np.ones(len(q), bool)
            keep[excluded["feats--" + ds]] = False
            q, z = q[keep], z[keep]
            for draw in range(64):
                g = np.random.default_rng([20261216, DATASETS.index(ds), draw])
                ids = np.stack([g.choice(v, 8, replace=False) for v in pool])
                s = x[torch.tensor(ids, device=device)]
                ws = {"blend": [], "ridge": []}
                for k in [1, 2, 4, 8]:
                    ss = s[:, :k]
                    ws["blend"].append(unit(ss.mean(1), dim=1) + t)
                    ws["ridge"].append(ridge(ss[None], t)[0])
                for head, weights in ws.items():
                    a, b, c, d = weights
                    heads = list(weights)
                    for w in [0.1, 0.25, 0.5]:
                        b1 = (1 - w) * b + w * a
                        c1 = (1 - w) * c + w * b1
                        heads.extend([b1, c1])
                    hits = ((torch.stack(heads) @ z.T).argmax(1) == q).cpu().numpy()
                    for index, lam in enumerate([0, 10, 25, 50]):
                        seq = (
                            hits[[0, 1, 2, 3]]
                            if not index
                            else hits[[0, 2 + 2 * index, 3 + 2 * index, 3]]
                        )
                        losses = seq[:-1] & ~seq[1:]
                        a1, a2, a4, a8 = seq.mean(1) * 100
                        n12, n24, n48 = losses.mean(1) * 100
                        total = n12 + n24 + n48
                        direct = (seq[0] & ~seq[-1]).mean() * 100
                        excess = total - direct
                        assert excess >= -1.0e-10
                        output.append(
                            dict(
                                ds=ds,
                                net=net,
                                head=head,
                                draw=draw,
                                weight=lam,
                                a1=a1,
                                a2=a2,
                                a4=a4,
                                a8=a8,
                                n12=n12,
                                n24=n24,
                                n48=n48,
                                total=total,
                                direct=direct,
                                excess=excess,
                                intermediate=(a2 + a4) / 2,
                            )
                        )
            print(net, ds, flush=True)
    df = pd.DataFrame(output)
    df.to_csv(
        HOME / "results" / "paths.csv.gz",
        index=False,
        float_format="%.9f",
        compression={"method": "gzip", "mtime": 0},
    )
    print(df.groupby(["head", "weight"]).mean(numeric_only=True).round(3).to_string())


if __name__ == "__main__":
    main()
