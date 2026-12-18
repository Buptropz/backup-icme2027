"""Support doubling. Per-query correctness histograms for every union draw."""

import argparse
import time
from pathlib import Path

import numpy as np
import torch
from fetch import CACHE, DATASETS, MODELS
from torch.nn.functional import normalize as unit

WEIGHTS = (10, 25, 50)


def load(group, ds, net, device):
    pre = str(CACHE / group / (ds + "__"))

    def arr(s):
        return np.load(pre + s, allow_pickle=False)

    def emb(v):
        assert np.isfinite(v).all() and np.min(np.linalg.norm(v, axis=1)) > 0.5
        return unit(torch.tensor(v, device=device, dtype=torch.float32), dim=1)

    x, z = [emb(arr(s + "__" + net + ".feat.npy")) for s in ("train", "test")]
    y, q = [arr(s + ".labels.npy") for s in ("train", "test")]
    c = int(y.max() + 1)
    assert x.shape[0] == len(y) and z.shape[0] == len(q)
    assert np.array_equal(np.unique(q), np.arange(c))
    pool = [np.where(y == j)[0] for j in range(c)]
    t = None
    if not net.startswith("DINO"):
        with arr("text.npz") as names:
            t = emb(names[net + "|ds"])
            assert t.shape == (c, x.shape[1])
    return x, pool, z, torch.tensor(q, device=device, dtype=torch.int64), t


def sample(pool, k, h, seed):
    """h/2 independent splits, each followed by its complement."""
    assert h % 2 == 0
    g = np.random.default_rng(seed)
    union = np.stack([g.choice(row, 2 * k, replace=False) for row in pool])
    j = g.random((h // 2, len(pool), 2 * k)).argsort(axis=-1)
    subs = (
        j.reshape(h // 2, len(pool), 2, k)
        .transpose(0, 2, 1, 3)
        .reshape(h, len(pool), k)
    )
    return union, subs


def ridge(s, t):
    # min_W ||X W - Y||_F^2 + ||W - T^T||_F^2. T holds one text per row.
    b, c, k, d = s.shape
    X = s.reshape(b, c * k, d)
    if c * k < d:
        Y = torch.eye(c, device=X.device).repeat_interleave(k, 0)
        A = X @ X.mT
        A.diagonal(dim1=1, dim2=2).add_(1)
        L = torch.linalg.cholesky(A)
        W = t.mT + X.mT @ torch.cholesky_solve(Y - X @ t.mT, L)
    else:
        A = X.mT @ X
        A.diagonal(dim1=1, dim2=2).add_(1)
        L = torch.linalg.cholesky(A)
        W = torch.cholesky_solve((s.sum(2) + t).mT, L)
    return W.mT.contiguous()


def gda(s, t):
    """Equal priors, single view, fixed unit coefficient on the visual term."""
    b, c, k, d = s.shape
    assert k > 1
    centers = s.mean(2)
    residual = (s - centers[:, :, None, :]).flatten(1, 2)
    gram = residual.mT @ residual
    diag = gram.diagonal(dim1=1, dim2=2)
    diag.add_(diag.sum(-1, keepdim=True) / (c * k - 1))
    w = d * torch.cholesky_solve(centers.mT, torch.linalg.cholesky(gram)).mT
    return w + 100 * t, -0.5 * (centers * w).sum(-1, keepdim=True)


def predict(z, q, weights, alphas, tip=None, chunk=3072, bias=None):
    # Output consists only of correctness bits, no selection uses test labels.
    w = weights
    b, c, d = w.shape
    parts = []
    for start in range(0, len(z), chunk):
        zz = z[start : start + chunk]
        target = q[start : start + chunk]
        if tip is None:
            logits = w @ zz.T
            if bias is not None:
                logits = logits + bias
        else:
            # cache kernel for each support image; one text per class.
            x, mask, t = tip
            sim = (x @ zz.T - 1).exp()
            logits = (mask @ sim).transpose(0, 1) + 100 * (t @ zz.T)
        new = logits[-1:]
        old = logits[:-1]
        rows = [logits.argmax(1) == target]
        for a in alphas:
            rows.append(
                (old * (a / 100.0) + new * (1.0 - a / 100.0)).argmax(1) == target
            )
        parts.append(torch.cat(rows, dim=0))
    return torch.cat(parts, dim=1)


def compress(bits, h, alphas):
    old = bits[:h].to(torch.int32)
    new = bits[h].to(torch.int32)
    rd = {"full": new, "old": old.sum(0)}
    m = 2
    while m < h:
        rd["sub" + str(m)] = old[:m].sum(0)
        m *= 2
    for i, a in enumerate(alphas):
        change = bits[(1 + i) * h + 1 : (2 + i) * h + 1].int()
        rd["correct" + str(a)] = change.sum(0)
        rd["lost" + str(a)] = (old * (1 - change)).sum(0)
    return torch.stack(list(rd.values())).to(torch.uint8).cpu().numpy(), list(rd)


@torch.inference_mode()
def run(data, ds, group, net, k, args):
    x, pool, z, q, t = data
    h = args.histories
    rows = {}
    names = None
    alphas = WEIGHTS if h <= 16 else ()
    for r in range(args.draws):
        u, idx = sample(pool, k, h, [20261215, DATASETS.index(ds), k, r])
        union = x[torch.as_tensor(u, device=x.device)]
        c = len(pool)
        j = torch.as_tensor(idx, device=x.device)
        sub = union[torch.arange(c, device=x.device)[None, :, None], j]
        means = torch.cat([sub.mean(2), union.mean(1, keepdim=False)[None]], 0)
        center = unit(means, dim=2)

        def save(key, w, tip=None, bias=None):
            nonlocal names
            bits = predict(z, q, w, alphas, tip, bias=bias)
            packed, names = compress(bits, h, alphas)
            rows.setdefault(key, []).append(packed)

        if "visual" in args.heads:
            save("visual", center)
        if t is not None:
            if "blend" in args.heads:
                save("blend", center + t)
            if "ridge" in args.heads:
                w = torch.cat([ridge(sub, t), ridge(union[None], t)])
                save("ridge", w)
            if "gda" in args.heads:
                ow, ob = gda(sub, t)
                nw, nb = gda(union[None], t)
                save("gda", torch.cat([ow, nw]), bias=torch.cat([ob, nb]))
            if "tip" in args.heads and net == "ViT-B-16":
                mask = torch.zeros((c, h + 1, 2 * k), device=x.device)
                mask[:, :h].scatter_(2, j.transpose(0, 1), 1)
                mask[:, h] = 1
                save("tip", center, (union, mask, t))
    return {
        key: {name: a for name, a in zip(names, np.stack(vals, axis=1))}
        for key, vals in rows.items()
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--draws", type=int, default=64)
    p.add_argument("--histories", type=int, default=16)
    p.add_argument("--datasets", nargs="+", default=DATASETS)
    p.add_argument("--nets", nargs="+", default=MODELS)
    p.add_argument("--groups", nargs="+", default=["feats", "feats_coop"])
    p.add_argument("--heads", nargs="+", default=["visual", "blend", "ridge", "tip"])
    p.add_argument("--ks", type=int, nargs="+")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--out", type=Path, default=CACHE / "runs")
    args = p.parse_args()
    if str(args.device).startswith("cuda"):
        torch.cuda.set_per_process_memory_fraction(0.19)
    args.out.mkdir(parents=True, exist_ok=True)
    torch.backends.cuda.matmul.allow_tf32 = False
    assert 1 < args.histories < 256 and args.histories % 2 == 0
    print(args, flush=True)
    start = time.time()
    for group in args.groups:
        for net in args.nets:
            if group == "feats_coop" and net != "ViT-B-16":
                continue
            for ds in args.datasets:
                data = load(group, ds, net, args.device)
                for k in args.ks or ([1, 2, 4] if group == "feats" else [1, 2, 4, 8]):
                    prefix = f"{group}--{ds}--{net}--{k}--"
                    expected = [
                        s
                        for s in args.heads
                        if (s == "visual" or not net.startswith("DINO"))
                        and (s != "tip" or net == "ViT-B-16")
                    ]
                    if all(
                        (args.out / (prefix + s + ".npz")).exists() for s in expected
                    ):
                        continue
                    startk = time.time()
                    results = run(data, ds, group, net, k, args)
                    for head, rec in results.items():
                        f = args.out / (prefix + head + ".npz")
                        tmp = f.with_suffix(".tmp.npz")
                        np.savez_compressed(tmp, h=args.histories, **rec)
                        tmp.replace(f)
                    print(
                        prefix,
                        round(time.time() - startk, 2),
                        "s",
                        round(time.time() - start),
                        "s total",
                        flush=True,
                    )


if __name__ == "__main__":
    main()
