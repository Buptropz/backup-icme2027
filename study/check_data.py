"""Verify split dimensions and exact train/test feature overlap. No images used."""

import json
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd
from fetch import CACHE, DATASETS, HOME, MODELS


def inspect(root, ds, net, exclude):
    pre = str(CACHE / root / (ds + "__"))

    def raw(s):
        return np.load(pre + s, allow_pickle=False, mmap_mode="r")

    meta = [
        json.loads(Path(pre + s + ".meta.json").read_text()) for s in ("train", "test")
    ]
    assert meta[0]["classnames"] == meta[1]["classnames"]
    y, q = [raw(s + ".labels.npy") for s in ("train", "test")]
    z = [raw(s + "__" + net + ".feat.npy") for s in ("train", "test")]

    def signs(x):
        return {sha256(np.ascontiguousarray(row)).digest() for row in np.asarray(x)}

    a, b = map(signs, z)
    t = len(a & b)
    matches = [
        i
        for i, row in enumerate(np.asarray(z[1]))
        if sha256(np.ascontiguousarray(row)).digest() in a
    ]
    exclude.setdefault(root + "--" + ds, set()).update(matches)
    return dict(
        group=root,
        ds=ds,
        net=net,
        classes=len(set(q)),
        train=len(y),
        test=len(q),
        smallest_pool=np.bincount(y).min(),
        dim=z[0].shape[1],
        overlap=t,
        dup_train=len(y) - len(a),
        dup_test=len(q) - len(b),
    )


def main():
    out = HOME / "results"
    out.mkdir(exist_ok=True)
    exclude = {}
    df = pd.DataFrame(
        [
            inspect(g, d, n, exclude)
            for g in ["feats", "feats_coop"]
            for d in DATASETS
            for n in (MODELS if g == "feats" else MODELS[:1])
        ]
    )
    exclude = {k: sorted(v) for k, v in exclude.items()}
    (out / "exclude.json").write_text(json.dumps(exclude, indent=2) + "\n")
    df["n_removed"] = [len(exclude[g + "--" + d]) for g, d in zip(df.group, df.ds)]
    df["retained"] = df["test"] - df["n_removed"]
    df.to_csv(out / "data-check.csv", index=False)
    print(df[(df.overlap > 0) | (df.net == "ViT-B-16")].to_string(index=False))


if __name__ == "__main__":
    main()
