"""NumPy float64 spot check that does not call the Torch classifiers or histogram code."""

import itertools
import json

import numpy as np
import pandas as pd
from fetch import CACHE, DATASETS, HOME


def normalize(x):
    v = x.astype(np.float64)
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def reference(s, t, z, model):
    c, k, d = s.shape
    if model == "blend":
        return z @ (t + normalize(s.mean(1))).T
    x = np.vstack(s)
    y = np.eye(c).repeat(k, axis=0)
    head = np.linalg.solve(x.T @ x + np.eye(d), x.T @ y + t.T)
    return z @ head


def main():
    folder = HOME / "results"
    data = pd.read_csv(folder / "main-draws.csv.gz")
    ex = json.loads((folder / "exclude.json").read_text())
    output = []
    for name, encoder, k, draw in [
        ("dtd", "ViT-B-16", 1, 0),
        ("flowers", "ViT-B-16", 2, 31),
        ("aircraft", "SigLIP2-B-16", 4, 63),
        ("cars", "ViT-B-16", 4, 15),
        ("eurosat", "ViT-L-14", 2, 11),
    ]:
        p = str(CACHE / "feats" / (name + "__"))

        def read(file, directory=p):
            return np.load(directory + file, allow_pickle=False)

        train_y = read("train.labels.npy")
        train = normalize(read("train__" + encoder + ".feat.npy"))
        keep = np.ones(len(read("test.labels.npy")), bool)
        keep[ex["feats--" + name]] = False
        test_y = read("test.labels.npy")[keep]
        test = normalize(read("test__" + encoder + ".feat.npy")[keep])
        with read("text.npz") as f:
            text = normalize(f[encoder + "|ds"])
        rng = np.random.default_rng([20261215, DATASETS.index(name), k, draw])
        union = np.array(
            [
                rng.choice(np.where(train_y == c)[0], 2 * k, replace=False)
                for c in range(len(text))
            ]
        )
        ordering = rng.random((8, len(text), 2 * k)).argsort(axis=2)
        supports = []
        for layout in ordering:
            chosen = np.take_along_axis(union, layout, axis=1)
            supports.extend([train[chosen[:, :k]], train[chosen[:, k:]]])
        for head in ["blend", "ridge"]:
            refit = reference(train[union], text, test, head)
            old = []
            new = []
            for s in supports:
                base = reference(s, text, test, head)
                old.append(base.argmax(1) == test_y)
                new.append((0.25 * base + 0.75 * refit).argmax(1) == test_y)
            old, new = np.array(old), np.array(new)
            correct = refit.argmax(1) == test_y
            cross = np.mean([np.mean(a & ~b) for a, b in itertools.product(old, new)])
            p1 = old.mean(0)
            grid = np.arange(17) / 16
            lb = max(np.minimum(p1, x).mean() - x * new.mean() for x in grid)
            estimates = dict(
                old=old.mean(),
                full=correct.mean(),
                loss=(old & ~correct).mean(),
                neg25=(old & ~new).mean(),
                acc25=new.mean(),
                rand25=cross,
                floor25=lb,
            )
            row = data[
                (data.group == "feats")
                & (data.ds == name)
                & (data.k == k)
                & (data.net == encoder)
                & (data.draw == draw)
                & (data["head"] == head)
            ].iloc[0]
            for col, est in estimates.items():
                val = 100 * est
                output.append(
                    dict(
                        ds=name,
                        net=encoder,
                        k=k,
                        draw=draw,
                        head=head,
                        metric=col,
                        reference=val,
                        record=row[col],
                        abs_pp=abs(val - row[col]),
                    )
                )
        print(name, flush=True)
    df = pd.DataFrame(output)
    print(df.groupby("metric").abs_pp.max().to_string())
    assert df.abs_pp.max() < 0.05
    df.to_csv(folder / "cpu-verification.csv", index=False, float_format="%.9f")


if __name__ == "__main__":
    main()
