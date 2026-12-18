"""Verify the two selected, contrasting CCT examples in the paper.

Both frames are unmodified Caltech Camera Traps photos by Erin Boydston.
Data source https://lila.science/datasets/caltech-camera-traps
CDLA-Permissive-1.0 https://cdla.dev/permissive-1-0/
"""

import json
import shutil
from zipfile import ZipFile

import numpy as np
import pandas as pd
from camera import PHOTOS, hashed
from dated import ROOT, draws
from fetch import HOME

CASES = [
    ("bobcat", "5971f831-23d2-11e8-a6a3-ec086b02610b.jpg"),
    ("coyote", "599be832-23d2-11e8-a6a3-ec086b02610b.jpg"),
]


def main():
    with np.load(ROOT / "camera-emb.npz") as d:
        x, y, t, tr, period, labels, remove = [
            d[key] for key in ("x", "y", "t", "train", "period", "labels", "remove")
        ]
    meta = json.loads((ROOT / "camera.json").read_text())
    with ZipFile(ROOT / "cct.zip") as z:
        rights = {
            r["file_name"]: r["rights_holder"]
            for r in json.loads(z.read(z.namelist()[0]))["images"]
        }
    k = 2
    support = draws(tr, period, y, (2012, 2013), k, [20261218, 1, 2012, k])[0][0]

    def scores(idx):
        mean = x[idx].mean(1)
        return x @ (t + mean / np.linalg.norm(mean, axis=1, keepdims=True)).T

    old = scores(support[:, :k])
    full = scores(support)
    mix = 0.75 * full + 0.25 * old
    out = []
    for target, source in CASES:
        (i,) = [j for j, r in enumerate(meta) if r["name"] == source]
        assert not tr[i] and not remove[i] and target == labels[y[i]]
        assert rights[source] == "Erin Boydston"
        row = dict(
            image=source,
            attribution=rights[source],
            license="CDLA-Permissive-1.0",
            sha256=hashed((PHOTOS / source).read_bytes()),
            class_name=target,
            year=period[i],
        )
        for name, a, expected in [
            ("old", old, "bobcat"),
            ("refit", full, "coyote"),
            ("mix", mix, "bobcat"),
        ]:
            row[name] = labels[a[i].argmax()]
            assert row[name] == expected
            row[name + "_margin"] = a[i, y[i]] - np.delete(a[i], y[i]).max()
        out.append(row)
        (HOME / "paper").mkdir(exist_ok=True)
        shutil.copyfile(PHOTOS / source, HOME / "paper" / ("cct-" + target + ".jpg"))
    table = pd.DataFrame(out)
    table.to_csv(HOME / "results" / "case-pair.csv", index=False, float_format="%.8f")
    print(
        table[["class_name", "old", "refit", "mix", "mix_margin"]].to_string(
            index=False
        )
    )


if __name__ == "__main__":
    main()
