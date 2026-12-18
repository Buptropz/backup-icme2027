"""Generate the summary, dataset resampling intervals and numeric TeX rows."""

import numpy as np
import pandas as pd
from fetch import HOME

P = HOME / "results"
PAPER = HOME / "paper"
NAMES = {
    "dtd": "DTD",
    "eurosat": "EuroSAT",
    "flowers": "Flowers",
    "pets": "Pets",
    "aircraft": "Aircraft",
    "cars": "Cars",
    "caltech101": "Caltech",
    "food101": "Food",
}
PAPER.mkdir(exist_ok=True)


def read():
    d = pd.read_csv(P / "main-draws.csv.gz")
    main = d[(d.group == "feats") & d["head"].isin(["ridge", "blend"])].copy()
    path = pd.read_csv(P / "paths.csv.gz")
    assert len(d) == 408 * 64 and len(main) == 144 * 64 and len(path) == 12288
    return d, main, path


def intervals(d, metrics, groups=("ds", "k"), tag="primary"):
    means = d.groupby("ds")[metrics].mean().sort_index()
    assert len(means) == 8
    w = np.random.default_rng(82738).multinomial(8, [1 / 8] * 8, size=100000) / 8
    pooled = w @ means.values
    lo, hi = np.quantile(pooled, [0.025, 0.975], axis=0)
    blocks = d.groupby(list(groups) + ["draw"])[metrics].mean().reset_index()
    mc = blocks.groupby(list(groups))[metrics].var() / 64
    se = np.sqrt(mc.sum(0)) / len(mc)
    # Redraw is an off-diagonal U-statistic with dependent rows.
    # Do not use the independent-draw MCSE formula for it or its gap.
    se.loc[se.index.isin(["redraw", "gap"])] = np.nan
    return pd.DataFrame(
        dict(
            scope=tag,
            metric=metrics,
            mean=means.mean().values,
            lo=lo,
            hi=hi,
            mcse=se.values,
        )
    )


def save_tex(name, rows):
    (PAPER / (name + ".tex")).write_text(
        "".join(
            " & ".join(
                (f"${x:.2f}$" if x < 0 else f"{x:.2f}")
                if isinstance(x, (np.floating, float))
                else str(x)
                for x in row
            )
            + r" \\"
            + "\n"
            for row in rows
        )
    )


def main():
    d, r, p = read()
    idx = ["group", "ds", "net", "k", "head"]
    m = r.groupby(idx).mean(numeric_only=True).reset_index()
    x = d.groupby(idx).mean(numeric_only=True).reset_index()
    raw = pd.read_csv(P / "raw-cells.csv")
    raw = raw[(raw.group == "feats") & raw["head"].isin(["ridge", "blend"])]
    print(
        "RAW minus FILTERED",
        (raw.mean(numeric_only=True) - m.mean(numeric_only=True))[
            ["loss", "gain", "below25", "neg25", "gap"]
        ],
    )
    print("Exceptions", m[m.below25 <= 0][["ds", "net", "k", "head", "below25"]])
    print(
        "Positive loss gap",
        sum(m.gap > 0),
        "positive effect",
        sum(m.effect25 > 0),
        "gain",
        sum(m.gain > 0),
    )
    print("Pooled", m.mean(numeric_only=True).round(4).to_dict())
    factor = m.groupby("ds").mean(numeric_only=True)
    save_tex(
        "datasets",
        [
            [NAMES[s], t.gain, t.loss, t.redraw, t.neg25, t.floor25, t.rand25]
            for s, t in factor.sort_values("loss", ascending=False).iterrows()
        ],
    )
    stages = m.groupby("k").mean(numeric_only=True)
    save_tex(
        "stages",
        [
            [f"${k}\\to {2 * k}$", v.old, v.full, v.rescue, v.loss, v.redraw, v.lower]
            for k, v in stages.iterrows()
        ],
    )
    rows = []
    for j in [0, 10, 25, 50]:
        if not j:
            a = m["full"].mean()
            l = m["loss"].mean()
            rows.append(["0", a, l, l, m.lower.mean(), 0.0, m.lower.mean() - l])
        else:
            row = m.mean(numeric_only=True)
            rows.append(
                [f"{j / 100:.2f}"]
                + [
                    row[v + str(j)]
                    for v in ["acc", "neg", "rand", "floor", "effect", "below"]
                ]
            )
    save_tex("weights", rows)
    print("Weights", rows)
    tests = []
    for label, mask in [
        ("Blend", x["head"] == "blend"),
        ("Ridge", x["head"] == "ridge"),
        ("CLIP B/16", x.net == "ViT-B-16"),
        ("CLIP L/14", x.net == "ViT-L-14"),
        ("SigLIP 2", x.net == "SigLIP2-B-16"),
        ("Vision (VL)", (x["head"] == "visual") & (x.net != "DINOv2-B-14")),
        ("DINOv2", x.net == "DINOv2-B-14"),
        ("Tip", (x["head"] == "tip")),
        ("GDA", x["head"] == "gda"),
        ("CoOp splits", x.k >= 1),
    ]:
        if label == "CoOp splits":
            sub = x[(x.group == "feats_coop") & x["head"].isin(["ridge", "blend"])]
        else:
            sub = x[mask & (x.group == "feats")]
            if label in ["CLIP B/16", "CLIP L/14", "SigLIP 2"]:
                sub = sub[sub["head"].isin(["ridge", "blend"])]
        s = sub.mean(numeric_only=True)
        tests.append([label, len(sub), s.gain, s.loss, s.drop25, s.neg25, s.below25])
        print(
            "section",
            label,
            len(sub),
            s[
                [
                    "old",
                    "full",
                    "gain",
                    "loss",
                    "drop25",
                    "neg25",
                    "rand25",
                    "floor25",
                    "effect25",
                    "below25",
                ]
            ]
            .round(4)
            .to_dict(),
        )
    save_tex("controls", tests)
    pr = p.pivot(
        index=["ds", "draw", "net", "head"],
        columns="weight",
        values=["a1", "a8", "total", "direct", "intermediate", "n48", "excess"],
    )
    assert np.allclose(pr["a8"].max(1) - pr["a8"].min(1), 0)
    pdiff = pd.DataFrame(
        {
            "reduction": pr["total"][0] - pr["total"][25],
            "cost": pr["intermediate"][0] - pr["intermediate"][25],
            "last": pr["n48"][25] - pr["n48"][0],
        }
    ).reset_index()
    metrics = [
        "gain",
        "loss",
        "rescue",
        "gap",
        "lower",
        "redraw",
        "effect25",
        "below25",
        "dualbelow25",
        "drop25",
        "neg25",
        "rand25",
        "save25",
        "floor25",
    ]
    ci = pd.concat(
        [
            intervals(r, metrics),
            intervals(pdiff, ["reduction", "cost", "last"], ["ds"], "path"),
        ],
        ignore_index=True,
    )
    ci.to_csv(P / "intervals.csv", index=False, float_format="%.7f")
    print(ci.round(4).to_string(index=False))
    print(pdiff.groupby("ds").mean(numeric_only=True))
    pt = p.groupby("weight").mean(numeric_only=True)
    print(pt.round(4).to_string())
    save_tex(
        "trajectory",
        [
            [f"{a / 100:.2f}", v.intermediate, v.n12, v.n24, v.n48, v.total, v.excess]
            for a, v in pt.iterrows()
        ],
    )
    print(
        "Checks",
        len(m),
        sum(m.gain > 0),
        sum(m.loss > m.gain),
        sum(m.below25 > 0),
        sum(m.dualbelow25 > 0),
    )
    print(
        "Other split matched",
        x.query('group=="feats_coop" and k<8 and head in ["blend","ridge"]').mean(
            numeric_only=True
        )[["loss", "redraw", "neg25", "below25"]],
    )
    print(
        "Base",
        x.query(
            'group=="feats" and net=="ViT-B-16" and head in ["blend","ridge"]'
        ).mean(numeric_only=True)[["loss", "redraw", "neg25", "below25"]],
    )
    print(
        "Ratios",
        m.lower.mean() / m.loss.mean(),
        1 - m.neg25.mean() / m.loss.mean(),
        m.redraw.mean() / m.loss.mean(),
    )
    order = pd.read_csv(P / "order.csv.gz")
    assert len(order) == 8 * 2 * 3 * 32 * 7
    ot = order.groupby("bias").mean(numeric_only=True)
    assert (ot.variance >= ot.effect - 1e-9).all()
    entries = []
    for bias in [0.0, 0.5, -0.5, 0.9, -0.9, 1.0, -1.0]:
        a = ot.loc[bias]
        entries.append(
            [
                ("High" if bias > 0 else "Low" if bias < 0 else "Random"),
                abs(bias),
                a.old,
                a.neg,
                a.effect,
                a.below,
                a.variance,
            ]
        )
    save_tex("arrival", entries)
    data = pd.read_csv(P / "data-check.csv")
    primary = data[(data.group == "feats") & (data.net == "ViT-B-16")]
    save_tex(
        "counts",
        [
            [NAMES[v.ds], v.classes, v.train, v.smallest_pool, v.n_removed, v.retained]
            for v in primary.itertuples()
        ],
    )
    nick = {
        "ViT-B-16": "CLIP B/16",
        "ViT-L-14": "CLIP L/14",
        "SigLIP2-B-16": "SigLIP 2",
    }
    save_tex(
        "misses",
        [
            [nick[v.net], v.k, v.neg25, v.floor25, v.effect25, v.below25]
            for v in m[m.below25 <= 0].itertuples()
        ],
    )
    print("Siglip", m.groupby("net")["below25"].agg(["min", "max"]))


if __name__ == "__main__":
    main()
