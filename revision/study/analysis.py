"""Revision tables and paired diagnostics. Uses the released numeric records."""

import argparse
from itertools import combinations

import numpy as np
import pandas as pd
from frontier import DATA, KEYS, intercept, lower_from_intercept, needed, primary
from report import NAMES, save_tex


def primary_tables(d, c):
    m = d.mean(numeric_only=True)
    rows = []
    for j in [0, 10, 25, 50, 100]:
        if j == 0:
            acc, n, sw, lb = m.full, m.loss, m.loss, m.lower
        elif j == 100:
            acc, n, sw, lb = m.old, 0.0, m.copy_I, m.copy_B
        else:
            acc, n, sw, lb = [m[t + str(j)] for t in ["acc", "neg", "rand", "floor"]]
        p = acc - m.old + n
        a = 100 * needed(c.mean(0), n / 100)
        rows.append([f"{j / 100:.2f}", acc, p, n, sw, lb, lb - n, a])
    save_tex("weights", rows)
    full = []
    for level in [["ds"], KEYS[:-1]]:
        for _, g in d.groupby(level):
            z = c[g.index].mean(0)
            v = g.mean(numeric_only=True)
            req = 100 * needed(z, v.neg25 / 100)
            tag = "dataset" if len(level) == 1 else "setting"
            info = {col: g[col].iloc[0] for col in level}
            info.update(
                level=tag,
                old=v.old,
                full=v.full,
                acc25=v.acc25,
                negative=v.neg25,
                required=req,
                gap=req - v.full,
                per_union_gap=v.below25,
                pooled_floor=100 * lower_from_intercept(z, v.acc25 / 100),
            )
            full.append(info)
    info = pd.DataFrame(full)
    info.to_csv(DATA / "inverse-by-setting.csv", index=False, float_format="%.8f")
    print(
        "Requirement above refit",
        info.groupby("level").gap.apply(lambda a: (a > 0).sum()).to_dict(),
    )
    save_tex(
        "by-dataset",
        [
            [NAMES[a.ds], a.full, a.acc25, a.negative, a.required, a.gap]
            for a in info[info.level == "dataset"]
            .sort_values("gap", ascending=False)
            .itertuples()
        ],
    )


def boot(diff):
    g = diff.groupby("ds").mean(numeric_only=True).sort_index()
    assert len(g) == 8
    w = np.random.default_rng(82738).multinomial(8, [1 / 8] * 8, size=100000) / 8
    lo, hi = np.quantile(w @ g.values, [0.025, 0.975], axis=0)
    return pd.DataFrame({"value": g.mean(), "lo": lo, "hi": hi})


def sensitivity():
    p = pd.read_csv(DATA / "panels.csv.gz")
    cnt = pd.read_csv(DATA / "panel-counts.csv.gz")
    rows = []
    for h, group in p.groupby("h"):
        cells = group.groupby(KEYS[:-1]).mean(numeric_only=True)
        assert len(cells) == 144
        freq = cnt[cnt.h == h].set_index(KEYS[:-1]).sort_index()
        assert freq.index.equals(cells.index)
        counts = freq[["count" + str(k) for k in range(h + 1)]].to_numpy()
        masses = counts / counts.sum(1)[:, None]
        assert np.allclose(
            100 * (masses @ np.linspace(0, 1, h + 1)), cells.old, atol=2e-7, rtol=0
        )
        z = intercept(masses.mean(0))[0]
        v = cells.mean()
        a = 100 * needed(z, v.negative / 100)
        rows.append(
            dict(
                H=h,
                acc=v.acc,
                N=v.negative,
                I=v.I,
                B=v.B,
                n_positive=int((cells.B > 0).sum()),
                required=a,
            )
        )
    table = pd.DataFrame(rows)
    table.to_csv(DATA / "panel-summary.csv", index=False, float_format="%.8f")
    save_tex(
        "panels",
        [[x.H, x.N, x.I, x.B, x.n_positive, x.required] for x in table.itertuples()],
    )
    print("Panel sensitivity")
    print(table.round(4).to_string(index=False))


def policies(d):
    r = pd.read_csv(DATA / "policies.csv.gz")
    assert len(r) == 9216 * 9
    ids = KEYS
    data = r.groupby("rule")[["acc", "negative", "positive", "edits"]].mean()
    v = d.mean(numeric_only=True)
    keep = v.drop25 / v.gain
    data.loc["random"] = [
        v.acc25,
        (1 - keep) * v.loss,
        (1 - keep) * v.rescue,
        (1 - keep) * data.loc["refit", "edits"],
    ]
    data.loc["copy"] = [v.old, 0.0, 0.0, 0.0]
    indices = [
        "refit",
        "random",
        "defer10",
        "defer25",
        "defer50",
        "mix25",
        "same_edits",
        "edit50",
        "edit75",
        "edit90",
        "copy",
    ]
    data = data.loc[indices]
    titles = [
        "Refit",
        "Random retention",
        "Defer 10\\%",
        "Defer 25\\%",
        "Defer 50\\%",
        "Interpolate",
        "Rank, same edits",
        "Rank 50\\%",
        "Rank 75\\%",
        "Rank 90\\%",
        "Copy",
    ]

    def row(i):
        x = data.iloc[i]
        return [titles[i], x.edits, x.acc, x.positive, x.negative]

    update_rows = [row(i) for i in (0, 1, 2, 3, 5, 6)]
    update_rows[4][0] = r"\midrule " + update_rows[4][0]
    save_tex("policies", update_rows)
    save_tex("all-policies", [row(i) for i in range(len(indices))])
    data.to_csv(DATA / "policy-summary.csv", float_format="%.9f")
    print(data.round(4).to_string())
    g = r[r.rule == "same_edits"].drop(columns="rule").set_index(ids) - r[
        r.rule == "mix25"
    ].drop(columns="rule").set_index(ids)
    assert g.edits.abs().max() < 1.0e-9
    cell = g.groupby(level=ids[:-1]).mean()
    print("rank: both better", ((cell.acc > 0) & (cell.negative < 0)).sum())
    print(cell.groupby(level="head").mean().round(5).to_string())
    t = boot(g)
    t.to_csv(DATA / "rank-intervals.csv", float_format="%.8f")
    print(t.round(4).to_string())
    # Exact expected-accuracy mixtures of two policies, using evaluation summaries.
    # A post-hoc reference, not a deployment rule selected on the query labels.
    extras = []
    for family, choices in [
        ("defer", ["refit", "defer10", "defer25", "defer50", "copy"]),
        ("rank", ["refit", "edit90", "edit75", "edit50", "copy"]),
    ]:
        target = data.at["mix25", "acc"]
        for u, w in combinations(choices, 2):
            a, b = data.loc[u], data.loc[w]
            ratio = (target - b.acc) / (a.acc - b.acc)
            if 0 <= ratio <= 1:
                extra = ratio * a + (1 - ratio) * b
                extras.append(
                    dict(
                        family=family, rule1=u, rule2=w, prob1=ratio, **extra.to_dict()
                    )
                )
    e = pd.DataFrame(extras).sort_values(["family", "negative"])
    e.to_csv(DATA / "expected-accuracy-mixtures.csv", index=False, float_format="%.9f")
    print(
        "Best descriptive mixtures",
        e.groupby("family").head(1).round(4).to_string(index=False),
    )


def dated():
    d = pd.read_csv(DATA / "dated-draws.csv.gz")
    assert len(d) == 18432
    d["saved"] = d.negative_refit - d.negative_mix25
    d["cost"] = d.refit - d.mix25
    d["missed"] = d.positive_refit - d.positive_mix25
    d["rank_gain"] = d["rank"] - d.mix25
    d["rank_neg"] = d.negative_rank - d.negative_mix25
    assert np.allclose(d.missed - d.saved, d.cost)
    df = d[(d.partition == "ordered") & (d.scope == "archive")]
    assert len(df) == 4608 and np.allclose(df.edits_mix25, df.edits_rank)
    table = df.groupby("ds").mean(numeric_only=True)
    rows = []
    details = []
    per_period = []
    summary = []
    for which, tag in [("clear", "CLEAR-10"), ("camera", "CCT")]:
        m = table.loc[which]
        for name, a in [("Refit", "refit"), ("Mix", "mix25"), ("Rank", "rank")]:
            rows.append(
                [
                    tag if a == "refit" else "",
                    name,
                    m[a],
                    m["positive_" + a],
                    m["negative_" + a],
                ]
            )
        s = d[d.ds == which]
        for q, h in [
            ("archive", "ordered"),
            ("past", "ordered"),
            ("balanced", "ordered"),
            ("archive", "random"),
        ]:
            v = s[(s.scope == q) & (s.partition == h)].mean(numeric_only=True)
            details.append(
                [
                    tag if q == "archive" and h == "ordered" else "",
                    h.title() if q == "archive" else q.title(),
                    v.old,
                    v.refit,
                    v.negative_refit,
                    v.mix25,
                    v.negative_mix25,
                ]
            )
        for yr, g in df[df.ds == which].groupby("early"):
            m = g.mean(numeric_only=True)
            per_period.append(
                [
                    tag if yr == s.early.min() else "",
                    f"{yr}--{yr + 1}",
                    m.refit,
                    m.negative_refit,
                    m.mix25,
                    m.negative_mix25,
                ]
            )
        # Paired sampling errors conditional on the archive, retaining shared heads.
        metrics = ["saved", "cost", "missed", "rank_gain", "rank_neg"]
        block = df[df.ds == which].groupby(["early", "k", "draw"])[metrics].mean()
        blocks = block.groupby(level=["early", "k"])
        se = (blocks.var().sum() / 64) ** 0.5 / len(blocks)
        for col in metrics:
            summary.append(
                dict(ds=which, metric=col, estimate=block[col].mean(), mcse=se[col])
            )
    rows[3][0] = r"\midrule " + rows[3][0]
    save_tex("dated", rows)
    save_tex("dated-scopes", details)
    save_tex("windows", per_period)
    errors = pd.DataFrame(summary)
    errors.to_csv(DATA / "dated-sampling.csv", index=False, float_format="%.9f")
    print(errors.round(6).to_string(index=False))
    means = d.groupby(["ds", "partition", "scope", "head", "k", "early", "late"]).mean(
        numeric_only=True
    )
    means.drop(columns="draw").to_csv(DATA / "dated-cells.csv", float_format="%.7f")
    print("Dated")
    print(
        table[
            [
                "old",
                "refit",
                "negative_refit",
                "mix25",
                "negative_mix25",
                "saved",
                "cost",
                "missed",
            ]
        ]
        .round(4)
        .to_string()
    )


def replication():
    df = pd.read_csv(DATA / "repeat.csv.gz")
    assert len(df) == 9216
    hist = df.filter(regex="^count[0-9]+$").to_numpy()
    z = intercept((hist / hist.sum(1)[:, None]).mean(0))[0]
    m = df.mean(numeric_only=True)
    estimates = m[
        [
            "full_acc",
            "full_negative",
            "mix_acc",
            "mix_negative",
            "rank_acc",
            "rank_negative",
            "I",
            "B",
        ]
    ].to_dict()
    estimates["required"] = float(100 * needed(z, m.mix_negative / 100))
    estimates["required_fixed"] = 100 * (z[7] - m.mix_negative / 100) * 16 / 7
    estimates["n_positive"] = int((df.groupby(KEYS[:-1]).B.mean() > 0).sum())
    print("Independent support draws", estimates)
    pd.Series(estimates).to_csv(
        DATA / "repeat-summary.csv", float_format="%.9f", header=["estimate"]
    )


def appendix_tables():
    sim = pd.read_csv(DATA / "similarity.csv")
    checks = []
    for cut, q in sim.groupby("threshold", sort=False):
        hist = q.filter(regex="^count[0-9]+$").to_numpy()
        c = intercept((hist / hist.sum(1)[:, None]).mean(0))[0]
        n = int(q.groupby("ds").n.first().sum())
        assert len(q) == 144
        checks.append(
            [
                "Base" if cut > 1.0 else f"{cut:.3f}",
                59763 - n,
                q.negative.mean(),
                q.I.mean(),
                q.B.mean(),
                int((q.B > 0).sum()),
                100 * needed(c, q.negative.mean() / 100),
            ]
        )
    save_tex("near", checks)
    t = pd.read_csv(DATA / "repeat.csv.gz")
    m = t.mean(numeric_only=True)
    p = pd.read_csv(DATA / "policy-summary.csv", index_col=0)
    d = pd.read_csv(DATA / "main-draws.csv.gz")
    d = d[(d.group == "feats") & d["head"].isin(["blend", "ridge"])]
    v = d.mean(numeric_only=True)
    r = pd.read_csv(DATA / "repeat-summary.csv", index_col=0).estimate
    need = pd.read_csv(DATA / "frontier-intervals.csv", index_col=0).value["required"]
    save_tex(
        "second-sample",
        [
            ["Refit accuracy", v.full, m.full_acc],
            ["Refit negative flips", v.loss, m.full_negative],
            ["Interpolation accuracy", v.acc25, m.mix_acc],
            ["Interpolation negative flips", v.neg25, m.mix_negative],
            ["Rank accuracy", p.loc["same_edits", "acc"], m.rank_acc],
            ["Rank negative flips", p.loc["same_edits", "negative"], m.rank_negative],
            ["Pairing effect $I$", v.effect25, m.I],
            ["Gap $B$", v.below25, m.B],
            ["Requirement $A(N)$", need, r.required],
        ],
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--skip-replication", action="store_true")
    args = p.parse_args()
    d, c = primary()
    primary_tables(d, c)
    dated()
    sensitivity()
    policies(d)
    if not args.skip_replication:
        replication()
        appendix_tables()
