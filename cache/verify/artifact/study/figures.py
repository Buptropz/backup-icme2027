"""Write print-sized vector figures; no raster assets."""

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from fetch import HOME
from report import NAMES

mpl.rcParams.update(
    {
        "pdf.fonttype": 42,
        "font.family": "Liberation Sans",
        "font.size": 8,
        "axes.linewidth": 0.6,
        "axes.spines.right": False,
        "axes.spines.top": False,
        "axes.labelsize": 8.3,
        "xtick.major.width": 0.55,
        "ytick.major.width": 0.55,
        "xtick.major.size": 2.5,
        "ytick.major.size": 2.5,
    }
)
out = HOME / "paper"
out.mkdir(exist_ok=True)
teal = "#00766f"
ink = "#193249"
red = "#b64824"
faint = "#d6dee5"
gray = "#526678"
blue = "#23599e"


def save(fig, name):
    fig.savefig(
        out / (name + ".pdf"),
        metadata={"CreationDate": None, "Creator": "Matplotlib", "Author": ""},
        facecolor="white",
    )
    plt.close(fig)


def toy():
    z = np.array([[1, 1, 0, 0, 0], [1, 0, 1, 1, 0], [0, 1, 1, 0, 0], [1, 1, 0, 1, 0]])
    fixed = np.tile([1, 1, 1, 0, 0], (4, 1))
    linked = np.array(
        [[1, 1, 1, 0, 0], [1, 0, 1, 1, 0], [1, 1, 1, 0, 0], [1, 1, 0, 1, 0]]
    )
    assert z.sum() == 10 and fixed.sum() == linked.sum() == 12
    assert (z * (1 - fixed)).sum() == 2 and (z * (1 - linked)).sum() == 0
    fig = plt.figure(figsize=(3.47, 1.62))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.axis("off")
    ax.set(xlim=(-1.3, 17.6), ylim=(-2.82, 5.59))
    for i, lab in enumerate("ABCD"):
        ax.text(-0.84, 3 - i, lab, ha="center", va="center", color=gray, fontsize=7.6)
    for j, (a, head, cap) in enumerate(
        [
            (z, "Old models", "50% correct"),
            (fixed, "Shared update", "60% correct"),
            (linked, "Uses history", "60% correct"),
        ]
    ):
        x = j * 6.25
        ax.text(
            x + 2,
            5.14,
            head,
            ha="center",
            va="center",
            fontsize=8.4,
            weight="bold",
            color=ink,
        )
        ax.text(x + 2, 4.24, cap, ha="center", va="center", fontsize=7.7, color=gray)
        for row, col in np.ndindex(a.shape):
            p = x + col
            y = 3 - row
            if a[row, col]:
                ax.scatter(
                    p, y, s=32, color=teal if j else ink, linewidths=0, marker="o"
                )
            elif z[row, col]:
                ax.scatter(p, y, s=28, color=red, linewidths=1.55, marker="x")
            else:
                ax.scatter(
                    p,
                    y,
                    s=25,
                    color="white",
                    edgecolors="#9ba9b4",
                    linewidths=0.7,
                    marker="o",
                )
        for col in range(5):
            ax.text(
                x + col,
                -0.93,
                str(col + 1),
                ha="center",
                va="center",
                fontsize=7.3,
                color=gray,
            )
        if j < 2:
            ax.plot([x + 5.12] * 2, [3.45, -1.25], lw=0.6, color=faint)
    for x, marker, color, lab in [
        (-0.65, "o", ink, "Correct"),
        (4.9, "o", "#9ba9b4", "Wrong"),
        (10.1, "x", red, "New error"),
    ]:
        if lab == "Wrong":
            ax.scatter(
                x,
                -2.16,
                s=25,
                facecolor="white",
                edgecolor=color,
                marker=marker,
                lw=0.7,
            )
        else:
            ax.scatter(
                x,
                -2.16,
                s=25,
                color=color,
                marker=marker,
                lw=1.3 if marker == "x" else 0,
            )
        ax.text(x + 0.62, -2.16, lab, ha="left", va="center", color=ink, fontsize=7.9)
    save(fig, "example")


def cloud(m):
    fig, ax = plt.subplots(figsize=(3.47, 2.39))
    fig.subplots_adjust(left=0.123, right=0.965, top=0.955, bottom=0.184)
    high = max(m.floor25.max(), m.neg25.max()) + 0.42
    ax.set(xlim=(0, high), ylim=(0, high))
    ticks = np.arange(0, high, 2)
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.plot([0, high], [0, high], ls="--", lw=0.8, color=gray)
    ax.fill_between([0, high], [0, high], [0, 0], color="#eff7f6")
    ax.set_axisbelow(True)
    ax.grid(True, lw=0.45, color="#e1e5ea")
    for key, clr, mk, title in [
        ("blend", teal, "o", "Prototype blend"),
        ("ridge", blue, "^", "Text-prior ridge"),
    ]:
        d = m[m["head"] == key]
        ax.scatter(
            d.floor25,
            d.neg25,
            s=13,
            marker=mk,
            linewidths=0.26,
            edgecolors="white",
            c=clr,
            alpha=0.86,
            label=title,
            zorder=3,
        )
    ax.legend(
        frameon=False,
        loc="upper left",
        labelcolor=ink,
        handletextpad=0.15,
        borderaxespad=0.25,
        fontsize=8.2,
    )
    ax.set_xlabel("Lower bound without history (%)", color=ink, labelpad=2)
    ax.set_ylabel("Negative flips with history (%)", color=ink, labelpad=2)
    ax.text(
        0.94,
        0.135,
        "140 of 144 below",
        ha="right",
        transform=ax.transAxes,
        color=teal,
        fontsize=8.2,
        weight="bold",
    )
    ax.text(
        0.94,
        0.051,
        "the diagonal",
        ha="right",
        transform=ax.transAxes,
        color=teal,
        fontsize=8.2,
        weight="bold",
    )
    ax.tick_params(colors=gray, pad=2)
    for side in ["left", "bottom"]:
        ax.spines[side].set_color(gray)
    save(fig, "bound")


def dots(m):
    fig, ax = plt.subplots(figsize=(3.47, 2.25))
    fig.subplots_adjust(left=0.178, right=0.973, top=0.856, bottom=0.194)
    v = m.groupby("ds")[["neg25", "floor25", "rand25"]].mean().sort_values("neg25")
    y = np.arange(8)
    ax.set_ylim(-0.55, 7.55)
    ax.set_xlim(0, 6.4)
    ax.set_axisbelow(True)
    ax.grid(axis="x", lw=0.5, color="#e0e6eb")
    ax.hlines(y, v.neg25, v.rand25, lw=1.1, color="#afbcc7")
    for col, mk, clr, label in [
        ("neg25", "o", teal, "Matched"),
        ("floor25", "|", ink, "Lower bound"),
        ("rand25", "D", red, "Shuffled"),
    ]:
        ax.scatter(
            v[col],
            y,
            marker=mk,
            s=55 if mk == "|" else 20,
            linewidths=1.2 if mk == "|" else 0.4,
            c=clr,
            label=label,
            zorder=3,
        )
    ax.set_yticks(y, [NAMES[x] for x in v.index])
    ax.legend(
        loc="lower center",
        bbox_to_anchor=(0.42, 1.005),
        frameon=False,
        ncol=3,
        handletextpad=0.12,
        columnspacing=0.75,
        fontsize=8.0,
        borderaxespad=0,
    )
    ax.set_xlabel("Negative flips at equal accuracy (%)", labelpad=1, color=ink)
    ax.tick_params(axis="y", length=0, colors=ink, pad=3)
    ax.tick_params(axis="x", colors=gray, pad=2)
    ax.spines["left"].set_visible(False)
    ax.spines["bottom"].set_color(gray)
    save(fig, "datasets-plot")


if __name__ == "__main__":
    c = pd.read_csv(HOME / "results" / "main-cells.csv")
    m = c[(c.group == "feats") & c["head"].isin(["blend", "ridge"])]
    toy()
    cloud(m)
    dots(m)
