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


def frontier_plot():
    """Show both readings of the same pooled, piecewise linear bound."""
    from frontier import lower_from_intercept, needed, primary

    d, c = primary()
    inter = c.mean(0)
    a0, a1 = d.full.mean(), d.acc25.mean()
    n0, n1, sw = d.loss.mean(), d.neg25.mean(), d.rand25.mean()
    x = np.linspace(76.62, 79.06, 500)
    y = 100 * lower_from_intercept(inter, x / 100)
    req = 100 * needed(inter, n1 / 100)
    fig, ax = plt.subplots(figsize=(3.48, 2.28))
    fig.subplots_adjust(left=0.154, right=0.974, bottom=0.195, top=0.952)
    ax.set(xlim=(x[0], x[-1]), ylim=(1.88, 3.76))
    ax.set_xticks([77, 77.5, 78, 78.5, 79])
    ax.set_yticks([2.0, 2.5, 3.0, 3.5])
    ax.set_axisbelow(True)
    ax.grid(axis="y", color=faint, lw=0.46)
    ax.fill_between(x, 1.88, y, color="#e9f3f5", zorder=0)
    ax.plot(x, y, c=blue, lw=1.35, zorder=2)
    ax.plot([a1, a1], [n1, sw], ls=(0, (2.2, 2)), color=gray, lw=0.8, zorder=1)
    ax.plot([a0, a0], [2.044, n0], ls=(0, (2.2, 2)), color=gray, lw=0.8, zorder=1)
    ax.plot([a1, req], [n1, n1], ls=(0, (3, 2)), color=teal, lw=0.95, zorder=1)
    ax.plot([req, req], [2.044, n1], ls=(0, (2.2, 2)), color=gray, lw=0.8, zorder=1)
    ax.scatter(
        [a1], [sw], s=28, marker="s", facecolor="white", edgecolors=ink, lw=1, zorder=4
    )
    ax.scatter(
        [a0], [n0], s=29, marker="^", facecolor=ink, edgecolors=ink, lw=0.8, zorder=4
    )
    ax.scatter(
        [a1],
        [n1],
        s=35,
        marker="o",
        facecolor=teal,
        edgecolors="white",
        lw=0.5,
        zorder=4,
    )
    ax.scatter(
        [req],
        [n1],
        s=28,
        marker="D",
        facecolor="white",
        edgecolors=blue,
        lw=1.05,
        zorder=4,
    )
    ax.text(
        a1 - 0.055,
        sw + 0.105,
        "Shuffled",
        va="bottom",
        ha="right",
        color=ink,
        fontsize=8,
    )
    ax.text(
        a0 + 0.065,
        n0 + 0.01,
        "Full refit",
        va="center",
        ha="left",
        color=ink,
        fontsize=8,
    )
    ax.text(
        a1 - 0.045,
        n1 + 0.095,
        "Matched",
        va="bottom",
        ha="right",
        color=teal,
        weight="bold",
        fontsize=8,
    )
    ax.text(
        a1 - 0.045,
        n1 - 0.044,
        f"{n1:.2f}%",
        va="top",
        ha="right",
        color=teal,
        fontsize=8,
    )
    ax.annotate(
        "Minimum without\nmodel history",
        xy=(78.20, 100 * lower_from_intercept(inter, 0.782)),
        xytext=(78.46, 2.935),
        ha="center",
        va="center",
        color=blue,
        fontsize=8,
        linespacing=1.04,
        bbox=dict(facecolor="white", edgecolor="none", pad=0.75),
        arrowprops=dict(arrowstyle="-", lw=0.65, color=blue, shrinkB=2),
    )
    ax.text(
        req - 0.015,
        n1 + 0.145,
        f"{req:.2f}%",
        va="bottom",
        ha="center",
        color=blue,
        weight="bold",
        fontsize=8.1,
    )
    ax.annotate(
        "",
        xy=(req, 2.047),
        xytext=(a0, 2.047),
        arrowprops=dict(arrowstyle="<->", lw=0.82, color=ink, shrinkA=0, shrinkB=0),
    )
    ax.text(
        (req + a0) / 2,
        2.088,
        f"{req - a0:.2f} pp",
        ha="center",
        va="bottom",
        color=ink,
        fontsize=7.9,
    )
    ax.set_xlabel("Accuracy (%)", color=ink, labelpad=2.0)
    ax.set_ylabel("Negative flips (%)", color=ink, labelpad=2.2)
    ax.tick_params(colors=gray, pad=2)
    for side in ["left", "bottom"]:
        ax.spines[side].set_color(gray)
    save(fig, "frontier")


def threshold_plot():
    """Diagnostic for selecting a fixed t on the original panels."""
    from frontier import primary

    d, c = primary()
    j = np.arange(1, 17)
    gain = (100 * c.mean(axis=0)[1:] - d.neg25.mean()) * 16 / j - d.full.mean()
    peak = int(gain.argmax())
    assert peak + 1 == 7 and gain[:2].max() < -3 and gain[12:].max() < -3
    fig, ax = plt.subplots(figsize=(3.48, 2.0))
    fig.subplots_adjust(left=0.16, right=0.97, top=0.94, bottom=0.232)
    ax.set(xlim=(2.65, 12.35), ylim=(-2.8, 1.96))
    ax.set_xticks(range(3, 13))
    ax.set_yticks([-2, -1, 0, 1])
    ax.grid(axis="y", color=faint, linewidth=0.47, zorder=0)
    ax.axhline(0, color=gray, lw=0.7, zorder=1)
    ax.vlines(j[2:12], 0, gain[2:12], lw=0.9, color=blue, zorder=2)
    ax.scatter(j[2:12], gain[2:12], s=17, color=blue, zorder=3)
    ax.scatter([7], [gain[peak]], s=27, color=teal, marker="D", zorder=4)
    ax.text(7, 1.47, f"7/16     +{gain[peak]:.2f} pp",
            ha="center", color=teal, fontsize=8.1, weight="bold")
    ax.set_xlabel("Threshold numerator  j   (t = j / 16)", labelpad=2, color=ink)
    ax.set_ylabel("Gain over refit (pp)", labelpad=1, color=ink)
    ax.tick_params(colors=gray, pad=2)
    for side in ["left", "bottom"]:
        ax.spines[side].set_color(gray)
    save(fig, "threshold")


if __name__ == "__main__":
    c = pd.read_csv(HOME / "results" / "main-cells.csv")
    m = c[(c.group == "feats") & c["head"].isin(["blend", "ridge"])]
    toy()
    cloud(m)
    dots(m)
    frontier_plot()
    threshold_plot()
