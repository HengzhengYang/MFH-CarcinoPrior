"""Render Figures S26–S29 from the source tables without loading any model."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd

SOURCE = Path(__file__).resolve().parent / "source_data"
BLUE, ORANGE = "#226784", "#b95b35"


def table(n):
    return pd.read_csv(SOURCE / f"Table_S{n}.csv")


def similarity():
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    for j, (view, data) in enumerate(table(44).groupby("view", sort=False)):
        for ax, metric in zip(axes, ["ROC_AUC", "Brier"]):
            ax.plot(range(5), data[metric], marker=["o", "s"][j], color=[BLUE, ORANGE][j], label=view)
            ax.set_xticks(range(5), ["<0.25", "0.25–0.35", "0.35–0.45", "0.45–0.60", "≥0.60"], rotation=20)
            ax.set_xlabel("Nearest training ECFP4 Tanimoto")
            ax.set_ylabel(metric.replace("_", "-"))
    axes[0].legend(frameon=False)
    first = table(44).query("view == 'ISSCAN 199'").iloc[0]
    for ax, metric, offset in zip(axes, ("ROC_AUC", "Brier"), ((8, -5), (8, 0))):
        ax.annotate(f"n = {first.n}", xy=(0, first[metric]), xytext=offset,
                    textcoords="offset points", color=ORANGE)
    return fig


def alerts():
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), gridspec_kw={"width_ratios": [1, 1.5]},
                             layout="constrained")
    data = table(49).query("rule == 'ANY'")
    x = [0, 1, 2.5, 3.5]
    rates = np.ravel(data[["rate1", "rate0"]].values) * 100
    axes[0].bar(x, rates, color=[ORANGE, BLUE, ORANGE, BLUE])
    axes[0].set_xticks(x, ["Priority", "Remaining", "Positive", "Negative"], rotation=20)
    axes[0].set(ylabel="Structures with ≥1 panel alert (%)", title="A   MFH screen and development labels")
    for xx, yy in zip(x, rates):
        axes[0].text(xx, yy+.5, f"{yy:.1f}%", ha="center")
    top = table(47).head(10).iloc[::-1]
    axes[1].barh(range(len(top)), top.mean_absolute_SHAP, color=BLUE)
    axes[1].set_yticks(range(len(top)), [f"Key {k} · {v}" for k, v in zip(top.key, top.definition)])
    axes[1].set(xlabel="Mean absolute SHAP value (RF probability units)", title="B   Ten highest-ranked MACCS keys")
    return fig


def cutoffs():
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.8), layout="constrained")
    screen, clusters = table(41), table(52)
    axes[0].plot(screen.threshold, screen.n, "o-", color=BLUE)
    axes[0].set(xlabel="Priority score cutoff", ylabel="Selected MFH structures")
    for col, label, color in [("singletons", "Singletons", ORANGE), ("families", "Nonsingleton families", BLUE)]:
        axes[1].plot(clusters.cutoff, clusters[col], "o-", label=label, color=color)
    axes[1].set(xlabel="Butina similarity cutoff", ylabel="Count among 111 structures")
    axes[1].legend(frameon=False)
    return fig


def assays():
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.9), sharey=True)
    data = table(58)
    groups = [("development_excluded", "Development structures excluded"),
              ("development_and_ISSCAN_excluded", "Development and ISSCAN structures excluded")]
    for ax, (scope, title) in zip(axes, groups):
        g = data[(data.scope == scope) & (data.rule == "priority_0.75")]
        for i, row in enumerate(g.itertuples()):
            for delta, gp, color, marker in [(-.16, "high", "#13596b", "o"), (.16, "other", "#a65126", "s")]:
                rate = getattr(row, gp+"_rate")
                y = i+delta
                label = "Score ≥0.75" if gp == "high" else "Below 0.75"
                ax.scatter(rate, y, c=color, marker=marker, s=28, label=label if i == 0 else None)
                count = f'{getattr(row, gp+"_positive")}/{getattr(row, gp+"_matched")}'
                ax.annotate(count, (rate, y), xytext=(6, 0), textcoords="offset points", va="center", fontsize=8)
        ax.set_yticks(range(len(g)), g.endpoint)
        ax.set_xlim(-.008, .255)
        ax.set_ylim(4.55, -.55)
        ax.set_title(title, fontsize=11)
        ax.grid(axis="x", alpha=.2)
        ax.set_axisbelow(True)
        ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.set_xticks([0, .05, .10, .15, .20, .25])
        ax.spines[["top", "right"]].set_visible(False)
    fig.supxlabel("Experimental positives among structures with a measured endpoint", y=.11, fontsize=10)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=2, frameon=False, fontsize=9)
    fig.subplots_adjust(left=.095, right=.98, top=.89, bottom=.25, wspace=.12)
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="A new directory")
    output = parser.parse_args().output
    output.mkdir(parents=True, exist_ok=False)
    style = {"font.size": 9, "pdf.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False}
    for number, draw in enumerate([similarity, alerts, cutoffs, assays], start=26):
        with plt.rc_context(style if number < 29 else {}):
            fig = draw()
            for ext in ["pdf", "png"]:
                fig.savefig(output / f"Figure_S{number}.{ext}", dpi=300,
                            bbox_inches="tight" if number < 29 else None)
            plt.close(fig)


if __name__ == "__main__":
    main()
