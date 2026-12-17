"""Draw Figure 8b and Figures 10, S30, S31, S32 and S35 from the distributed structural data."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from verify import HERE, SOURCE

COLORS = ("#0072B2", "#C14C22", "#16836C")
MAIN_COLORS = ("#2467a4", "#c45727", "#15816e")
STYLES = ("-", "--", ":")
plt.rcParams.update({"font.size": 9, "pdf.fonttype": 42, "axes.spines.top": False,
                     "axes.spines.right": False})


def ecdf(ax, frame, column):
    for r, rows in frame.groupby("repeat"):
        x = np.sort(rows[column].dropna())
        ax.plot(x, np.arange(1, len(x)+1) / len(x), color=COLORS[r-1], label=f"R{r}")


def controls():
    d = pd.read_csv(SOURCE / "Table_S63.csv")
    representative = pd.read_csv(SOURCE / "Table_S9.csv")
    pyrene = representative.loc[representative.Representative == "REP_SLOT_007 (Pyrene)"].iloc[0]
    colors = dict(zip(("AHR reference", "CYP1A1 reference", "PAH analogue", "NR-AhR assay inactive"),
                      (*COLORS, "#555555")))
    short = {"2,3,7,8-tetrachlorodibenzo-p-dioxin": "TCDD", "6-formylindolo[3,2-b]carbazole": "FICZ"}
    order = d.compound.unique()
    fig, axes = plt.subplots(1, 2, figsize=(9, 6), sharey=True, layout="constrained")
    for ax, target in zip(axes, ["AHR", "CYP1A1"]):
        for i, compound in enumerate(order):
            rows = d[(d.target == target) & (d.compound == compound)]
            v = rows.score_kcal_mol
            ax.scatter(v, [i]*len(v), facecolors="none", edgecolors="#757A80", s=32)
            ax.scatter(v.median(), i, color=colors[rows.role.iloc[0]], s=18)
        ax.axvline(pyrene[target+" median score"], color="#853E74", ls="--", label="Archived pyrene")
        ax.legend(loc="upper right")
        ax.set(title=target, xlabel="Vina Top-1 score (kcal/mol)")
        ax.set_yticks(range(len(order)), [short.get(n, n) for n in order])
        ax.grid(axis="x", alpha=0.2)
    axes[0].invert_yaxis()
    return fig


def heme(cy):
    pyrene = cy[cy.condition == "Pyrene"]
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.2), layout="constrained")
    for ax, key, name in zip(axes, ("alpha_min", "K_min", "tilt_deg"),
                             ("1-hydroxylation sites", "K-region sites", "Pyrene–porphyrin tilt")):
        ecdf(ax, pyrene, key)
        xlabel = "Acute plane angle (°)" if key == "tilt_deg" else "Nearest site–Fe distance (Å)"
        ax.set(title=name, xlabel=xlabel)
        if key != "tilt_deg":
            for value in (4.5, 5):
                ax.axvline(value, color="#aaa", ls=":", lw=0.9)
    axes[0].set_ylabel("Cumulative frame fraction")
    axes[-1].legend()
    return fig


def cumulative():
    traces = pd.read_csv(HERE / "cumulative_traces.csv.gz")
    fig, axes = plt.subplots(3, 2, figsize=(9, 8), layout="constrained")
    palette = {"Apo": COLORS[2], "Pyrene": COLORS[0], "W62": COLORS[1], "HJJ": COLORS[1]}
    metrics = [("backbone_rmsd_A", "Backbone RMSD (Å)"), ("ligand_rmsd_symmetry_A", "Ligand RMSD (Å)"),
               ("PB_endpoint", "PB endpoint (kcal/mol)")]
    for j, target in enumerate(("AHR", "CYP1A1")):
        for i, (metric, ylabel) in enumerate(metrics):
            ax = axes[i, j]
            subset = traces[(traces.target == target) & (traces.metric == metric)]
            for (cond, r), g in subset.groupby(["condition", "repeat"]):
                ax.plot(g.time_ns, g.cumulative_mean, color=palette[cond], ls=STYLES[r-1],
                        lw=1, label=cond if r == 1 else None)
            if i == 0:
                ax.set_title(target)
                ax.legend(fontsize=7)
            if j == 0:
                ax.set_ylabel(ylabel)
            if i == 2:
                ax.set_xlabel("Production time (ns)")
    return fig


def continuous(cy):
    fig, axes = plt.subplots(2, 3, figsize=(11, 6), layout="constrained")
    hjj = cy[cy.condition == "HJJ"]
    for ax, ligand in zip(axes[0], ("Apo", "Pyrene", "HJJ")):
        ecdf(ax, cy[cy.condition == ligand], "width")
        ax.set(title=ligand+" · pocket width", xlabel="Asn222–Leu254 Cα distance (Å)")
    for key, color in zip(("d222", "d254"), COLORS):
        for r, rows in hjj.groupby("repeat"):
            x = np.sort(rows[key])
            axes[1, 0].plot(x, np.arange(1, len(x)+1)/len(x), color=color, ls=STYLES[r-1],
                            label=f"{key[1:]} R{r}")
    axes[1, 0].legend(fontsize=6, ncol=2)
    axes[1, 0].axvline(4.5, ls=":", color="#555")
    axes[1, 0].set(title="HJJ · residue contacts", xlabel="Minimum heavy-atom distance (Å)")
    for r, g in hjj.groupby("repeat"):
        rate = g.groupby((g.time_ns-15.01)//5).hbond222.mean()
        axes[1, 1].plot(17.5+5*rate.index, rate, color=COLORS[r-1])
    axes[1, 1].set(title="HJJ · Asn222 hydrogen bond", xlabel="Production time (ns)",
                   ylabel="Fraction in 5 ns window", ylim=(-0.03, 1.03))
    ecdf(axes[1, 2], cy[cy.condition == "Pyrene"], "tilt_deg")
    axes[1, 2].set(title="Pyrene · heme orientation", xlabel="Acute plane angle (°)")
    axes[0, 2].legend()
    for row in axes:
        row[0].set_ylabel("Cumulative frame fraction")
    return fig


def width_panel(cy):
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.85), sharey=True)
    fig.subplots_adjust(left=.121, right=.972, top=.765, bottom=.245, wspace=.14)
    for ax, condition in zip(axes, ("Pyrene", "HJJ", "Apo")):
        for repeat, g in cy[cy.condition == condition].groupby("repeat"):
            ax.plot(np.sort(g.width), np.arange(1, 851) / 850, c=MAIN_COLORS[repeat-1],
                    lw=1.3, label=f"R{repeat}")
        ax.set_title(condition, fontsize=9)
        ax.grid(alpha=.15)
        ax.set_xlim(cy.width.min()-.05, cy.width.max()+.05)
    axes[0].set_ylabel("Cumulative fraction")
    axes[0].set_ylim(0, 1)
    fig.text(.056, .91, "b", fontsize=12, weight="bold")
    fig.text(.12, .91, "CYP1A1  |  Pocket geometry", fontsize=10)
    fig.text(.54, .055, "Asn222–Leu254 Cα distance (Å)", ha="center")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper right", ncol=3,
               frameon=False, fontsize=8)
    return fig


def repeat_traces(cy):
    fig, axes = plt.subplots(4, 2, figsize=(7.5, 8.4))
    fig.subplots_adjust(top=.921, bottom=.076, left=.097, right=.976, hspace=.72, wspace=.29)
    panels = [
        ("Pyrene", "d222", "Pyrene to Asn222", "Distance (Å)"),
        ("HJJ", "d222", "HJJ to Asn222", "Distance (Å)"),
        ("Pyrene", "d254", "Pyrene to Leu254", "Distance (Å)"),
        ("HJJ", "d254", "HJJ to Leu254", "Distance (Å)"),
        ("HJJ", "hbond222", "HJJ–Asn222 hydrogen bond", "Frame fraction"),
        ("Pyrene", "tilt_deg", "Pyrene–porphyrin plane tilt", "Angle (°)"),
        ("Pyrene", "alpha_min", "C1/C3/C6/C8 to Fe", "Minimum (Å)"),
        ("Pyrene", "K_min", "C4/C5/C9/C10 to Fe", "Minimum (Å)"),
    ]
    for i, (condition, col, title, unit) in enumerate(panels):
        ax = axes.flat[i]
        for repeat, group in cy[cy.condition == condition].groupby("repeat"):
            # Each 1 ns block spans ten observations, starting at 15.1 ns.
            means = group[col].to_numpy().reshape(85, 10).mean(1)
            ax.plot(15.55 + np.arange(85), means, color=MAIN_COLORS[repeat-1], lw=1,
                    label=f"R{repeat}")
        ax.set_title("abcdefgh"[i] + "   " + title, loc="left", fontsize=9, weight="bold")
        ax.set(xlim=(15, 100), xticks=[15, 30, 45, 60, 75, 90, 100], ylabel=unit)
        if i >= 6:
            ax.set_xlabel("Simulation time (ns)")
        if i < 4 or i >= 6:
            ax.axhline(4.5 if i < 4 else 5, c="#444", linestyle="--", lw=.7)
        if i == 4:
            ax.set_ylim(-.06, 1.07)
        ax.grid(alpha=.13)
    fig.legend(*axes.flat[0].get_legend_handles_labels(), loc="upper center",
               ncol=3, frameon=False, fontsize=9)
    return fig


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="New output directory")
    out = parser.parse_args().output
    out.mkdir(parents=True, exist_ok=False)
    cy = pd.read_csv(SOURCE / "CYP1A1_production.csv.gz", float_precision="round_trip")
    # Recover the original single-precision pocket width used in the plots.
    cy["width"] = cy["width"].astype("float32")
    for number, fig in [(30, controls()), (31, heme(cy)), (32, cumulative()), (35, continuous(cy))]:
        for ext in ("png", "pdf"):
            fig.savefig(out / f"Figure_S{number}.{ext}", dpi=300, bbox_inches="tight")
        plt.close(fig)

    cy = cy.sort_values(["condition", "repeat", "time_ns"])
    with plt.rc_context({"font.family": "DejaVu Serif", "font.size": 8, "axes.linewidth": .65}):
        for label, draw, dpi in [("8b", width_panel, 300), ("10", repeat_traces, 400)]:
            fig = draw(cy)
            for ext in ("pdf", "png"):
                fig.savefig(out / f"Figure_{label}.{ext}", dpi=dpi)
            plt.close(fig)
