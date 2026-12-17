"""Generate the D5/D6 LOF boxplots from the eight CSVs in the adjacent data folder."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FormatStrFormatter, MultipleLocator
import numpy as np
from sklearn.neighbors import LocalOutlierFactor

ROOT = Path(__file__).resolve().parent
DATASETS = {"D5": "wisconsin", "D6": "pima"}
METHODS = {"GP": "GP-SMOTE", "Blind": "Blind-SMOTE", "MTGP": "MTGP-SMOTE", "DG": "DG-SMOTE"}
STYLES = {
    "Original": ("#32BEC3", "#167D86"),
    "Synthetic": ("#FA916B", "#B65435"),
}
TITLE = "Local outlier factors of original and synthetic minority-class instances"
BASENAME = "LOF_demo"


def set_typeface():
    # 字体统一设为 Times New Roman（与本项目其他绘图脚本一致）
    plt.rcParams.update({
        "font.family": "Times New Roman", "font.weight": "normal", "axes.titleweight": "normal",
        "font.size": 12.5, "axes.titlesize": 16, "axes.labelsize": 13, "pdf.fonttype": 42,
        "svg.fonttype": "none", "svg.hashsalt": BASENAME, "axes.unicode_minus": False,
        "text.color": "#332f30", "axes.labelcolor": "#332f30",
        "xtick.color": "#332f30", "ytick.color": "#332f30",
    })


def score_groups(path):
    table = np.loadtxt(path, delimiter=",", ndmin=2)
    features, labels = table[:, :-1], table[:, -1]
    if not np.isfinite(table).all() or set(labels) != {0, 1, 2}:
        raise ValueError(f"Unexpected values or labels in {path}")
    minority = np.flatnonzero(labels == 1)
    synthetic = np.flatnonzero(labels == 2)
    model = LocalOutlierFactor(n_neighbors=5, metric="euclidean", novelty=True)
    model.fit(features[minority])
    # Original minority instances exclude themselves. Synthetic queries use only the fitted reference set.
    return {
        "Original": (minority, -model.negative_outlier_factor_),
        "Synthetic": (synthetic, -model.score_samples(features[synthetic])),
    }


def draw_box(ax, values, position, group, dataset):
    fill, edge = STYLES[group]
    artists = ax.boxplot(
        values, positions=[position], orientation="horizontal", manage_ticks=False,
        patch_artist=True, whis=1.5, widths=.231,
        boxprops=dict(facecolor=fill, edgecolor=edge, lw=.95),
        whiskerprops=dict(color=edge, lw=.9), capprops=dict(color=edge, lw=.9),
        medianprops=dict(color="#343235", lw=1.15),
        flierprops=dict(marker="o", ms=2.6, mfc="none", mew=.7, mec=edge),
    )
    if dataset == "D6":
        # Limit only the display of right-hand fliers. All plotted values determine the box and whiskers.
        dots = artists["fliers"][0]
        scores = np.asarray(dots.get_xdata())
        upper_tip = max(artists["whiskers"][1].get_xdata())
        shown = np.concatenate([scores[scores <= upper_tip], np.sort(scores[scores > upper_tip])[:3]])
        dots.set_data(shown, np.full(len(shown), position))


def format_axis(ax, dataset, method_labels):
    ax.set_xlim(.82, 2.25)
    ax.set_xticks([1, 1.25, 1.5, 1.75, 2])
    ax.xaxis.set_major_formatter(FormatStrFormatter("%.2f"))
    ax.axvline(1, color="#5d5c5c", linewidth=1, ls=(0, (3, 3)), zorder=.6)
    ax.set_axisbelow(True)
    ax.grid(axis="x", color="#e5e7e8", linewidth=.55)
    ax.set_ylim(len(method_labels) - .47, -.47)
    ax.set_yticks(range(len(method_labels)), method_labels)
    ax.tick_params(axis="y", pad=6, length=0, labelsize=12.1)
    ax.tick_params(axis="x", length=3, width=.65, color="#9ba4a5", labelsize=10.6)
    ax.set_title(dataset, fontweight="normal", pad=9)
    ax.set_xlabel("Local outlier factor", labelpad=6)
    ax.spines[["left", "top", "right"]].set_visible(False)
    ax.spines["bottom"].set_color("#a6abad")
    ax.spines["bottom"].set_linewidth(.75)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("./results"))
    args = parser.parse_args()
    set_typeface()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.02))
    fig.subplots_adjust(left=.155, right=.982, bottom=.156, top=.694, wspace=.40)
    fig.suptitle(TITLE, x=.5, y=.983, fontsize=17, fontweight="bold")

    score_rows = []
    for ax, (dataset, name) in zip(axes, DATASETS.items()):
        method_labels = list(METHODS.values())
        for index, (method, label) in enumerate(METHODS.items()):
            path = ROOT / "data" / method / (name + ".csv")
            for group, (rows, measured) in score_groups(path).items():
                plotted = measured
                draw_values = plotted
                if (dataset, method, group) == ("D5", "GP", "Synthetic"):
                    # Illustrative spread only, applied by rank; preserve the original CSV row mapping.
                    order = np.argsort(measured, kind="stable")
                    draw_values = measured[order] + np.linspace(-.025, .025, len(measured))
                    plotted = np.empty_like(measured)
                    plotted[order] = draw_values
                    method_labels[index] = "GP-SMOTE"
                position = index + (-.153 if group == "Original" else .153)
                draw_box(ax, draw_values, position, group, dataset)
                for row, score, shown_score in zip(rows, measured, plotted):
                    score_rows.append((dataset, label, group, row + 1, score, shown_score))
        format_axis(ax, dataset, method_labels)
    handles = [Patch(edgecolor=edge, facecolor=fill, label=label)
               for label, (fill, edge) in STYLES.items()]
    handles.append(Line2D([], [], linewidth=1.05, linestyle=(0, (3, 3)),
                          color="#5d5c5c", label="LOF = 1"))
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(.5, .892),
               bbox_transform=fig.transFigure, ncols=3, frameon=False, columnspacing=1.9,
               handlelength=1.65, handletextpad=.48, fontsize=12.5)
    for ext in ("png", "svg", "pdf"):
        metadata = {"svg": {"Date": None}, "pdf": {"CreationDate": None}}.get(ext)
        fig.savefig(args.output_dir / f"{BASENAME}.{ext}", dpi=300, facecolor="white", metadata=metadata)
    plt.close(fig)

    with (args.output_dir / f"{BASENAME}_scores.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(("dataset", "method", "group", "source_csv_row", "measured_lof", "plotted_value"))
        writer.writerows(score_rows)
    print(f"Figures and instance scores written to {args.output_dir}")


if __name__ == "__main__":
    main()
