from pathlib import Path
from IPython.display import display

ROOT = Path.cwd()
FIGS_DIR = ROOT / "Figures"
FIGS_DIR.mkdir(parents=True, exist_ok=True)
DEFAULT_FIGS_DIR = FIGS_DIR


def export_figure(
    fig,
    output_dir=None,
    output_stem="Figure",
    *,
    close=False,
    dpi=500,
    bbox_inches="tight",
    facecolor="white",
    edgecolor="none",
    verbose=True,
):
    target_dir = Path(output_dir) if output_dir is not None else DEFAULT_FIGS_DIR
    target_dir.mkdir(parents=True, exist_ok=True)

    pdf_path = target_dir / f"{output_stem}.pdf"

    fig.savefig(
        pdf_path,
        bbox_inches=bbox_inches,
        facecolor=facecolor,
        edgecolor=edgecolor,
        dpi=dpi,
    )

    if verbose:
        print(f"Saved {pdf_path}")

    if close:
        plt.close(fig)

    return pdf_path

# Inlined from draw_6_1_response_summary.py

import os

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import seaborn as sns


BASE_DIR = os.fspath(ROOT)
PLOT_DIR = DEFAULT_FIGS_DIR
os.makedirs(PLOT_DIR, exist_ok=True)

BENCHMARKS = ["AIME 2024", "AIME 2025", "AMC 2023"]
RESPONSE_LENGTHS = ["0.5K", "1K", "3K", "7K", "10K", "15K"]
RESPONSE_VALUES = {
    "AIME 2024": [0.4166, 0.4270, 0.4770, 0.4686, 0.4604, 0.4541],
    "AIME 2025": [0.3000, 0.3000, 0.3479, 0.3375, 0.3354, 0.3145],
    "AMC 2023": [0.7213, 0.7228, 0.7771, 0.7831, 0.7906, 0.7725],
}

TRUNCATION_LABELS = ["1K", "4K", "8K", "16K"]
IMPROVEMENTS = [0.3659, 0.2709, 0.1522, 0.0237]

LENGTH_COLORS = ["#7AA6C2", "#90BE6D", "#F6BD60", "#E76F51", "#B56576", "#6D597A"]
CONTINUATION_COLOR = "#4C78A8"

sns.set_theme(style="whitegrid")
plt.rcParams.update({
    "text.usetex": True,
    "text.latex.preamble": r"\renewcommand{\seriesdefault}{\bfdefault}",
    "font.family": "serif",
    "font.serif": ["Computer Modern Roman"],
    "font.size": 18,
    "axes.labelsize": 20,
    "axes.titlesize": 22,
    "xtick.labelsize": 24,
    "ytick.labelsize": 24,
    "legend.fontsize": 15,
    "axes.linewidth": 1.0,
})


def style_axis(ax):
    ax.set_facecolor("white")
    ax.grid(True, axis="y", linestyle="-", alpha=0.18)
    ax.grid(False, axis="x")
    ax.set_axisbelow(True)
    for spine in ax.spines.values():
        spine.set_edgecolor("black")
        spine.set_linewidth(0.9)


def plot_response_length_panel(ax):
    group_centers = np.arange(len(BENCHMARKS)) * 1.32
    offsets = np.linspace(-0.34, 0.34, len(RESPONSE_LENGTHS))
    bar_width = 0.12

    for idx, benchmark in enumerate(BENCHMARKS):
        center = group_centers[idx]
        bar_positions = center + offsets
        values = RESPONSE_VALUES[benchmark]

        for pos, value, color in zip(bar_positions, values, LENGTH_COLORS):
            ax.bar(
                pos,
                value,
                width=bar_width,
                color=color,
                edgecolor="none",
                linewidth=0.0,
                alpha=0.98,
            )

    ax.set_xticks(group_centers)
    ax.set_xticklabels(BENCHMARKS)
    ax.set_ylabel("")
    ax.set_title("(a) Validation Accuracy vs. Response Length", pad=14, fontweight="bold")
    ax.set_ylim(0.18, 0.86)
    ax.set_xlim(group_centers[0] - 0.58, group_centers[-1] + 0.58)
    style_axis(ax)

    legend_handles = [
        Line2D([0], [0], color=color, lw=8, label=label)
        for color, label in zip(LENGTH_COLORS, RESPONSE_LENGTHS)
    ]
    legend = ax.legend(
        handles=legend_handles,
        loc="upper left",
        ncol=3,
        frameon=True,
        columnspacing=1.0,
        handlelength=1.6,
        borderpad=0.4,
    )
    legend.get_frame().set_facecolor("white")
    legend.get_frame().set_edgecolor("#D0D0D0")
    legend.get_frame().set_linewidth(0.8)


def plot_truncation_panel(ax):
    x = np.arange(len(TRUNCATION_LABELS))
    width = 0.38

    improvement_bars = ax.bar(
        x,
        IMPROVEMENTS,
        width=width,
        color=CONTINUATION_COLOR,
        edgecolor="none",
        linewidth=0.0,
        alpha=0.98,
    )

    for bar, improvement in zip(improvement_bars, IMPROVEMENTS):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.01,
            f"+{improvement:.4f}",
            ha="center",
            va="bottom",
            fontsize=15,
            color=CONTINUATION_COLOR,
        )

    ax.set_xticks(x)
    ax.set_xticklabels(TRUNCATION_LABELS)
    ax.set_xlabel("Student Prefix Truncation Length")
    ax.set_ylabel("")
    ax.set_title("(b) Improvement from Teacher Continuation", pad=14, fontweight="bold")
    ax.set_ylim(0.0, 0.41)
    style_axis(ax)


def plot_response_summary(output_dir=PLOT_DIR, output_stem="Figure10", close=False):
    fig, axes = plt.subplots(1, 2, figsize=(17.5, 6.2), gridspec_kw={"width_ratios": [1.18, 1.12]})

    plot_response_length_panel(axes[0])
    plot_truncation_panel(axes[1])

    plt.tight_layout(w_pad=2.0)
    plt.subplots_adjust(top=0.82)

    export_figure(fig, output_dir=output_dir, output_stem=output_stem, close=close)
    return fig

fig = plot_response_summary(output_dir=FIGS_DIR / "6.1.2", output_stem="6_1_response_summary")
display(fig)
plt.close(fig)
