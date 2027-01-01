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

# Inlined from draw_6_2.py

import os
import re

import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd
import seaborn as sns


BASE_DIR = os.fspath(ROOT)
DATA_DIR = os.path.join(BASE_DIR, "data", "6.2")
PLOT_DIR = DEFAULT_FIGS_DIR
os.makedirs(PLOT_DIR, exist_ok=True)
MAX_STEP = 260

CUSTOM_PALETTE = sns.color_palette("tab10")

sns.set_theme(style="whitegrid", palette=CUSTOM_PALETTE)
plt.rcParams.update({
    "text.usetex": True,
    "text.latex.preamble": r"\renewcommand{\seriesdefault}{\bfdefault}",
    "font.family": "serif",
    "font.serif": ["Computer Modern Roman"],
    "font.size": 24,
    "axes.labelsize": 24,
    "axes.titlesize": 23,
    "xtick.labelsize": 44,
    "ytick.labelsize": 44,
    "legend.fontsize": 28,
    "legend.title_fontsize": 28,
    "lines.linewidth": 2.5,
    "lines.markersize": 10,
    "axes.linewidth": 1.2,
})

OVERLAP_SERIES = [
    {"topk": 1, "label": "Top-1 OPD"},
    {"topk": 4, "label": "Top-4 OPD"},
    {"topk": 16, "label": "Top-16 OPD"},
    {"topk": 64, "label": "Top-64 OPD"},
]

ENTROPY_GRAD_SERIES = [
    {"topk": 0, "label": "Sampled Token OPD"},
    {"topk": 1, "label": "Top-1 OPD"},
    {"topk": 4, "label": "Top-4 OPD"},
    {"topk": 16, "label": "Top-16 OPD"},
    {"topk": 64, "label": "Top-64 OPD"},
]

LABEL_TO_COLOR = {
    "Sampled Token OPD": CUSTOM_PALETTE[4],
    "Top-1 OPD": CUSTOM_PALETTE[0],
    "Top-4 OPD": CUSTOM_PALETTE[1],
    "Top-16 OPD": CUSTOM_PALETTE[2],
    "Top-64 OPD": CUSTOM_PALETTE[3],
}


def load_data(filename):
    return pd.read_csv(os.path.join(DATA_DIR, filename))


def extract_topk_value(column_name):
    match = re.search(r"topk_(\d+)", column_name)
    if not match:
        raise ValueError(f"Unable to parse top-k value from column: {column_name}")
    return int(match.group(1))


def build_column_map(df):
    column_map = {}
    for column in df.columns[1:]:
        column_map[extract_topk_value(column)] = column
    return column_map


def get_series_data(df, topk, max_step):
    steps = df.iloc[:, 0].to_numpy()
    column_map = build_column_map(df)
    if topk not in column_map:
        return None, None

    values = df[column_map[topk]].to_numpy()
    mask = (~pd.isna(values)) & (steps <= max_step)
    series_steps = steps[mask]
    series_values = values[mask]

    if len(series_steps) == 0:
        return None, None

    if series_steps[0] > 0:
        series_steps = np.insert(series_steps, 0, 0)
        series_values = np.insert(series_values, 0, series_values[0])

    return series_steps, series_values


def plot_series(ax, steps, values, label, color):
    ax.plot(
        steps,
        values,
        color=color,
        label=label,
        linewidth=3.0,
        alpha=0.9,
    )


def style_axis(ax, title, ylabel, max_step):
    ax.set_title(title, fontsize=46, pad=15, fontweight="bold")
    ax.set_xlabel("Training Step", fontsize=44)
    ax.set_ylabel("")
    ax.set_facecolor("white")
    ax.grid(True, alpha=0.3, linestyle="--")
    ax.set_xlim(0, max_step)
    ax.set_xticks(np.append(np.arange(0, max_step, 40), max_step))
    ax.tick_params(axis="both", which="major", labelsize=44)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=6))
    for spine in ax.spines.values():
        spine.set_edgecolor("black")


def plot_all(output_dir=PLOT_DIR, output_stem="Figure14", close=False):
    overlap_df = load_data("overlap_ratio.csv")
    entropy_df = load_data("stu_entropy.csv")
    grad_norm_df = load_data("grad_norm.csv")

    fig, axes = plt.subplots(1, 3, figsize=(38, 10.5))

    metric_configs = [
        {
            "ax": axes[0],
            "df": overlap_df,
            "title": "Overlap Ratio",
            "ylabel": "Overlap Ratio",
            "series": OVERLAP_SERIES,
        },
        {
            "ax": axes[1],
            "df": entropy_df,
            "title": "Student Entropy",
            "ylabel": "Entropy",
            "series": ENTROPY_GRAD_SERIES,
        },
        {
            "ax": axes[2],
            "df": grad_norm_df,
            "title": "Grad Norm",
            "ylabel": "Grad Norm",
            "series": ENTROPY_GRAD_SERIES,
        },
    ]

    for cfg in metric_configs:
        ax = cfg["ax"]
        for series_cfg in cfg["series"]:
            steps, values = get_series_data(cfg["df"], series_cfg["topk"], MAX_STEP)
            if steps is None:
                continue
            plot_series(
                ax,
                steps,
                values,
                label=series_cfg["label"],
                color=LABEL_TO_COLOR[series_cfg["label"]],
            )

        style_axis(ax, cfg["title"], cfg["ylabel"], MAX_STEP)

    handles, labels = axes[1].get_legend_handles_labels()
    legend = fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.0),
        bbox_transform=fig.transFigure,
        ncol=len(labels),
        fontsize=46,
        frameon=True,
        shadow=False,
        columnspacing=2.2,
        handletextpad=0.5,
        markerscale=1.2,
        markerfirst=True,
    )
    legend.get_frame().set_facecolor("none")
    legend.get_frame().set_alpha(1.0)
    legend.get_frame().set_edgecolor("gray")
    legend.get_frame().set_linewidth(0.5)

    plt.tight_layout(w_pad=3.0)
    plt.subplots_adjust(top=0.72)

    export_figure(fig, output_dir=output_dir, output_stem=output_stem, close=close)
    return fig

fig = plot_all(output_dir=FIGS_DIR / "6.2", output_stem="6_2_combined")
display(fig)
plt.close(fig)
