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

# Inlined from draw_5_1_appendix_sum_p.py

import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.ticker import MaxNLocator


BASE_DIR = os.fspath(ROOT)
DATA_DIR = os.path.join(BASE_DIR, "data", "5.1", "appendix")
PLOT_DIR = DEFAULT_FIGS_DIR
os.makedirs(PLOT_DIR, exist_ok=True)

MAX_STEP = 200

SERIES_NAMES = [
    "Qwen3-1.7B-SFT as Student (SFT+OPD)",
    "Qwen3-1.7B-Base as Student (Only OPD)",
]
SERIES_COL_INDICES = [0, 1]

CUSTOM_PALETTE = sns.color_palette("tab10")
MARKERS = ["o", "s", "^", "D", "v", "<", ">", "p", "*", "h"]

sns.set_theme(style="whitegrid", palette=CUSTOM_PALETTE)
plt.rcParams.update({
    "text.usetex": True,
    "text.latex.preamble": r"\renewcommand{\seriesdefault}{\bfdefault}",
    "font.family": "serif",
    "font.serif": ["Computer Modern Roman"],
    "font.size": 24,
    "axes.labelsize": 24,
    "axes.titlesize": 23,
    "xtick.labelsize": 30,
    "ytick.labelsize": 30,
    "legend.fontsize": 24,
    "legend.title_fontsize": 28,
    "lines.linewidth": 2.5,
    "lines.markersize": 10,
    "axes.linewidth": 1.2,
})

SERIES_COLORS = ["#4C1D95", "#F28E2B"]
SERIES_MARKERS = [MARKERS[0], MARKERS[1]]


def load_metric_data(filename: str) -> pd.DataFrame:
    return pd.read_csv(os.path.join(DATA_DIR, filename))


def compute_axis_limits(df: pd.DataFrame) -> tuple[int, tuple[float, float]]:
    valid_steps = []
    valid_values = []

    for idx in SERIES_COL_INDICES:
        steps = df.iloc[:, 0].to_numpy()
        values = df.iloc[:, 1 + idx].to_numpy()
        mask = (~pd.isna(steps)) & (~pd.isna(values)) & (steps <= MAX_STEP)
        valid_steps.append(steps[mask])
        valid_values.append(values[mask])

    all_steps = np.concatenate(valid_steps)
    all_values = np.concatenate(valid_values)

    min_val = float(np.min(all_values))
    max_val = float(np.max(all_values))

    pad = max((max_val - min_val) * 0.08, 0.003)
    y_min = max(0.0, min_val - pad)
    y_max = min(1.01, max_val + pad)
    return MAX_STEP, (y_min, y_max)


def get_xticks(max_step: int) -> np.ndarray:
    if max_step <= 200:
        interval = 20
    elif max_step <= 300:
        interval = 25
    else:
        interval = 50
    return np.arange(0, max_step + interval, interval)


def plot_all(output_dir=PLOT_DIR, output_stem="Figure18", close=False):
    stu_sum = load_metric_data("stu_sum.csv")
    tch_sum = load_metric_data("tch_sum.csv")

    metric_configs = [
        {
            "df": stu_sum,
            "title": "Student Overlap Mass",
            "ylabel": "Overlap Probability Mass",
        },
        {
            "df": tch_sum,
            "title": "Teacher Overlap Mass",
            "ylabel": "Overlap Probability Mass",
        },
    ]

    fig, axes = plt.subplots(1, 2, figsize=(26, 9.5))

    for col_idx, cfg in enumerate(metric_configs):
        ax = axes[col_idx]
        df = cfg["df"]
        steps = df.iloc[:, 0].to_numpy()
        max_step, (y_min, y_max) = compute_axis_limits(df)

        for series_idx in range(2):
            data_col_idx = SERIES_COL_INDICES[series_idx]
            values = df.iloc[:, 1 + data_col_idx].to_numpy()
            mask = (~pd.isna(steps)) & (~pd.isna(values)) & (steps <= max_step)

            ax.plot(
                steps[mask],
                values[mask],
                color=SERIES_COLORS[series_idx],
                marker=SERIES_MARKERS[series_idx],
                markevery=max(1, int(mask.sum() / 18)),
                label=SERIES_NAMES[series_idx],
                linewidth=3.0,
                alpha=0.9,
                markerfacecolor=SERIES_COLORS[series_idx],
                markeredgecolor="white",
                markeredgewidth=1.2,
            )

        ax.set_title(cfg["title"], fontsize=36, pad=15, fontweight="bold")
        ax.set_xlabel("Training Step", fontsize=30)
        ax.set_ylabel('')
        ax.set_facecolor("white")
        ax.grid(True, alpha=0.3, linestyle="--")
        ax.set_xlim(0, max_step)
        ax.set_ylim(y_min, y_max)
        ax.set_xticks(get_xticks(max_step))
        ax.tick_params(axis="both", which="major", labelsize=30)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=6))

        for spine in ax.spines.values():
            spine.set_edgecolor("black")

    handles, labels = axes[0].get_legend_handles_labels()
    legend = fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.0),
        bbox_transform=fig.transFigure,
        ncol=len(labels),
        fontsize=36,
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

    plt.tight_layout()
    plt.subplots_adjust(top=0.78)

    export_figure(fig, output_dir=output_dir, output_stem=output_stem, close=close)
    return fig

fig = plot_all(output_dir=FIGS_DIR / "4.2", output_stem="5_1_appendix_sum_p")
display(fig)
plt.close(fig)
