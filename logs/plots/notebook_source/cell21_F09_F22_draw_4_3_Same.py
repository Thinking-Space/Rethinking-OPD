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

# Inlined from draw_4_3_Same.py

import os
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
from plot_helpers import DEFAULT_FIGS_DIR, export_figure

# --- Configuration ---
BASE_DIR = os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else os.getcwd()
DATA_DIR = os.path.join(BASE_DIR, "data", "4.3", "Same")
PLOT_DIR = DEFAULT_FIGS_DIR
os.makedirs(PLOT_DIR, exist_ok=True)

TEACHER_NAMES = [
    "Original DAPO Template",
    "Teacher-aligned Template",
]

STEP0_VALUES = {
    "AIME24": 0.2791,
    "AIME25": 0.2250,
    "AMC23": 0.6272,
}

CUSTOM_PALETTE = sns.color_palette("tab10")
MARKERS = ["o", "s", "^", "D", "v", "<", ">", "p", "*", "h"]

sns.set_theme(style="whitegrid", palette=CUSTOM_PALETTE)
plt.rcParams.update({
    "text.usetex": True,
    "text.latex.preamble": r"\renewcommand{\seriesdefault}{\bfdefault}",
    "font.family": "serif",
    "font.serif": ["Computer Modern Roman"],
    "font.size": 24,
    "axes.labelsize": 20,
    "axes.titlesize": 23,
    "xtick.labelsize": 28,
    "ytick.labelsize": 28,
    "legend.fontsize": 24,
    "legend.title_fontsize": 28,
    "lines.linewidth": 2.5,
    "lines.markersize": 10,
    "axes.linewidth": 1.2,
})

TEACHER_COLORS = ["#3f5873", "#e08c47"]
TEACHER_MARKERS = [MARKERS[0], MARKERS[1]]


def load_data(filename):
    return pd.read_csv(os.path.join(DATA_DIR, filename))


def infer_teacher_columns(df):
    col1 = df.columns[1]
    col2 = df.columns[2]

    if "processed" in col1.lower():
        return col2, col1
    if "processed" in col2.lower():
        return col1, col2

    return col1, col2


def prepare_metric_series(cfg, step0_values):
    df = load_data(cfg["filename"])
    metric_name = cfg["filename"].replace(".csv", "")
    original_col, processed_col = infer_teacher_columns(df)

    if metric_name in step0_values and len(df) > 0 and df.iloc[0, 0] != 0:
        step0_val = step0_values[metric_name]
        row0 = pd.DataFrame({
            df.columns[0]: [0],
            original_col: [step0_val],
            processed_col: [step0_val],
        })
        df = pd.concat([row0, df], ignore_index=True)

    return {
        "metric_name": metric_name,
        "steps": df.iloc[:, 0].values,
        "original": df[original_col].values,
        "processed": df[processed_col].values,
    }


def plot_all(output_dir=PLOT_DIR, output_stem="Figure8", close=False):
    metrics = [
        {"filename": "AIME24.csv", "title": "AIME 2024", "ylabel": "Accuracy (avg@16)"},
        {"filename": "AIME25.csv", "title": "AIME 2025", "ylabel": "Accuracy (avg@16)"},
        {"filename": "AMC23.csv", "title": "AMC 2023", "ylabel": "Accuracy (avg@16)"},
        {"filename": "overlap_ratio.csv", "title": "Overlap Ratio", "ylabel": "Overlap Ratio"},
    ]

    fig = plt.figure(figsize=(24, 9.0))
    gs = fig.add_gridspec(1, 2, width_ratios=[1, 1])
    ax_acc = fig.add_subplot(gs[0, 0])
    ax_overlap = fig.add_subplot(gs[0, 1])

    prepared_metrics = [prepare_metric_series(cfg, STEP0_VALUES) for cfg in metrics]

    avg_metric_names = ["AIME24", "AIME25", "AMC23"]
    avg_metrics = [m for m in prepared_metrics if m["metric_name"] in avg_metric_names]

    left_panel_min = float("inf")
    left_panel_max = float("-inf")
    for t_idx, teacher_name in enumerate(TEACHER_NAMES):
        step_frames = []
        for metric in avg_metrics:
            raw_values = metric["original"] if t_idx == 0 else metric["processed"]
            mask = (~pd.isna(raw_values)) & (metric["steps"] <= 200)
            step_frames.append(pd.DataFrame({
                "step": metric["steps"][mask],
                "value": raw_values[mask],
            }))

        combined_df = pd.concat(step_frames, ignore_index=True)
        avg_df = combined_df.groupby("step", as_index=False)["value"].mean().sort_values("step")
        left_panel_min = min(left_panel_min, float(avg_df["value"].min()))
        left_panel_max = max(left_panel_max, float(avg_df["value"].max()))

        ax_acc.plot(
            avg_df["step"].values,
            avg_df["value"].values,
            color=TEACHER_COLORS[t_idx],
            marker=TEACHER_MARKERS[t_idx],
            linestyle="-",
            label=teacher_name,
            linewidth=3.0,
            markersize=12,
            markevery=1,
            alpha=0.9,
            markerfacecolor=TEACHER_COLORS[t_idx],
            markeredgecolor="white",
            markeredgewidth=1.5,
        )

    overlap_metric = next(m for m in prepared_metrics if m["metric_name"] == "overlap_ratio")
    for t_idx, teacher_name in enumerate(TEACHER_NAMES):
        raw_values = overlap_metric["original"] if t_idx == 0 else overlap_metric["processed"]
        mask = (~pd.isna(raw_values)) & (overlap_metric["steps"] <= 200)

        ax_overlap.plot(
            overlap_metric["steps"][mask],
            raw_values[mask],
            color=TEACHER_COLORS[t_idx],
            linestyle="-",
            label=teacher_name,
            linewidth=3.0,
            alpha=0.9,
        )

    ax_acc.set_title("Average Validation Accuracy (avg@16)", fontsize=36, pad=15, fontweight="bold")
    ax_acc.set_xlabel("Training Step", fontsize=28)
    ax_acc.set_ylabel("")
    ax_acc.set_facecolor("white")
    ax_acc.grid(True, alpha=0.3, linestyle="--")
    ax_acc.set_xlim(0, 200)
    ax_acc.set_xticks(np.arange(0, 201, 20))
    y_margin = max(0.01, (left_panel_max - left_panel_min) * 0.12)
    ax_acc.set_ylim(max(0.0, left_panel_min - y_margin), min(0.82, left_panel_max + y_margin))
    ax_acc.tick_params(axis="both", which="major", labelsize=28)
    ax_acc.yaxis.set_major_locator(MaxNLocator(nbins=6))
    for spine in ax_acc.spines.values():
        spine.set_edgecolor("black")

    ax_overlap.set_title("Overlap Ratio", fontsize=36, pad=15, fontweight="bold")
    ax_overlap.set_xlabel("Training Step", fontsize=28)
    ax_overlap.set_ylabel("")
    ax_overlap.set_facecolor("white")
    ax_overlap.grid(True, alpha=0.3, linestyle="--")
    ax_overlap.set_xlim(0, 200)
    ax_overlap.set_xticks(np.arange(0, 201, 20))
    ax_overlap.tick_params(axis="both", which="major", labelsize=28)
    ax_overlap.yaxis.set_major_locator(MaxNLocator(nbins=6))
    for spine in ax_overlap.spines.values():
        spine.set_edgecolor("black")

    fig_legend = fig.legend(
        handles=[
            Line2D(
                [0], [0],
                color=TEACHER_COLORS[0],
                marker=TEACHER_MARKERS[0],
                linestyle="-",
                linewidth=3.0,
                markersize=12,
                markerfacecolor=TEACHER_COLORS[0],
                markeredgecolor="white",
                markeredgewidth=1.5,
                label=TEACHER_NAMES[0],
            ),
            Line2D(
                [0], [0],
                color=TEACHER_COLORS[1],
                marker=TEACHER_MARKERS[1],
                linestyle="-",
                linewidth=3.0,
                markersize=12,
                markerfacecolor=TEACHER_COLORS[1],
                markeredgecolor="white",
                markeredgewidth=1.5,
                label=TEACHER_NAMES[1],
            ),
        ],
        loc="upper center",
        bbox_to_anchor=(0.5, 1.0),
        bbox_transform=fig.transFigure,
        ncol=2,
        fontsize=36,
        frameon=True,
        shadow=False,
        columnspacing=1.5,
        handletextpad=0.6,
        markerscale=1.2,
    )
    fig_legend.get_frame().set_facecolor("none")
    fig_legend.get_frame().set_alpha(1.0)
    fig_legend.get_frame().set_edgecolor("gray")
    fig_legend.get_frame().set_linewidth(0.5)

    plt.tight_layout()
    plt.subplots_adjust(top=0.76)

    export_figure(fig, output_dir=output_dir, output_stem=output_stem, close=close)
    return fig

if "__file__" in globals():
    if __name__ == "__main__":
        plot_all(close=True)
else:
    from IPython.display import display

    fig = plot_all(output_dir=DEFAULT_FIGS_DIR / "4.3", output_stem="4_3_Same")
    display(fig)
    plt.close(fig)
