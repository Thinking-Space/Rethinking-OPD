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

# Inlined from draw_3_1_metrics.py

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
DATA_DIR = os.path.join(BASE_DIR, "data", "3.1")
PLOT_DIR = DEFAULT_FIGS_DIR
os.makedirs(PLOT_DIR, exist_ok=True)

TEACHER_NAMES = [
    "Qwen3-4B-Base-GRPO",
    "Qwen3-4B (Non-thinking)"
]
TEACHER_REFERENCE_VALUES = {
    "Qwen3-4B-Base-GRPO": np.mean([0.204, 0.242, 0.599]),
    "Qwen3-4B (Non-thinking)": np.mean([0.212, 0.210, 0.700]),
}

# Indices maps to columns in CSV (1-indexed over step col):
# Column 1 -> Qwen3-4B-base-GRPO
# Column 2 -> Qwen3-4B(non-think)
TEACHER_COL_INDICES = [0, 1]

# --- Enhanced Plotting Style ---
CUSTOM_PALETTE = sns.color_palette("tab10")
MARKERS = ['o', 's', '^', 'D', 'v', '<', '>', 'p', '*', 'h']

sns.set_theme(style="whitegrid", palette=CUSTOM_PALETTE)
plt.rcParams.update({
    'text.usetex': True,
    'text.latex.preamble': r'\renewcommand{\seriesdefault}{\bfdefault}',
    'font.family': 'serif',
    'font.serif': ['Computer Modern Roman'],
    'font.size': 24,
    'axes.labelsize': 20,
    'axes.titlesize': 23,
    'xtick.labelsize': 28,
    'ytick.labelsize': 28,
    'legend.fontsize': 24,
    'legend.title_fontsize': 28,
    'lines.linewidth': 2.5,
    'lines.markersize': 10,
    'axes.linewidth': 1.2,
})

TEACHER_COLORS = ["#4C1D95", "#F28E2B"]
TEACHER_MARKERS = [MARKERS[0], MARKERS[1]]

def compute_sma(values, window=10):
    """Compute simple moving average with edge handling."""
    return pd.Series(values).rolling(window=window, center=True, min_periods=1).mean()

def load_data(filename):
    """Load CSV from DATA_DIR."""
    return pd.read_csv(os.path.join(DATA_DIR, filename))

def prepare_metric_series(cfg, step0_values):
    """Load one metric CSV and add the optional step-0 row in memory."""
    df = load_data(cfg["filename"])
    metric_name = cfg["filename"].replace(".csv", "")

    base_col = df.columns[1 + TEACHER_COL_INDICES[0]]
    nonthink_col = df.columns[1 + TEACHER_COL_INDICES[1]]

    if metric_name in step0_values:
        step0_val = step0_values[metric_name]
        if len(df) > 0 and df.iloc[0, 0] != 0:
            row0 = pd.DataFrame({
                df.columns[0]: [0],
                base_col: [step0_val],
                nonthink_col: [step0_val]
            })
            df = pd.concat([row0, df], ignore_index=True)

    step_col = df.columns[0]
    return {
        "metric_name": metric_name,
        "steps": df[step_col].values,
        "base": df[base_col].to_numpy(),
        "nonthink": df[nonthink_col].to_numpy(),
    }

def plot_all(output_dir=PLOT_DIR, output_stem="Figure3", close=False):
    # Metrics to plot
    metrics = [
        {"filename": "AIME24.csv", "title": "AIME 2024", "ylabel": "Accuracy (avg@16)", "smooth": False},
        {"filename": "AIME25.csv", "title": "AIME 2025", "ylabel": "Accuracy (avg@16)", "smooth": False},
        {"filename": "AMC23.csv", "title": "AMC 2023", "ylabel": "Accuracy (avg@16)", "smooth": False},
        {"filename": "overlap_ratio.csv", "title": "Overlap Ratio", "ylabel": "Overlap Ratio", "smooth": False},
    ]

    fig = plt.figure(figsize=(24, 9.6))
    gs = fig.add_gridspec(1, 2, width_ratios=[1, 1])
    ax_acc = fig.add_subplot(gs[0, 0])
    ax_overlap = fig.add_subplot(gs[0, 1])

    STEP0_VALUES = {
        "AIME24": 0.0188,
        "AIME25": 0.0167,
        "AMC23": 0.1152
    }

    prepared_metrics = [prepare_metric_series(cfg, STEP0_VALUES) for cfg in metrics]

    avg_metric_names = ["AIME24", "AIME25", "AMC23"]
    avg_metrics = [m for m in prepared_metrics if m["metric_name"] in avg_metric_names]

    left_panel_max = 0.0
    for t_idx, teacher_name in enumerate(TEACHER_NAMES):
        step_frames = []
        for metric in avg_metrics:
            raw_values = metric["base"] if t_idx == 0 else metric["nonthink"]
            mask = (~pd.isna(raw_values)) & (metric["steps"] <= 200)
            step_frames.append(pd.DataFrame({
                "step": metric["steps"][mask],
                "value": raw_values[mask],
            }))

        combined_df = pd.concat(step_frames, ignore_index=True)
        avg_df = combined_df.groupby("step", as_index=False)["value"].mean().sort_values("step")
        left_panel_max = max(
            left_panel_max,
            float(avg_df["value"].max()),
            float(TEACHER_REFERENCE_VALUES[teacher_name]),
        )

        ax_acc.plot(
            avg_df["step"].values,
            avg_df["value"].values,
            color=TEACHER_COLORS[t_idx],
            marker=TEACHER_MARKERS[t_idx],
            linestyle='-',
            label=teacher_name,
            linewidth=3.0,
            markersize=12,
            markevery=1,
            alpha=0.9,
            markerfacecolor=TEACHER_COLORS[t_idx],
            markeredgecolor='white',
            markeredgewidth=1.5,
        )
        ax_acc.axhline(
            y=TEACHER_REFERENCE_VALUES[teacher_name],
            color=TEACHER_COLORS[t_idx],
            linestyle='--',
            linewidth=2.0,
            alpha=0.7,
        )

    overlap_metric = next(m for m in prepared_metrics if m["metric_name"] == "overlap_ratio")
    for t_idx, teacher_name in enumerate(TEACHER_NAMES):
        raw_values = overlap_metric["base"] if t_idx == 0 else overlap_metric["nonthink"]
        mask = (~pd.isna(raw_values)) & (overlap_metric["steps"] <= 200)
        s = overlap_metric["steps"][mask]
        v = raw_values[mask]

        ax_overlap.plot(
            s, v,
            color=TEACHER_COLORS[t_idx],
            linestyle='-',
            label=teacher_name,
            linewidth=3.0,
            alpha=0.9,
        )

    acc_title = "Average Validation Accuracy (avg@16)"
    ax_acc.set_xlabel('Training Step', fontsize=28)
    ax_acc.set_ylabel('')
    ax_acc.set_facecolor("white")
    ax_acc.grid(True, alpha=0.3, linestyle='--')
    ax_acc.set_xlim(0, 200)
    ax_acc.set_xticks(np.arange(0, 201, 20))
    ax_acc.set_ylim(0, min(0.82, left_panel_max + 0.04))
    ax_acc.tick_params(axis='both', which='major', labelsize=28)
    ax_acc.yaxis.set_major_locator(MaxNLocator(nbins=6))
    for spine in ax_acc.spines.values():
        spine.set_edgecolor('black')

    overlap_title = "Overlap Ratio"
    ax_overlap.set_xlabel('Training Step', fontsize=28)
    ax_overlap.set_ylabel('')
    ax_overlap.set_facecolor("white")
    ax_overlap.grid(True, alpha=0.3, linestyle='--')
    ax_overlap.set_xlim(0, 200)
    ax_overlap.set_xticks(np.arange(0, 201, 20))
    ax_overlap.tick_params(axis='both', which='major', labelsize=28)
    ax_overlap.yaxis.set_major_locator(MaxNLocator(nbins=6))
    for spine in ax_overlap.spines.values():
        spine.set_edgecolor('black')

    fig_legend = fig.legend(
        handles=[
            Line2D(
                [0], [0],
                color=TEACHER_COLORS[0],
                marker=TEACHER_MARKERS[0],
                linestyle='-',
                linewidth=3.0,
                markersize=12,
                markerfacecolor=TEACHER_COLORS[0],
                markeredgecolor='white',
                markeredgewidth=1.5,
                label=f"{TEACHER_NAMES[0]} As Teacher",
            ),
            Line2D(
                [0], [0],
                color=TEACHER_COLORS[1],
                marker=TEACHER_MARKERS[1],
                linestyle='-',
                linewidth=3.0,
                markersize=12,
                markerfacecolor=TEACHER_COLORS[1],
                markeredgecolor='white',
                markeredgewidth=1.5,
                label=f"{TEACHER_NAMES[1]} As Teacher",
            ),
            Line2D([0], [0], color='black', linestyle='--', linewidth=2.0, label='Teacher Accuracy'),
        ],
        loc='upper center',
        bbox_to_anchor=(0.5, 1.0),
        bbox_transform=fig.transFigure,
        ncol=3,
        fontsize=26,
        frameon=True,
        shadow=False,
        columnspacing=1.5,
        handletextpad=0.6,
        markerscale=1.0,
    )
    fig_legend.get_frame().set_facecolor('none')
    fig_legend.get_frame().set_alpha(1.0)
    fig_legend.get_frame().set_edgecolor('gray')
    fig_legend.get_frame().set_linewidth(0.5)

    plt.tight_layout(rect=[0, 0.02, 1, 0.82])

    acc_box = ax_acc.get_position()
    overlap_box = ax_overlap.get_position()
    title_y = max(acc_box.y1, overlap_box.y1) + 0.008
    fig.text(
        (acc_box.x0 + acc_box.x1) / 2,
        title_y,
        acc_title,
        ha='center',
        va='bottom',
        fontsize=36,
        fontweight='bold',
    )
    fig.text(
        (overlap_box.x0 + overlap_box.x1) / 2,
        title_y,
        overlap_title,
        ha='center',
        va='bottom',
        fontsize=36,
        fontweight='bold',
    )

    export_figure(fig, output_dir=output_dir, output_stem=output_stem, close=close)
    return fig

if "__file__" in globals():
    if __name__ == "__main__":
        plot_all(close=True)
else:
    from IPython.display import display

    fig = plot_all(output_dir=DEFAULT_FIGS_DIR / "3.1", output_stem="3_1_metrics")
    display(fig)
    plt.close(fig)
