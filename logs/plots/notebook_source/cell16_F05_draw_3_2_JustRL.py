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

# Inlined from draw_3_2_JustRL.py

import os
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
import numpy as np

# --- ⚙️ Configuration ---
BASE_DIR = os.fspath(ROOT)
VAL_DIR = os.path.join(BASE_DIR, "data", "3.2", "JustRL")
PLOT_DIR = DEFAULT_FIGS_DIR
os.makedirs(PLOT_DIR, exist_ok=True)

# Step 0 baseline values for each benchmark
STEP0_VALUES = {
    "AIME24": 0.2791,
    "AIME25": 0.225,
    "AMC23": 0.6272,
}

TEACHER_REFERENCE_VALUES = {
    "R1-Distill-1.5B as Teacher": {
        "AIME24": 0.2791,
        "AIME25": 0.2250,
        "AMC23": 0.6272,
    },
    "R1-Distill-7B as Teacher": {
        "AIME24": 0.5520,
        "AIME25": 0.4083,
        "AMC23": 0.8375,
    },
}

TEACHER_NAMES = [
    "R1-Distill-1.5B as Teacher",
    "R1-Distill-7B as Teacher",
]

TEACHER_COL_INDICES = [0, 1]

# --- 🎨 Enhanced Plotting Style ---
CUSTOM_PALETTE = sns.color_palette("tab10")
MARKERS = ['o', 's', '^', 'D', 'v', '<', '>', 'p', '*', 'h']

sns.set_theme(style="whitegrid", palette=CUSTOM_PALETTE)
plt.rcParams.update({
    'text.usetex': True,
    'text.latex.preamble': r'\renewcommand{\seriesdefault}{\bfdefault}',
    'font.family': 'serif',
    'font.serif': ['Computer Modern Roman'],
    'font.size': 24,
    'axes.labelsize': 24,
    'axes.titlesize': 23,
    'xtick.labelsize': 30,
    'ytick.labelsize': 30,
    'legend.fontsize': 24,
    'legend.title_fontsize': 28,
    'lines.linewidth': 2.5,
    'lines.markersize': 10,
    'axes.linewidth': 1.2,
})

TEACHER_COLORS = ["#4C1D95", "#F28E2B"]
TEACHER_MARKERS = [MARKERS[0], MARKERS[1]]


def load_val_data(benchmark_name):
    csv_path = os.path.join(VAL_DIR, f"{benchmark_name}.csv")
    df = pd.read_csv(csv_path)
    return df


def plot_all(output_dir=PLOT_DIR, output_stem="Figure6", close=False):
    val_data = {}
    for bm in ["AIME24", "AIME25", "AMC23"]:
        val_data[bm] = load_val_data(bm)

    teacher_names = TEACHER_NAMES

    fig, axes = plt.subplots(1, 3, figsize=(30, 8.8))

    benchmarks = ["AIME24", "AIME25", "AMC23"]
    titles = ["AIME 2024 Accuracy (avg@16)", "AIME 2025 Accuracy (avg@16)", "AMC 2023 Accuracy (avg@16)"]

    for col_idx, (bm, title) in enumerate(zip(benchmarks, titles)):
        ax = axes[col_idx]
        df = val_data[bm]
        step_col = df.columns[0]
        steps = df[step_col].values

        for t_idx in range(2):
            data_col_idx = TEACHER_COL_INDICES[t_idx]
            data_col = df.columns[1 + data_col_idx]
            values = df[data_col].values
            
            mask = (~pd.isna(values)) & (steps <= 620)
            ax.plot(
                steps[mask], values[mask],
                color=TEACHER_COLORS[t_idx],
                marker=TEACHER_MARKERS[t_idx],
                label=teacher_names[t_idx],
                linewidth=3.0,
                markersize=12,
                markevery=1,
                alpha=0.9,
                markerfacecolor=TEACHER_COLORS[t_idx],
                markeredgecolor='white',
                markeredgewidth=1.5,
            )

            teacher_name = teacher_names[t_idx]
            teacher_ref_value = TEACHER_REFERENCE_VALUES[teacher_name][bm]
            ax.axhline(
                y=teacher_ref_value,
                color=TEACHER_COLORS[t_idx],
                linestyle='--',
                linewidth=2.5,
                alpha=0.9,
                label='_nolegend_',
            )

        ax.set_title(title, fontsize=36, pad=15, fontweight='bold')
        ax.set_xlabel('Training Step', fontsize=30)
        ax.set_ylabel('')
        ax.set_facecolor("white")
        ax.grid(True, alpha=0.3, linestyle='--')

        ax.set_xlim(0, 620)

        max_step = 620
        x_ticks = np.arange(0, max_step + 1, 100)
        ax.set_xticks(x_ticks)
        ax.tick_params(axis='both', which='major', labelsize=30)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=6))
        for spine in ax.spines.values():
            spine.set_edgecolor('black')
        if col_idx == 0:
            y_min, y_max = ax.get_ylim()
            ax.set_ylim(y_min, y_max + 0.02)

    handles, labels = axes[0].get_legend_handles_labels()
    handles.append(Line2D([0], [0], color='black', linestyle='--', linewidth=2.5, alpha=0.9))
    labels.append('Teacher Accuracy')
    legend = fig.legend(
        handles, labels,
        loc='upper center',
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
    legend.get_frame().set_facecolor('none')
    legend.get_frame().set_alpha(1.0)
    legend.get_frame().set_edgecolor('gray')
    legend.get_frame().set_linewidth(0.5)

    plt.tight_layout()
    plt.subplots_adjust(top=0.73)

    export_figure(fig, output_dir=output_dir, output_stem=output_stem, close=close)
    return fig

fig = plot_all(output_dir=FIGS_DIR / "3.2" / "JustRL", output_stem="JustRL_val")
display(fig)
plt.close(fig)
