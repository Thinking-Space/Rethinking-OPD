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

# Inlined from draw_5_1_combined.py

import os
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
import numpy as np

# --- ⚙️ Configuration ---
BASE_DIR = os.fspath(ROOT)
VAL_DIR = os.path.join(BASE_DIR, "data", "5.1", "val")
METRIC_DIR = os.path.join(BASE_DIR, "data", "5.1", "metric")
PLOT_DIR = DEFAULT_FIGS_DIR
os.makedirs(PLOT_DIR, exist_ok=True)

STEP0_VALUES = {
    "AIME24": 0.2791,
    "AIME25": 0.225,
    "AMC23": 0.6272,
}

# Legend names for the two teacher columns
# Column 0 (first data column) → DeepSeek-R1-Distill-Qwen-7B
# Column 1 (second data column) → JustRL 1.5B
TEACHER_NAMES = [
    "JustRL-1.5B as Teacher",
    "R1-Distill-7B as Teacher",
]

# We want JustRL to be first.
# JustRL is column index 1 in the data files, DeepSeek-7B is index 0.
# So TEACHER_COL_INDICES dictates which data column corresponds to which teacher in TEACHER_NAMES.
TEACHER_COL_INDICES = [1, 0]

# Teacher reference performance for each benchmark
TEACHER_REFERENCE_VALUES = {
    "JustRL-1.5B as Teacher": {
        "AIME24": 0.5416,
        "AIME25": 0.3687,
        "AMC23": 0.8230,
    },
    "R1-Distill-7B as Teacher": {
        "AIME24": 0.5520,
        "AIME25": 0.4083,
        "AMC23": 0.8375,
    },
}

# --- 🎨 Enhanced Plotting Style (following draw_hyperparameters.py) ---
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
    'xtick.labelsize': 36,
    'ytick.labelsize': 36,
    'legend.fontsize': 24,
    'legend.title_fontsize': 28,
    'lines.linewidth': 2.5,
    'lines.markersize': 10,
    'axes.linewidth': 1.2,
})

TEACHER_COLORS = ["#003f75", "#a6192e"]
TEACHER_MARKERS = [MARKERS[0], MARKERS[1]]

# Default to plotting the absolute entropy gap.
USE_ABS_ENTROPY_GAP = True


def compute_sma(values, window=10):
    """Compute simple moving average with edge handling."""
    return pd.Series(values).rolling(window=window, center=True, min_periods=1).mean()


def load_val_data(benchmark_name):
    """Load validation CSV and prepend step-0 baseline row."""
    csv_path = os.path.join(VAL_DIR, f"{benchmark_name}.csv")
    df = pd.read_csv(csv_path)
    cols = df.columns.tolist()  # step, col1, col2

    # Prepend step 0
    step0_val = STEP0_VALUES[benchmark_name]
    row0 = pd.DataFrame({cols[0]: [0], cols[1]: [step0_val], cols[2]: [step0_val]})
    df = pd.concat([row0, df], ignore_index=True)
    return df


def load_metric_data(filename):
    """Load a metric CSV from METRIC_DIR."""
    csv_path = os.path.join(METRIC_DIR, filename)
    return pd.read_csv(csv_path)


def plot_all(output_dir=PLOT_DIR, output_stem="Figure1", close=False):
    # ========================
    # Load data
    # ========================
    val_data = {}
    for bm in ["AIME24", "AIME25", "AMC23"]:
        val_data[bm] = load_val_data(bm)

    overlap_ratio = load_metric_data("overlap_ratio.csv")
    overlap_adv = load_metric_data("overlap_token_adv.csv")
    stu_entropy = load_metric_data("stu_entropy.csv")
    tch_entropy = load_metric_data("tch_entropy.csv")

    # ========================
    # Create 2×3 figure
    # ========================
    fig, axes = plt.subplots(2, 3, figsize=(36, 16))

    # ---------- Row 1: Validation Performance ----------
    benchmarks = ["AIME24", "AIME25", "AMC23"]
    titles_row1 = [
        "AIME 2024 Accuracy (avg@16)",
        "AIME 2025 Accuracy (avg@16)",
        "AMC 2023 Accuracy (avg@16)",
    ]

    for col_idx, (bm, title) in enumerate(zip(benchmarks, titles_row1)):
        ax = axes[0, col_idx]
        df = val_data[bm]
        step_col = df.columns[0]
        steps = df[step_col].values

        for t_idx in range(2):
            data_col_idx = TEACHER_COL_INDICES[t_idx]
            data_col = df.columns[1 + data_col_idx]
            values = df[data_col].values
            # Drop NaN tail and truncate to 200 steps
            mask = (~pd.isna(values)) & (steps <= 200)
            ax.plot(
                steps[mask], values[mask],
                color=TEACHER_COLORS[t_idx],
                marker=TEACHER_MARKERS[t_idx],
                label=TEACHER_NAMES[t_idx],
                linewidth=3.0,
                markersize=12,
                markevery=1,
                alpha=0.9,
                markerfacecolor=TEACHER_COLORS[t_idx],
                markeredgecolor='white',
                markeredgewidth=1.5,
            )

            teacher_name = TEACHER_NAMES[t_idx]
            teacher_ref_value = TEACHER_REFERENCE_VALUES[teacher_name][bm]
            ax.axhline(
                y=teacher_ref_value,
                color=TEACHER_COLORS[t_idx],
                linestyle='--',
                linewidth=2.5,
                alpha=0.9,
                label='_nolegend_',
            )

        ax.set_title(title, fontsize=42, pad=15, fontweight='bold')
        ax.set_xlabel('Training Step', fontsize=36)
        ax.set_ylabel('')
        ax.set_facecolor("white")
        ax.grid(True, alpha=0.3, linestyle='--')

        ax.set_xlim(0, 200)

        max_step = 200
        x_ticks = np.arange(0, max_step + 1, 20)
        ax.set_xticks(x_ticks)
        ax.tick_params(axis='both', which='major', labelsize=36)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=6))
        for spine in ax.spines.values():
            spine.set_edgecolor('black')
        if col_idx == 0:
            y_min, y_max = ax.get_ylim()
            ax.set_ylim(y_min, y_max + 0.01)

    # ---------- Row 2: Metrics ----------
    metric_configs = [
        {
            "df": overlap_ratio,
            "title": "Overlap Ratio",
            "ylabel": "Overlap Ratio",
        },
        {
            "df": overlap_adv,
            "title": "Overlap-Token Advantage",
            "ylabel": "Advantage",
        },
        {
            "df": None,  # will compute entropy gap
            "title": "Abs Entropy Gap" if USE_ABS_ENTROPY_GAP else "Entropy Gap",
            "ylabel": "$|$Student - Teacher$|$" if USE_ABS_ENTROPY_GAP else "Student - Teacher Entropy",
        },
    ]

    # Compute entropy gap: student entropy - teacher entropy
    # Align on step column; both have same steps
    stu_step_col = stu_entropy.columns[0]
    tch_step_col = tch_entropy.columns[0]

    entropy_gap = pd.DataFrame()
    entropy_gap['step'] = stu_entropy[stu_step_col]
    for t_idx in range(2):
        data_col_idx = TEACHER_COL_INDICES[t_idx]
        stu_col = stu_entropy.columns[1 + data_col_idx]
        tch_col = tch_entropy.columns[1 + data_col_idx]
        raw_gap = stu_entropy[stu_col].values - tch_entropy[tch_col].values
        entropy_gap[f'gap_{t_idx}'] = np.abs(raw_gap) if USE_ABS_ENTROPY_GAP else raw_gap
    metric_configs[2]["df"] = entropy_gap

    for col_idx, cfg in enumerate(metric_configs):
        ax = axes[1, col_idx]
        df = cfg["df"]
        max_step = 200

        step_col = df.columns[0]
        steps = df[step_col].values

        for t_idx in range(2):
            if col_idx == 2:
                data_col = f'gap_{t_idx}'
            else:
                data_col_idx = TEACHER_COL_INDICES[t_idx]
                data_col = df.columns[1 + data_col_idx]

            raw_values = df[data_col].values
            # Truncate the bottom-row metrics to 180 steps.
            mask = (~pd.isna(raw_values)) & (steps <= max_step)
            s = steps[mask]
            v = raw_values[mask]

            ax.plot(
                s, v,
                color=TEACHER_COLORS[t_idx],
                label=TEACHER_NAMES[t_idx],
                linewidth=3.0,
                alpha=0.9,
            )

        ax.set_title(cfg["title"], fontsize=42, pad=15, fontweight='bold')
        ax.set_xlabel('Training Step', fontsize=36)
        ax.set_ylabel('')
        ax.set_facecolor("white")
        ax.grid(True, alpha=0.3, linestyle='--')
        ax.set_xlim(0, max_step)
        x_ticks = np.arange(0, max_step + 1, 20)
        ax.set_xticks(x_ticks)
        ax.tick_params(axis='both', which='major', labelsize=36)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=6))
        for spine in ax.spines.values():
            spine.set_edgecolor('black')

    # ========================
    # Shared legend at the top
    # ========================
    handles, labels = axes[0, 0].get_legend_handles_labels()
    handles.append(Line2D([0], [0], color='black', linestyle='--', linewidth=2.5))
    labels.append('Teacher Accuracy')
    legend = fig.legend(
        handles, labels,
        loc='upper center',
        bbox_to_anchor=(0.5, 0.995),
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
    legend.get_frame().set_facecolor('none')
    legend.get_frame().set_alpha(1.0)
    legend.get_frame().set_edgecolor('gray')
    legend.get_frame().set_linewidth(0.5)

    plt.tight_layout(rect=[0, 0.02, 1, 0.90], h_pad=3.0)

    # Save
    export_figure(fig, output_dir=output_dir, output_stem=output_stem, close=close)
    return fig

fig = plot_all(output_dir=FIGS_DIR / "5.1", output_stem="5_1_combined")
display(fig)
plt.close(fig)
