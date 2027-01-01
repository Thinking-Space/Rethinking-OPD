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

# Inlined from draw_4_2.py

import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.ticker import MaxNLocator


BASE_DIR = os.fspath(ROOT)
DATA_DIR = os.path.join(BASE_DIR, "data", "4.2")
PLOT_DIR = DEFAULT_FIGS_DIR
os.makedirs(PLOT_DIR, exist_ok=True)

MAX_STEP = 200
USE_ABS_ENTROPY_GAP = True

STEP0_VALUES = {
    "AIME24": 0.0188,
    "AIME25": 0.0167,
    "AMC23": 0.1152,
}

TEACHER_NAMES = [
    "Qwen3-1.7B-SFT (SFT+OPD)",
    "Qwen3-1.7B-Base (Only OPD)",
]
TEACHER_COL_INDICES = [0, 1]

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
    "xtick.labelsize": 36,
    "ytick.labelsize": 36,
    "legend.fontsize": 24,
    "legend.title_fontsize": 28,
    "lines.linewidth": 2.5,
    "lines.markersize": 10,
    "axes.linewidth": 1.2,
})

TEACHER_COLORS = ["#3f5873", "#e08c47"]
TEACHER_MARKERS = [MARKERS[0], MARKERS[1]]


def load_val_data(benchmark_name):
    """Load validation CSV and ensure a shared step-0 baseline exists."""
    csv_path = os.path.join(DATA_DIR, f"{benchmark_name}.csv")
    df = pd.read_csv(csv_path)
    cols = df.columns.tolist()

    step_col = cols[0]
    baseline = STEP0_VALUES[benchmark_name]

    if (df[step_col] == 0).any():
        idx0 = df.index[df[step_col] == 0][0]
        for col in cols[1:3]:
            if pd.isna(df.at[idx0, col]):
                df.at[idx0, col] = baseline
    else:
        row0 = pd.DataFrame({cols[0]: [0], cols[1]: [baseline], cols[2]: [baseline]})
        df = pd.concat([row0, df], ignore_index=True)

    return df


def load_metric_data(filename):
    return pd.read_csv(os.path.join(DATA_DIR, filename))


def build_entropy_gap(stu_entropy, tch_entropy):
    entropy_gap = pd.DataFrame()
    entropy_gap["step"] = stu_entropy.iloc[:, 0]

    for t_idx in range(2):
        data_col_idx = TEACHER_COL_INDICES[t_idx]
        stu_col = stu_entropy.columns[1 + data_col_idx]
        tch_col = tch_entropy.columns[1 + data_col_idx]
        raw_gap = stu_entropy[stu_col].values - tch_entropy[tch_col].values
        entropy_gap[f"gap_{t_idx}"] = np.abs(raw_gap) if USE_ABS_ENTROPY_GAP else raw_gap

    return entropy_gap


def style_axis(ax, title, ylabel, max_step):
    ax.set_title(title, fontsize=42, pad=15, fontweight="bold")
    ax.set_xlabel("Training Step", fontsize=36)
    ax.set_ylabel("")
    ax.set_facecolor("white")
    ax.grid(True, alpha=0.3, linestyle="--")
    ax.set_xlim(0, max_step)
    ax.set_xticks(np.arange(0, max_step + 1, 20))
    ax.tick_params(axis="both", which="major", labelsize=36)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=6))
    for spine in ax.spines.values():
        spine.set_edgecolor("black")


def plot_all(output_dir=PLOT_DIR, output_stem="Figure7", close=False):
    val_data = {bm: load_val_data(bm) for bm in ["AIME24", "AIME25", "AMC23"]}

    overlap_ratio = load_metric_data("overlap_ratio.csv")
    overlap_adv = load_metric_data("overlap_token_adv.csv")
    stu_entropy = load_metric_data("stu_entopy.csv")
    tch_entropy = load_metric_data("tch_entropy.csv")
    entropy_gap = build_entropy_gap(stu_entropy, tch_entropy)

    fig, axes = plt.subplots(2, 3, figsize=(36, 16))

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
            mask = (~pd.isna(values)) & (steps <= MAX_STEP)

            ax.plot(
                steps[mask],
                values[mask],
                color=TEACHER_COLORS[t_idx],
                marker=TEACHER_MARKERS[t_idx],
                label=TEACHER_NAMES[t_idx],
                linewidth=3.0,
                markersize=12,
                markevery=1,
                alpha=0.9,
                markerfacecolor=TEACHER_COLORS[t_idx],
                markeredgecolor="white",
                markeredgewidth=1.5,
            )

        style_axis(ax, title, "Accuracy (avg@16)", MAX_STEP)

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
            "df": entropy_gap,
            "title": "Abs Entropy Gap" if USE_ABS_ENTROPY_GAP else "Entropy Gap",
            "ylabel": "$|$Student - Teacher$|$" if USE_ABS_ENTROPY_GAP else "Student - Teacher Entropy",
        },
    ]

    for col_idx, cfg in enumerate(metric_configs):
        ax = axes[1, col_idx]
        df = cfg["df"]
        step_col = df.columns[0]
        steps = df[step_col].values

        for t_idx in range(2):
            if col_idx == 2:
                data_col = f"gap_{t_idx}"
            else:
                data_col_idx = TEACHER_COL_INDICES[t_idx]
                data_col = df.columns[1 + data_col_idx]

            raw_values = df[data_col].values
            mask = (~pd.isna(raw_values)) & (steps <= MAX_STEP)

            ax.plot(
                steps[mask],
                raw_values[mask],
                color=TEACHER_COLORS[t_idx],
                label=TEACHER_NAMES[t_idx],
                linewidth=3.0,
                alpha=0.9,
            )

        style_axis(ax, cfg["title"], cfg["ylabel"], MAX_STEP)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    legend = fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.985),
        bbox_transform=fig.transFigure,
        ncol=2,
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

    plt.tight_layout(h_pad=3.0)
    plt.subplots_adjust(top=0.8)

    export_figure(fig, output_dir=output_dir, output_stem=output_stem, close=close)
    return fig

fig = plot_all(output_dir=FIGS_DIR / "4.2", output_stem="4_2_combined")
display(fig)
plt.close(fig)
