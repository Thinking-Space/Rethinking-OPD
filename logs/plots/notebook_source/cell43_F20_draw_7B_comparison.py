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

# Inlined appendix 7B_setting Figure1-style comparison

import os
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
import numpy as np

BASE_DIR = os.fspath(ROOT)
DATA_DIR = os.path.join(BASE_DIR, "data", "appendix", "7B_setting")
PLOT_DIR = DEFAULT_FIGS_DIR
os.makedirs(PLOT_DIR, exist_ok=True)

STEP0_VALUES = {
    "AIME24": 0.5520,
    "AIME25": 0.4083,
    "AMC23": 0.8375,
}

TEACHER_NAMES = [
    "Skywork-OR1-Math-7B",
    "DeepSeek-R1-Distill-Qwen-14B",
]
DISPLAY_TEACHER_NAMES = [
    "Skywork-OR1-Math-7B as Teacher",
    "R1-Distill-14B as Teacher",
]

TEACHER_REFERENCE_VALUES = {
    "Skywork-OR1-Math-7B": {
        "AIME24": 0.702,
        "AIME25": 0.546,
        "AMC23": 0.9453125,
    },
    "DeepSeek-R1-Distill-Qwen-14B": {
        "AIME24": 0.6917,
        "AIME25": 0.50625,
        "AMC23": 0.9375,
    },
}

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
USE_ABS_ENTROPY_GAP = True
MAX_STEP = 200


def infer_teacher_columns(df):
    teacher_columns = {}
    for col in df.columns[1:]:
        for teacher_name in TEACHER_NAMES:
            if teacher_name in col:
                teacher_columns[teacher_name] = col
    missing = [teacher_name for teacher_name in TEACHER_NAMES if teacher_name not in teacher_columns]
    if missing:
        raise ValueError(f"Missing teacher columns {missing} in columns: {list(df.columns)}")
    return teacher_columns


def load_val_data(benchmark_name):
    csv_path = os.path.join(DATA_DIR, f"{benchmark_name}.csv")
    df = pd.read_csv(csv_path)
    teacher_columns = infer_teacher_columns(df)

    row0 = {'step': 0}
    for teacher_name in TEACHER_NAMES:
        row0[teacher_columns[teacher_name]] = STEP0_VALUES[benchmark_name]

    df = pd.concat([pd.DataFrame([row0]), df], ignore_index=True)
    return df, teacher_columns


def load_metric_data(filename):
    csv_path = os.path.join(DATA_DIR, filename)
    df = pd.read_csv(csv_path)
    return df, infer_teacher_columns(df)


def plot_all(output_dir=PLOT_DIR, output_stem="Figure19", close=False):
    val_data = {}
    val_columns = {}
    for bm in ["AIME24", "AIME25", "AMC23"]:
        val_data[bm], val_columns[bm] = load_val_data(bm)

    overlap_ratio, overlap_ratio_cols = load_metric_data("overlap_ratio.csv")
    overlap_adv, overlap_adv_cols = load_metric_data("overlap_token_adv.csv")
    stu_entropy, stu_entropy_cols = load_metric_data("stu_entropy.csv")
    tch_entropy, tch_entropy_cols = load_metric_data("tch_entropy.csv")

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
        teacher_columns = val_columns[bm]
        steps = df.iloc[:, 0].to_numpy()

        for t_idx, teacher_name in enumerate(TEACHER_NAMES):
            data_col = teacher_columns[teacher_name]
            values = df[data_col].to_numpy()
            mask = (~pd.isna(values)) & (steps <= MAX_STEP)
            ax.plot(
                steps[mask], values[mask],
                color=TEACHER_COLORS[t_idx],
                marker=TEACHER_MARKERS[t_idx],
                label=DISPLAY_TEACHER_NAMES[t_idx],
                linewidth=3.0,
                markersize=12,
                markevery=1,
                alpha=0.9,
                markerfacecolor=TEACHER_COLORS[t_idx],
                markeredgecolor='white',
                markeredgewidth=1.5,
            )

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
        ax.set_xlim(0, MAX_STEP)
        ax.set_xticks(np.arange(0, MAX_STEP + 1, 20))
        ax.tick_params(axis='both', which='major', labelsize=36)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=6))
        for spine in ax.spines.values():
            spine.set_edgecolor('black')

    entropy_gap = pd.DataFrame()
    entropy_gap['step'] = stu_entropy.iloc[:, 0]
    for t_idx, teacher_name in enumerate(TEACHER_NAMES):
        stu_col = stu_entropy_cols[teacher_name]
        tch_col = tch_entropy_cols[teacher_name]
        raw_gap = stu_entropy[stu_col].to_numpy() - tch_entropy[tch_col].to_numpy()
        entropy_gap[f'gap_{t_idx}'] = np.abs(raw_gap) if USE_ABS_ENTROPY_GAP else raw_gap

    metric_configs = [
        {
            'df': overlap_ratio,
            'columns': overlap_ratio_cols,
            'title': 'Overlap Ratio',
            'ylabel': 'Overlap Ratio',
        },
        {
            'df': overlap_adv,
            'columns': overlap_adv_cols,
            'title': 'Overlap-Token Advantage',
            'ylabel': 'Advantage',
        },
        {
            'df': entropy_gap,
            'columns': None,
            'title': 'Abs Entropy Gap' if USE_ABS_ENTROPY_GAP else 'Entropy Gap',
            'ylabel': '$|$Student - Teacher$|$' if USE_ABS_ENTROPY_GAP else 'Student - Teacher Entropy',
        },
    ]

    for col_idx, cfg in enumerate(metric_configs):
        ax = axes[1, col_idx]
        df = cfg['df']
        steps = df.iloc[:, 0].to_numpy()

        for t_idx, teacher_name in enumerate(TEACHER_NAMES):
            if col_idx == 2:
                data_col = f'gap_{t_idx}'
            else:
                data_col = cfg['columns'][teacher_name]

            raw_values = df[data_col].to_numpy()
            mask = (~pd.isna(raw_values)) & (steps <= MAX_STEP)
            ax.plot(
                steps[mask], raw_values[mask],
                color=TEACHER_COLORS[t_idx],
                label=DISPLAY_TEACHER_NAMES[t_idx],
                linewidth=3.0,
                alpha=0.9,
            )

        ax.set_title(cfg['title'], fontsize=42, pad=15, fontweight='bold')
        ax.set_xlabel('Training Step', fontsize=36)
        ax.set_ylabel('')
        ax.set_facecolor("white")
        ax.grid(True, alpha=0.3, linestyle='--')
        ax.set_xlim(0, MAX_STEP)
        ax.set_xticks(np.arange(0, MAX_STEP + 1, 20))
        ax.tick_params(axis='both', which='major', labelsize=36)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=6))
        for spine in ax.spines.values():
            spine.set_edgecolor('black')

    handles, labels = axes[0, 0].get_legend_handles_labels()
    handles.append(Line2D([0], [0], color='black', linestyle='--', linewidth=2.5))
    labels.append('Teacher Accuracy')
    legend = fig.legend(
        handles, labels,
        loc='upper center',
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
    legend.get_frame().set_facecolor('none')
    legend.get_frame().set_alpha(1.0)
    legend.get_frame().set_edgecolor('gray')
    legend.get_frame().set_linewidth(0.5)

    plt.tight_layout(h_pad=3.0)
    plt.subplots_adjust(top=0.82)

    export_figure(fig, output_dir=output_dir, output_stem=output_stem, close=close)
    return fig

fig = plot_all(output_dir=FIGS_DIR / "appendix" / "7B_setting", output_stem="7B_5_1_combined")
display(fig)
plt.close(fig)
