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

# Inlined from draw_6_1.py

import os
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np
from plot_helpers import DEFAULT_FIGS_DIR, export_figure

# --- ⚙️ Configuration ---
BASE_DIR = os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else os.getcwd()
DATA_DIR = os.path.join(BASE_DIR, "data", "6.1")
PLOT_DIR = DEFAULT_FIGS_DIR
os.makedirs(PLOT_DIR, exist_ok=True)

MAX_STEP = 260

# Column index (0-based from the data columns, i.e. columns[1:]) and legend name
# Col 0 (data col 0): 10240 -> 10K
# Col 1 (data col 1): 15360 -> 15K
# Col 2 (data col 2): 512  -> 0.5K
# Col 3 (data col 3): 1024 -> 1K
# Col 4 (data col 4): 7168 -> 7K
# Col 5 (data col 5): 3072 -> 3K

# We order by response length: 0.5K, 1K, 3K, 7K, 10K, 15K
SERIES_CONFIG = [
    {"data_col_idx": 2, "name": "0.5K"},
    {"data_col_idx": 3, "name": "1K"},
    {"data_col_idx": 5, "name": "3K"},
    {"data_col_idx": 4, "name": "7K"},
    {"data_col_idx": 0, "name": "10K"},
    {"data_col_idx": 1, "name": "15K"},
]

# --- 🎨 Enhanced Plotting Style ---
CUSTOM_PALETTE = sns.color_palette("tab10")
sns.set_theme(style="whitegrid", palette=CUSTOM_PALETTE)
plt.rcParams.update({
    'text.usetex': True,
    'text.latex.preamble': r'\renewcommand{\seriesdefault}{\bfdefault}',
    'font.family': 'serif',
    'font.serif': ['Computer Modern Roman'],
    'font.size': 24,
    'axes.labelsize': 24,
    'axes.titlesize': 23,
    'xtick.labelsize': 44,
    'ytick.labelsize': 44,
    'legend.fontsize': 28,
    'legend.title_fontsize': 28,
    'lines.linewidth': 2.5,
    'lines.markersize': 10,
    'axes.linewidth': 1.2,
})

# Custom colors with better distinction for 10K vs 15K
SERIES_COLORS = [
    CUSTOM_PALETTE[0],           # 0.5K  - blue
    CUSTOM_PALETTE[1],           # 1K    - orange
    CUSTOM_PALETTE[2],           # 3K    - green
    CUSTOM_PALETTE[3],           # 7K    - red
    '#7B2D8E',                   # 10K   - deep purple
    '#D4A017',                   # 15K   - dark golden
]


def load_data(filename):
    """Load a CSV from DATA_DIR."""
    csv_path = os.path.join(DATA_DIR, filename)
    return pd.read_csv(csv_path)


def plot_all(output_dir=PLOT_DIR, output_stem="Figure11", close=False):
    # Load data
    overlap_df = load_data("overlap_ratio.csv")
    entropy_df = load_data("entropy.csv")
    grad_norm_df = load_data("grad_norm.csv")

    # ========================
    # Create 1×3 figure
    # ========================
    fig, axes = plt.subplots(1, 3, figsize=(38, 10.5))

    metric_configs = [
        {
            "df": overlap_df,
            "title": "Overlap Ratio",
            "ylabel": "Overlap Ratio",
        },
        {
            "df": entropy_df,
            "title": "Student Entropy",
            "ylabel": "Entropy",
        },
        {
            "df": grad_norm_df,
            "title": "Grad Norm",
            "ylabel": "Grad Norm",
        },
    ]

    for col_idx, cfg in enumerate(metric_configs):
        ax = axes[col_idx]
        df = cfg["df"]
        step_col = df.columns[0]
        steps = df[step_col].values

        for s_idx, sconf in enumerate(SERIES_CONFIG):
            data_col = df.columns[1 + sconf["data_col_idx"]]
            raw_values = df[data_col].values

            # Get valid data
            valid_mask = ~pd.isna(raw_values)
            s = steps[valid_mask].copy()
            v = raw_values[valid_mask].copy()

            # Truncate to MAX_STEP
            trunc_mask = s <= MAX_STEP
            s = s[trunc_mask]
            v = v[trunc_mask]

            ax.plot(
                s, v,
                color=SERIES_COLORS[s_idx],
                label=sconf["name"],
                linewidth=3.0,
                alpha=0.9,
            )

        ax.set_title(cfg["title"], fontsize=46, pad=15, fontweight='bold')
        ax.set_xlabel('Training Step', fontsize=44)
        ax.set_ylabel('')
        ax.set_facecolor("white")
        ax.grid(True, alpha=0.3, linestyle='--')

        ax.set_xlim(0, MAX_STEP)
        x_ticks = np.array([0, 40, 80, 120, 160, 200, 240, 260])
        ax.set_xticks(x_ticks)
        ax.tick_params(axis='both', which='major', labelsize=44)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=6))
        for spine in ax.spines.values():
            spine.set_edgecolor('black')

    # ========================
    # Shared legend at the top
    # ========================
    handles, labels = axes[0].get_legend_handles_labels()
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

    plt.tight_layout()
    plt.subplots_adjust(top=0.72)

    # Save
    export_figure(fig, output_dir=output_dir, output_stem=output_stem, close=close)
    return fig

if "__file__" in globals():
    if __name__ == "__main__":
        plot_all(close=True)
else:
    from IPython.display import display

    fig = plot_all(output_dir=DEFAULT_FIGS_DIR / "6.1.2", output_stem="6_1_resp_length")
    display(fig)
    plt.close(fig)
