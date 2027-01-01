# Rethinking OPD: Plotting Scripts for arXiv v3

The original code came from `fig/draw.ipynb` inside `fig.zip`, not as standalone `.py` files. This directory includes reference source cells for selected figures and a script that reads the updated data directly. It does not include duplicate logs, images embedded in the notebook, or rendered figures.

## Running the scripts

Python 3.12 is recommended. The scripts are in `logs/plots/` and the experiment data is in the parent `logs/` directory. Run the following commands from the repository root:

```powershell
python -m pip install -r logs/plots/requirements.txt
python logs/plots/plot_figures.py --list
python logs/plots/plot_figures.py --figs 19 --formats pdf png --out rendered-plots
```

- Use `--figs all` to generate every supported figure. Comma-separated IDs such as `--figs F05,F11,F16` also work.
- If you omit `--logs`, the script automatically finds the data in the parent `logs/` directory. You can also pass a data directory or ZIP explicitly. Figure 11 does not need a logs path.
- Use `--out` to set the output directory (default: `rendered-plots/` in the current directory). `--formats` accepts `pdf`, `png`, and `svg`; the default is PDF.
- `plot_figures.py` reads the data without modifying it. It does not run the original notebook or require LaTeX or Jupyter. The original notebook cells are included for reference and are not intended to run directly against the updated CSV files.

## Figure numbers and sources

The figure numbers below are the official **arXiv v3** numbers. They differ from the old numbers in the notebook's Markdown. Notebook cell indices are zero-based.

| v3 figure | Data used by the new script | Notebook cell index |
| --- | --- | --- |
| 2, 17 | GRPO and non-thinking CSV files from this archive. The mean-score and benchmark panels from the original cell are split into the v3 layout. | 09 |
| 5 | Two reverse distillation groups. | 16 |
| 8 | Three benchmark scores, overlap, advantage, and entropy gap for the base and SFT cold-start settings. | 19 |
| 9, 22 | Two prompt-template groups. The original cell's style is retained for the mean and per-benchmark plots. | 21 |
| 11 | Both panels use bar heights specified in the notebook, including the 7K setting. These are not per-question evaluation logs. | 25 |
| 12 | Overlap, student entropy, and gradient norm for six response-length groups. | 27 |
| 13, 23 | Student and teacher positional entropy CSV files. Values are grouped into 32 bins and weighted by count; bins with no samples are gray. | 29 |
| 16 | Three training metrics for Top-1, Top-4, Top-16, and Top-64. | 33 |
| 19 | Auxiliary optimization diagnostics: three panels, both teachers, steps 1-200. | — |
| 20 | Data for two groups with a 7B student. | 43 |
| 21 | Student and teacher probability mass for the two cold-start groups. | 41 |
