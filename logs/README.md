# Rethinking OPD Experiment Logs

This directory contains experiment metrics and selected figure data for the paper *Rethinking On-Policy Distillation of Large Language Models: Phenomenology, Mechanism, and Recipe*. Figure numbers follow the archive index. Plotting scripts are in [plots/](plots/). [arXiv paper](https://arxiv.org/abs/2604.13016)

## Finding an experiment

Open [runs.csv](runs.csv) and filter the `figure_or_table` column by figure ID (for example, `F12`). The index lists the experiment setting, student and teacher models, and the relative path to each metrics file.

Each run directory contains a `metrics.csv` file with rows ordered by `step` and one column per scalar metric. A blank cell means the metric was not recorded at that step. Accuracy values in `val-core/*/acc/mean@16` are fractions between 0 and 1.

## Figure data and coverage

- [Figure 13](figures/F13/position_entropy/) contains student model entropy by token position, sampled every 10 steps from step 180 through step 250.
- [Figure 14](figures/F14/F14_reward_summary.log) contains reward summary statistics and AUROC values. Recomputing AUROC requires per-sample reward values.
- [Figure 23](figures/F23/position_entropy/) contains teacher model entropy by token position, sampled every 10 steps from step 180 through step 250.

