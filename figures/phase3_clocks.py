"""The same learning curves on three x-axes ("clocks"), from results/<exp>/curves.csv.

  figures/png/<exp>_clocks.png
    left    test return vs simulation steps      (how much experience: sample efficiency, Q1)
    middle  test return vs learning updates      (how many times the policy was changed; log scale)
    right   test return vs training time         (computer time, compilation and evaluation excluded)
A method that is ahead on the left but not in the middle wins by making more updates per experience.
Dashed line: best constant for the same episode length (results/phase1/baselines.csv).
Wall-clock caveat: seed 0 of phase3_T50_first ran alone; all other runs shared the CPU with 3 other
jobs (~1.45x slower), so the right panel uses seed 0 only for that experiment.

Usage: python figures/phase3_clocks.py [--experiment phase3_T50_first]
"""

import argparse
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from style import color

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--experiment", default="phase3_T50_first")
    a = ap.parse_args()
    c = pd.read_csv(os.path.join(ROOT, "results", a.experiment, "curves.csv"))
    preset, T, ptype = c.preset.iloc[0], int(c.episode_steps.iloc[0]), c.penalty_type.iloc[0]
    b = pd.read_csv(os.path.join(ROOT, "results", "phase1", "baselines.csv"))
    b = b[(b.preset == preset) & (b.episode_steps == T) & (b.penalty_type == ptype)].drop_duplicates("method", keep="last")
    best = b[b.method == "best_constant"]["return"].iloc[0]
    clean_seed0 = a.experiment == "phase3_T50_first"

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for i, (run, g) in enumerate(c.groupby("run", sort=False)):
        n = g.seed.nunique()
        for ax, x in zip(axes, ["sim_steps", "grad_updates", "train_time_s"]):
            gg = g[g.seed == 0] if (x == "train_time_s" and clean_seed0) else g
            s = gg.groupby("iteration")[[x, "eval_return"]].mean().sort_values(x)
            lab = f"{run} (seeds={1 if gg is not g else n})"
            ax.plot(s[x] / (60 if x == "train_time_s" else 1), s.eval_return, marker="o", ms=3, color=color(run, i), label=lab)
    for ax, lab in zip(axes, ["simulation steps", "learning updates (log)", "training time (minutes)"]):
        ax.axhline(best, color="k", ls="--", lw=1, label="best constant")
        ax.set(xlabel=lab, ylabel="test return (higher = better)")
    axes[1].set_xscale("symlog", linthresh=10)
    axes[1].set_xlim(left=0)
    axes[0].legend(fontsize=8)
    note = "  [time: seed 0 only, ran alone]" if clean_seed0 else "  [time: CPU shared with 3 other jobs]"
    fig.suptitle(f"{a.experiment}: the same learning curves on three clocks (T={T}){note}")
    fig.tight_layout()
    fig.savefig(os.path.join(ROOT, "figures", "png", f"{a.experiment}_clocks.png"), dpi=130)


if __name__ == "__main__":
    main()
