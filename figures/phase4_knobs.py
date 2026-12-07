"""How each method sets the 4 knobs, next to the best constant. From results/phase4_knobs/knobs.csv
and results/phase1/baselines.csv.

  figures/png/phase4_knobs.png   one panel per episode length: average knob setting per method
                                 (bars; dots = individual seeds), black lines = best constant
Knob 1 has the shape of the flow's driving force (negative = weaken it). Knobs 2-4 cost effort
but the best constant leaves them (almost) off.

Usage: python figures/phase4_knobs.py
"""

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from style import color

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXPERIMENTS = {"phase3_T50_first": 50, "phase5_T100": 100, "phase5_T200": 200}
RUNS = ["ppo", "td3", "td3_big", "bptt_h10"]


def main():
    k = pd.read_csv(os.path.join(ROOT, "results", "phase4_knobs", "knobs.csv"))
    k = k.drop_duplicates(["experiment", "run", "seed", "knob"], keep="last")
    b = pd.read_csv(os.path.join(ROOT, "results", "phase1", "baselines.csv"))
    b = b[(b.method == "best_constant") & (b.preset == "local") & (b.penalty_type == "l1")].drop_duplicates("episode_steps", keep="last")
    fig, axes = plt.subplots(1, len(EXPERIMENTS), figsize=(15, 4), sharey=True)
    for ax, (exp, T) in zip(axes, EXPERIMENTS.items()):
        g = k[k.experiment == exp]
        runs = [r for r in RUNS if r in set(g.run)]
        w = 0.8 / len(runs)
        for i, run in enumerate(runs):
            gr = g[g.run == run]
            m = gr.groupby("knob")["mean"].mean()
            x = m.index.values + (i - (len(runs) - 1) / 2) * w
            ax.bar(x, m.values, w, color=color(run), label=f"{run} (seeds={gr.seed.nunique()})")
            for _, s in gr.groupby("seed"):
                ax.plot(s.knob.values + (i - (len(runs) - 1) / 2) * w, s["mean"].values, "k.", ms=3)
        c = b[b.episode_steps == T].iloc[0]
        for j in range(4):
            ax.hlines(c[f"a{j + 1}"], j + 0.55, j + 1.45, color="k", lw=2, label="best constant" if j == 0 else None)
        ax.axhline(0, color="gray", lw=0.6)
        ax.set(xticks=[1, 2, 3, 4], xticklabels=["knob 1\n(= driving force)", "knob 2", "knob 3", "knob 4"],
               title=f"T = {T}", ylim=(-1.08, 0.5))
    axes[0].set_ylabel("average knob setting (policy units, -1 .. 1)")
    axes[0].legend(fontsize=8, loc="lower right")
    fig.suptitle("How each method sets the knobs on the test flows (black lines: best constant)")
    fig.tight_layout()
    fig.savefig(os.path.join(ROOT, "figures", "png", "phase4_knobs.png"), dpi=130)
    t = k[k.experiment.isin(EXPERIMENTS)].copy()
    t["side_knobs"] = t.knob > 1
    print(t.groupby(["experiment", "run", "side_knobs"])["abs_mean"].mean().unstack().round(3).to_string())


if __name__ == "__main__":
    main()
