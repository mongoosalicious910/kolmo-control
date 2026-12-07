"""Phase 3 learning curves, from results/<exp>/curves.csv and results/phase1/baselines.csv.

  figures/png/<exp>.png   test TKE, test return and effort vs simulation steps, one line per run,
                          with the zero-action and best-constant bars for the same episode length

Usage: python figures/phase3_curves.py [--experiment phase3_T50_first]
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
    res = os.path.join(ROOT, "results", a.experiment)
    c = pd.read_csv(f"{res}/curves.csv")
    preset, T, ptype = c.preset.iloc[0], int(c.episode_steps.iloc[0]), c.penalty_type.iloc[0]
    b = pd.read_csv(os.path.join(ROOT, "results", "phase1", "baselines.csv"))
    b = b[(b.preset == preset) & (b.episode_steps == T) & (b.penalty_type == ptype)].drop_duplicates("method", keep="last").set_index("method")

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    cols = [("eval_tke", "test TKE / uncontrolled  (lower = calmer)", "tke"),
            ("eval_return", "test return  (higher = better overall)", "return"),
            ("eval_effort", "effort per step  (knob use)", "effort")]
    for i, (run, g) in enumerate(c.groupby("run", sort=False)):
        s = g.groupby("sim_steps")[[k for k, _, _ in cols]].agg(["mean", "std"]).reset_index()
        n = g.seed.nunique()
        for ax, (k, _, _) in zip(axes, cols):
            ax.plot(s.sim_steps, s[(k, "mean")], marker="o", ms=3, color=color(run, i), label=f"{run} (seeds={n})")
            if n > 1:
                ax.fill_between(s.sim_steps, s[(k, "mean")] - s[(k, "std")], s[(k, "mean")] + s[(k, "std")], color=color(run, i), alpha=0.2)
    for ax, (_, lab, bcol) in zip(axes, cols):
        for m, ls in [("zero", ":"), ("best_constant", "--")]:
            if m in b.index:
                ax.axhline(b.loc[m, bcol], color="k", ls=ls, lw=1, label=m.replace("_", " "))
        ax.set(xlabel="simulation steps", ylabel=lab)
    axes[0].legend(fontsize=8)
    fig.suptitle(f"{a.experiment}: learning curves vs baselines ({preset}, T={T}, {ptype} penalty)")
    fig.tight_layout()
    os.makedirs(os.path.join(ROOT, "figures", "png"), exist_ok=True)
    fig.savefig(os.path.join(ROOT, "figures", "png", f"{a.experiment}.png"), dpi=130)

    r = pd.read_csv(f"{res}/runs.csv")
    print(r[["run", "seed", "tke", "tke_std", "effort", "return", "action_time_std", "wall_clock_s"]].round(3).to_string(index=False))
    print(b[["tke", "tke_std", "effort", "return"]].round(3).to_string())


if __name__ == "__main__":
    main()
