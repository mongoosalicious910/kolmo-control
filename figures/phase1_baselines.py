"""Phase 1B figures from results/phase1/baselines.csv and search_<preset>_<penalty>.csv.

  figures/png/phase1_baselines_<preset>_<penalty>.png   test TKE of zero / best constant vs episode length
  figures/png/phase1_knob1_<preset>_<penalty>.png       knob-1 grid: TKE, effort, return (train flows)

Usage: python figures/phase1_baselines.py [--preset local] [--penalty-type l1]
"""

import argparse
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "figures", "png")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", default="local")
    ap.add_argument("--penalty-type", default="l1")
    a = ap.parse_args()
    res = os.path.join(ROOT, "results", "phase1")
    df = pd.read_csv(f"{res}/baselines.csv")
    df = df[(df.preset == a.preset) & (df.penalty_type == a.penalty_type)].drop_duplicates(["method", "episode_steps"], keep="last")
    os.makedirs(OUT, exist_ok=True)

    fig, ax = plt.subplots(figsize=(6, 4))
    for c, m in enumerate(["zero", "best_constant"]):
        g = df[df.method == m].sort_values("episode_steps")
        ax.errorbar(g.episode_steps, g.tke, yerr=g.tke_std, marker="o", capsize=3, color=f"C{c}", label=m.replace("_", " "))
        if m == "best_constant":
            for _, r in g.iterrows():
                ax.annotate(f"a1={r.a1:.2f}", (r.episode_steps, r.tke), textcoords="offset points", xytext=(5, -12), fontsize=7)
    ax.axhline(1.0, color="gray", ls=":", lw=1)
    ax.set_xscale("log")
    ax.set_xticks(sorted(df.episode_steps.unique()), [str(t) for t in sorted(df.episode_steps.unique())])
    ax.minorticks_off()
    ax.set(xlabel="episode length T (steps)", ylabel="test TKE / uncontrolled", title=f"Baselines ({a.preset}, {a.penalty_type} penalty)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(f"{OUT}/phase1_baselines_{a.preset}_{a.penalty_type}.png", dpi=130)

    s = pd.read_csv(f"{res}/search_{a.preset}_{a.penalty_type}.csv")
    s = s[s.stage.str.endswith("knob1_grid")].copy()
    s["T"] = s.stage.str.extract(r"T(\d+):")[0].astype(int)
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))
    for col, ax, lab in zip(["train_tke", "train_effort", "train_return"], axes, ["TKE / uncontrolled", "effort per step", "return per step"]):
        for T, g in s.groupby("T"):
            y = g[col] / T if col == "train_return" else g[col]
            ax.plot(g.a1, y, marker="o", ms=3, label=f"T={T}")
        ax.set(xlabel="knob 1 (a1), knobs 2-4 = 0", ylabel=lab)
    axes[0].legend(fontsize=8)
    fig.suptitle(f"Knob-1 scan on training flows ({a.preset}, {a.penalty_type} penalty)")
    fig.tight_layout()
    fig.savefig(f"{OUT}/phase1_knob1_{a.preset}_{a.penalty_type}.png", dpi=130)
    print(df[["method", "episode_steps", "tke", "tke_std", "effort", "return", "a1", "a2", "a3", "a4", "sim_steps", "wall_clock_s"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
