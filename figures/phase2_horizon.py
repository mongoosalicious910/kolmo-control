"""Phase 2 (CPU): BPTT at T = 50 with horizon H = 5, 10, 25, 50, seed 0 (Q2, Q3).
H = 10 comes from results/phase3_T50_first/, the others from results/phase2_horizon_T50/.

  figures/png/phase2_horizon.png
    1  test return vs simulation steps, with zero-action and best-constant lines
    2  gradient size before clipping, per update (log scale)        -> "large" (Q2)
    3  gradient agreement between two halves of the envs, per update -> "meaningless" (Q2)
       (rolling median over 10 updates; 1 = same direction, 0 = unrelated)
    4  average knob size per update                                  -> collapse to zero (Q3)

Usage: python figures/phase2_horizon.py
"""

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from style import color

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUNS = [("bptt_h5", "phase2_horizon_T50"), ("bptt_h10", "phase3_T50_first"),
        ("bptt_h25", "phase2_horizon_T50"), ("bptt_h50", "phase2_horizon_T50")]


def main():
    res = os.path.join(ROOT, "results")
    b = pd.read_csv(f"{res}/phase1/baselines.csv")
    b = b[(b.preset == "local") & (b.episode_steps == 50) & (b.penalty_type == "l1")].drop_duplicates("method", keep="last").set_index("method")
    fig, axes = plt.subplots(1, 4, figsize=(19, 4))
    for run, exp in RUNS:
        H = run.split("_h")[1]
        c = pd.read_csv(f"{res}/{exp}/curves.csv")
        c = c[(c.run == run) & (c.seed == 0)]
        it = pd.read_csv(f"{res}/{exp}/iters/{run}_s0.csv")
        lab = f"H = {H} ({len(it)} updates)"
        axes[0].plot(c.sim_steps, c.eval_return, marker="o", ms=3, color=color(run), label=lab)
        axes[1].semilogy(it.sim_steps, it.grad_norm, color=color(run), lw=0.8, label=lab)
        axes[2].plot(it.sim_steps, it.grad_cos.rolling(10, min_periods=1).median(), color=color(run), label=lab)
        axes[3].plot(it.sim_steps, it.action_mag, color=color(run), label=lab)
    axes[0].axhline(b.loc["best_constant", "return"], color="k", ls="--", lw=1, label="best constant")
    axes[0].axhline(b.loc["zero", "return"], color="k", ls=":", lw=1, label="zero action")
    axes[0].set(ylabel="test return (higher = better)", title="Score")
    axes[1].axhline(1.0, color="gray", ls=":", lw=1)
    axes[1].set(ylabel="gradient size (before clipping to 1)", title="Is the gradient huge?")
    axes[2].axhline(0, color="gray", lw=0.8)
    axes[2].set(ylabel="cosine(grad half A, grad half B)", title="Do the gradients agree?", ylim=(-1, 1))
    axes[3].set(ylabel="average |knob| during training", title="How hard does it push?")
    for ax in axes:
        ax.set_xlabel("simulation steps")
    axes[0].legend(fontsize=8)
    fig.suptitle("BPTT horizon sweep at T = 50 (seed 0): too short -> does nothing, too long -> gradients turn to noise")
    fig.tight_layout()
    fig.savefig(os.path.join(ROOT, "figures", "png", "phase2_horizon.png"), dpi=130)


if __name__ == "__main__":
    main()
