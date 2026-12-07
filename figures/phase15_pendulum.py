"""Phase 1.5 Pendulum check, from results/phase15_pendulum/curves.csv.

  figures/png/phase15_pendulum.png   left: test return vs simulation steps (mean +- std over seeds)
                                     middle/right: BPTT gradient size and gradient consistency

Usage: python figures/phase15_pendulum.py
"""

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    c = pd.read_csv(os.path.join(ROOT, "results", "phase15_pendulum", "curves.csv"))
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for i, (run, g) in enumerate(c.groupby("run", sort=False)):
        s = g.groupby("sim_steps").eval_return.agg(["mean", "std", "count"]).reset_index()
        axes[0].plot(s.sim_steps, s["mean"], marker="o", ms=3, color=f"C{i}", label=f"{run} (n={s['count'].max()})")
        axes[0].fill_between(s.sim_steps, s["mean"] - s["std"].fillna(0), s["mean"] + s["std"].fillna(0), color=f"C{i}", alpha=0.2)
        if g.method.iloc[0] == "bptt":
            b = g.dropna(subset=["train_grad_norm"]).groupby("sim_steps")[["train_grad_norm", "train_grad_cos"]].mean().reset_index()
            axes[1].semilogy(b.sim_steps, b.train_grad_norm, marker="o", ms=3, color=f"C{i}", label=run)
            axes[2].plot(b.sim_steps, b.train_grad_cos, marker="o", ms=3, color=f"C{i}", label=run)
    axes[0].axhline(-150, color="gray", ls=":", label="solved (~ -150)")
    axes[0].set_xscale("symlog", linthresh=1e4)
    axes[0].set(xlabel="simulation steps", ylabel="test return (32 fixed starts)", title="Pendulum: every method vs target")
    axes[1].set(xlabel="simulation steps", ylabel="gradient norm (before clipping)", title="BPTT gradient size")
    axes[2].axhline(0, color="gray", lw=0.8)
    axes[2].set(xlabel="simulation steps", ylabel="cosine(grad half A, grad half B)", title="BPTT gradient consistency", ylim=(-1, 1))
    for ax in axes:
        ax.legend(fontsize=8)
    fig.tight_layout()
    os.makedirs(os.path.join(ROOT, "figures", "png"), exist_ok=True)
    fig.savefig(os.path.join(ROOT, "figures", "png", "phase15_pendulum.png"), dpi=130)
    r = pd.read_csv(os.path.join(ROOT, "results", "phase15_pendulum", "runs.csv"))
    print(r.groupby("run")["return"].agg(["mean", "std", "count"]).round(1))


if __name__ == "__main__":
    main()
