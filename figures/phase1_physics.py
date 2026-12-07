"""Phase 1A figures from results/phase1/{separation,autocorr,physics}_<preset>.csv.

  figures/png/phase1_separation_<preset>.png   twin-run distance vs time (log scale), fitted exp(lambda t)
  figures/png/phase1_autocorr_<preset>.png     vorticity autocorrelation vs lag

Usage: python figures/phase1_physics.py [--preset local]
"""

import argparse
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "figures", "png")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", default="local")
    p = ap.parse_args().preset
    res = os.path.join(ROOT, "results", "phase1")
    sep = pd.read_csv(f"{res}/separation_{p}.csv")
    ac = pd.read_csv(f"{res}/autocorr_{p}.csv")
    phys = pd.read_csv(f"{res}/physics_{p}.csv")
    os.makedirs(OUT, exist_ok=True)
    conds = list(phys.condition.unique())

    fig, axes = plt.subplots(1, len(conds), figsize=(6 * len(conds), 4), sharey=True, squeeze=False)
    for ax, cond in zip(axes[0], conds):
        s = phys[phys.condition == cond]
        for i, g in sep[sep.condition == cond].groupby("flow"):
            ax.semilogy(g.time, g.rel_distance, lw=0.8, alpha=0.7)
        lam = s.lyapunov_exponent.mean()
        t = np.linspace(0, sep.time.max(), 50)
        d0 = sep[sep.condition == cond].groupby("flow").rel_distance.first().median()
        ax.semilogy(t, d0 * np.exp(lam * t), "k--", lw=1.2, label=f"exp(λt), λ = {lam:.2f}  (Lyapunov time {1 / lam:.1f})")
        ax.axhline(0.1, color="gray", ls=":", lw=1, label="10% (unpredictable)")
        reached = s.predictability_time.notna().sum()
        pred = (f"predictability {s.predictability_time.mean():.0f} ± {s.predictability_time.std():.0f}" if reached == len(s)
                else f"10% not reached by t = {sep.time.max():.0f} in {len(s) - reached}/{len(s)} flows")
        ax.set(xlabel="time (time units)", title=f"{cond}: {pred}", ylim=(1e-11, 3))
        ax.legend(fontsize=8, loc="lower right")
    axes[0, 0].set_ylabel("relative distance of twin runs")
    fig.suptitle(f"Twin runs from 8 test flows, perturbed by 1e-10 ({p} preset)")
    fig.tight_layout()
    fig.savefig(f"{OUT}/phase1_separation_{p}.png", dpi=130)

    fig, ax = plt.subplots(figsize=(6, 4))
    for c, cond in enumerate(conds):
        g = ac[ac.condition == cond].groupby("lag")["corr"].agg(["mean", "std"]).reset_index()
        ax.plot(g.lag, g["mean"], color=f"C{c}", label=f"{cond} (decorrelation {phys[phys.condition == cond].decorrelation_time.mean():.1f})")
        ax.fill_between(g.lag, g["mean"] - g["std"], g["mean"] + g["std"], color=f"C{c}", alpha=0.2)
    ax.axhline(np.exp(-1), color="gray", ls=":", lw=1, label="1/e")
    ax.set(xlabel="lag (time units)", ylabel="vorticity autocorrelation", title=f"Decorrelation ({p} preset)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(f"{OUT}/phase1_autocorr_{p}.png", dpi=130)
    print(phys.groupby("condition")[["lyapunov_time", "predictability_time", "decorrelation_time"]].agg(["mean", "std"]).round(2))


if __name__ == "__main__":
    main()
