"""Figures for fit_mc_ensemble.py (same date stamp).

1. mc_csp_profile:   weighted M20I-vs-WT shift distance per residue for the MC pool (ligand sites clear) and the
   MD pool, each against the experimental profile, with predicted-vs-experimental scatter.
2. mc_fit_csp_and_populations: the same profile for the three fitted ensembles (MD only, MC only, MD + MC), the
   fitted state populations, and the RMS weighted distance before and after fitting.

Colours are the data-viz skill's validated categorical slots 1-3, one per pool (MD blue, MC orange, MD+MC aqua);
within the MD+MC bars the two sources are told apart by hatching, not a fourth hue, and every bar carries its
value, so identity is never colour alone.

Run with the openMM env:  python scripts/ucbshift/plot_mc_fit.py [--stamp YYYYMMDD]
"""
import argparse
import os
from datetime import date

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt    # noqa: E402
import numpy as np    # noqa: E402
import pandas as pd    # noqa: E402
from matplotlib.patches import Patch    # noqa: E402
from scipy import stats    # noqa: E402

import sys    # noqa: E402
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fit_ensemble import load_exp    # noqa: E402

RESULTS = "/n/home00/ewang03/lab/GroEL/results/1us_charmm_tmp_plus_2026-11-22/ucbshift"
FIGURES = "/n/home00/ewang03/lab/GroEL/figures/charmm_nadp_tmp_plus_20261202"
LOOPS = {"M20 loop": (9, 23), "F-G loop": (117, 131), "G-H loop": (142, 149)}
STATES = ["closed", "intermediate", "open", "occluded"]
POOL_COLOR = {"MD": "#257de0", "MC": "#f47230", "MD + MC": "#00b894"}    # validated slots 1-3, light mode
FIT_TAG = {"MD only": "MDonly", "MC only": "MConly", "MD + MC": "MD_MC"}
GRAY, INK = "#9c9c9c", "#191919"


def weighted_distance(dH, dN, resnames, w):
    ww = w.reindex(resnames)
    return np.sqrt((ww.w_H.to_numpy() * dH) ** 2 + (ww.w_N.to_numpy() * dN) ** 2)


def profile_axis(ax, res, d, have, pro, color, label, ymax, exp=None, show_loops=False):
    '''one d-vs-residue panel; `exp` draws the experimental profile behind it.
    The loop names sit in the top 8% of the panel, so the legend is anchored below them.'''
    for name, (lo, hi) in LOOPS.items():
        ax.axvspan(lo, hi, color="#f0d9e2", alpha=0.55, lw=0)
        if show_loops:
            ax.text((lo + hi) / 2, ymax * 0.99, f"{name}\n({lo}-{hi})", ha="center", va="top", fontsize=8, color=INK)
    if exp is not None:
        ax.plot(res[have], exp[have], color=GRAY, lw=1.2, label="experiment", zorder=2)
    ax.plot(res[have], d[have], "-o", color=color, ms=2.6, lw=1.4, label=label, zorder=3)
    ax.scatter(res[~have & ~pro], np.full((~have & ~pro).sum(), ymax * 0.015), color="#d4d4d4", s=12, zorder=4)
    ax.scatter(res[pro], np.full(pro.sum(), ymax * 0.015), color="#6b6b6b", s=12, zorder=4)
    ax.set_ylim(0, ymax)
    ax.set_xlim(0, 160)
    ax.set_ylabel("d (ppm)")
    ax.spines[["top", "right"]].set_visible(False)
    if exp is not None:
        ax.legend(frameon=False, fontsize=8, loc="upper right", bbox_to_anchor=(1.0, 0.86))


def scatter_axis(ax, exp_d, d, res, lim):
    ok = np.isfinite(exp_d) & np.isfinite(d) & (res != 20)
    ax.scatter(exp_d[ok], d[ok], s=9, color=INK, alpha=0.75)
    ax.scatter(exp_d[res == 20], d[res == 20], s=22, color="#ec4647", zorder=4, label="residue 20")
    ax.plot([0, lim], [0, lim], color=GRAY, lw=0.8, ls="--")
    ax.set_xlim(0, lim)
    ax.set_ylim(0, lim)
    r = stats.pearsonr(exp_d[ok], d[ok])[0]
    rho = stats.spearmanr(exp_d[ok], d[ok])[0]
    ax.text(0.04, 0.96, f"r = {r:.2f}\n$\\rho$ = {rho:.2f}", transform=ax.transAxes, va="top", fontsize=8, color=INK)
    ax.set_ylabel("predicted d", fontsize=8)
    ax.tick_params(labelsize=7)
    ax.spines[["top", "right"]].set_visible(False)
    return r


# ---------------------------------------------------------------- figure 1
def figure_pools(pred, w, out):
    res = pred.residue.to_numpy()
    pro = pred.resname.to_numpy() == "PRO"
    exp_d = weighted_distance(pred.H_exp_diff.to_numpy(), pred.N_exp_diff.to_numpy(), pred.resname, w)
    have = np.isfinite(exp_d)
    prof = {}
    for src in ["MC", "MD"]:
        dH = (pred[f"M20I_{src}_H_pool"] - pred[f"WT_{src}_H_pool"]).to_numpy()
        dN = (pred[f"M20I_{src}_N_pool"] - pred[f"WT_{src}_N_pool"]).to_numpy()
        prof[src] = weighted_distance(dH, dN, pred.resname, w)
    ymax = max(np.nanmax(exp_d[have]), *(np.nanmax(v[have]) for v in prof.values())) * 1.3

    fig, axes = plt.subplots(3, 2, figsize=(14, 7.6), sharex="col",
                             gridspec_kw=dict(width_ratios=[4, 1], wspace=0.16, hspace=0.3))
    profile_axis(axes[0, 0], res, exp_d, have, pro, INK, "experiment", ymax, show_loops=True)
    axes[0, 0].set_title("Experiment (M20I - WT)", loc="left", fontsize=10)
    axes[0, 1].axis("off")
    axes[0, 1].text(0, 0.5, "light dots: no assignment\ndark dots: proline\n\n"
                            "right: predicted vs experimental d\n(residue 20 excluded from r and $\\rho$)",
                    fontsize=8, va="center", color=INK)
    titles = {"MC": "Monte Carlo candidates, ligand sites clear (767 models, unweighted)",
              "MD": "MD pool (1800 frames, unweighted)"}
    for i, src in enumerate(["MC", "MD"], start=1):
        profile_axis(axes[i, 0], res, prof[src], have, pro, POOL_COLOR[src], f"{src} pool", ymax, exp=exp_d)
        axes[i, 0].set_title(titles[src], loc="left", fontsize=10, color=POOL_COLOR[src])
        scatter_axis(axes[i, 1], exp_d, prof[src], res, ymax)
    axes[-1, 0].set_xlabel("Residue index")
    axes[-1, 1].set_xlabel("experimental d", fontsize=8)
    fig.suptitle("Weighted $^1$H/$^{15}$N shift distance d, M20I vs WT: Monte Carlo candidates and MD, "
                 "against experiment", fontsize=13)
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {out}")


# ---------------------------------------------------------------- figure 2
def figure_fits(pred, pops, w, out):
    res = pred.residue.to_numpy()
    pro = pred.resname.to_numpy() == "PRO"
    exp_d = weighted_distance(pred.H_exp_diff.to_numpy(), pred.N_exp_diff.to_numpy(), pred.resname, w)
    have = np.isfinite(exp_d)
    # predicting no M20I-WT change at all leaves exactly the experimental distances as the error, so its D is
    # the RMS experimental d. Any ensemble above this line is further from experiment than saying nothing moved.
    used = have & np.isfinite(pred.M20I_MDonly_H_fit.to_numpy())
    D_null = float(np.sqrt((exp_d[used] ** 2).mean()))
    names = list(FIT_TAG)
    prof, rvals = {}, {}
    for name in names:
        tag = FIT_TAG[name]
        dH = (pred[f"M20I_{tag}_H_fit"] - pred[f"WT_{tag}_H_pool"]).to_numpy()
        dN = (pred[f"M20I_{tag}_N_fit"] - pred[f"WT_{tag}_N_pool"]).to_numpy()
        prof[name] = weighted_distance(dH, dN, pred.resname, w)
    ymax = max(np.nanmax(exp_d[have]), *(np.nanmax(v[have]) for v in prof.values())) * 1.3

    fig = plt.figure(figsize=(14, 11.5))
    gs = fig.add_gridspec(4, 2, height_ratios=[1, 1, 1, 1.5], width_ratios=[4, 1], hspace=0.42, wspace=0.16)
    for i, name in enumerate(names):
        ax = fig.add_subplot(gs[i, 0])
        color = POOL_COLOR["MD" if name == "MD only" else "MC" if name == "MC only" else "MD + MC"]
        profile_axis(ax, res, prof[name], have, pro, color, f"{name} fit", ymax, exp=exp_d, show_loops=(i == 0))
        ax.set_title(f"{name}: fitted ensemble", loc="left", fontsize=10, color=color)
        if i == len(names) - 1:
            ax.set_xlabel("Residue index")
        sx = fig.add_subplot(gs[i, 1])
        rvals[name] = scatter_axis(sx, exp_d, prof[name], res, ymax)
        if i == len(names) - 1:
            sx.set_xlabel("experimental d", fontsize=8)

    # ---- populations, by state, with the MD/MC split of the pooled fit shown by hatching
    ax = fig.add_subplot(gs[3, 0])
    width = 0.2
    x = np.arange(len(STATES))
    pool = pops[pops.fit == "MD + MC"].groupby("state").p_pool.sum().reindex(STATES).fillna(0)
    ax.bar(x - 1.5 * width, pool.to_numpy(), width, color="#d4d4d4", edgecolor="white", lw=1.2,
           label="MD + MC pool (unweighted)")
    for j, name in enumerate(names):
        sub = pops[pops.fit == name]
        color = POOL_COLOR["MD" if name == "MD only" else "MC" if name == "MC only" else "MD + MC"]
        pos = x + (j - 0.5) * width
        bottom = np.zeros(len(STATES))
        for src, hatch in [("MD", ""), ("MC", "///")]:
            v = sub[sub.source == src].groupby("state").p_fit.sum().reindex(STATES).fillna(0).to_numpy()
            if not v.any():
                continue
            ax.bar(pos, v, width, bottom=bottom, color=color, edgecolor="white", lw=1.2, hatch=hatch,
                   label=f"{name} fit" if (src == "MD" or name == "MC only") else "MD + MC fit: MC conformers")
            bottom += v
        for xi, tot in zip(pos, bottom):
            if tot > 0.015:
                ax.text(xi, tot + 0.012, f"{tot:.2f}", ha="center", fontsize=7.5, color=INK)
    ax.set_xticks(x)
    ax.set_xticklabels(STATES)
    ax.set_ylabel("M20I population")
    ax.set_ylim(0, 1.05)
    ax.set_xlabel("Met20 loop state")
    ax.set_title("Fitted M20I state populations (hatched = conformers taken from the Monte Carlo set)",
                 loc="left", fontsize=10)
    ax.spines[["top", "right"]].set_visible(False)
    h, lab = ax.get_legend_handles_labels()
    seen = dict(zip(lab, h))
    ax.legend(seen.values(), seen.keys(), frameon=False, fontsize=8, ncol=2, loc="upper right")

    # ---- RMS weighted distance, pool vs fit, against the do-nothing baseline
    ax = fig.add_subplot(gs[3, 1])
    d = pops.groupby("fit")[["D_pool", "D_fit"]].first().reindex(names)
    y = np.arange(len(names))
    ax.barh(y + 0.19, d.D_pool, 0.34, color="#d4d4d4", edgecolor="white", lw=1, label="unweighted pool")
    ax.barh(y - 0.19, d.D_fit, 0.34,
            color=[POOL_COLOR["MD" if n == "MD only" else "MC" if n == "MC only" else "MD + MC"] for n in names],
            edgecolor="white", lw=1, label="fitted (colour = ensemble)")
    for yi, (vp, vf) in enumerate(zip(d.D_pool, d.D_fit)):
        ax.text(vp + 0.004, yi + 0.19, f"{vp:.3f}", va="center", fontsize=7, color=INK)
        ax.text(vf + 0.004, yi - 0.19, f"{vf:.3f}", va="center", fontsize=7, color=INK)
    ax.axvline(D_null, color="#ec4647", lw=1.4, ls="--", zorder=5,
               label=f"predict no change at all ({D_null:.3f})")
    ax.text(D_null, -0.72, f"no change\n{D_null:.3f}", color="#ec4647", fontsize=7, ha="center", va="bottom")
    ax.set_yticks(y)
    ax.set_yticklabels(names, fontsize=8)
    ax.set_ylim(len(names) - 0.5, -1.0)
    ax.set_xlim(0, max(d.values.max(), D_null) * 1.35)
    ax.set_xlabel("RMS weighted distance D (ppm)", fontsize=8)
    ax.tick_params(labelsize=7)
    ax.set_title("lower is closer to experiment", loc="left", fontsize=8, color="#666666")
    ax.legend(frameon=False, fontsize=7, loc="upper center", bbox_to_anchor=(0.45, -0.22))
    ax.spines[["top", "right"]].set_visible(False)

    fig.suptitle("Fitting Met20 loop populations to the experimental M20I-vs-WT shifts: does adding Monte Carlo "
                 "conformers help?", fontsize=13, y=0.925)
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {out}")
    return rvals


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--stamp", default=f"{date.today():%Y%m%d}")
    args = p.parse_args()
    os.makedirs(FIGURES, exist_ok=True)
    pred = pd.read_csv(f"{RESULTS}/mc_fit_predicted_shifts_{args.stamp}.csv")
    pops = pd.read_csv(f"{RESULTS}/mc_fit_populations_{args.stamp}.csv")
    _, w = load_exp()
    figure_pools(pred, w, f"{FIGURES}/mc_csp_profile_{args.stamp}.png")
    r = figure_fits(pred, pops, w, f"{FIGURES}/mc_fit_csp_and_populations_{args.stamp}.png")
    print("profile correlation with experiment (residue 20 excluded):",
          ", ".join(f"{k} r={v:.2f}" for k, v in r.items()))


if __name__ == "__main__":
    main()
