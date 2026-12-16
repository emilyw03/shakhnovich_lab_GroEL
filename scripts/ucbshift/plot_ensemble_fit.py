"""Figures for the state-population fits of fit_ensemble.py (same date stamp).

1. ensemble composition: state populations of the MD pool and of each fit (bootstrap intervals), and for M20I the
   fit landscape over (closed, intermediate, open) with the bootstrap optima
2. predicted weighted M20I-vs-WT shift distance per residue, for the pool and the fitted ensembles, each against
   the experimental profile
3. predicted vs experimental shifts: absolute 1H and 15N per system, and the M20I - WT differences
4. HSQC: experimental spectra, a predicted spectrum (peaks drawn as Gaussians at the predicted shifts), predicted
   vs experimental peak positions, and zoom panels with the experimental and predicted WT->M20I peak shifts

Run with the openMM env (needs nmrglue, openpyxl):  python scripts/ucbshift/plot_ensemble_fit.py [--stamp YYYYMMDD]
"""
import argparse
import os
from datetime import date

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt    # noqa: E402
import matplotlib.tri as mtri    # noqa: E402
import nmrglue as ng    # noqa: E402
import numpy as np    # noqa: E402
import pandas as pd    # noqa: E402
from scipy import stats    # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = "/n/home00/ewang03/lab/GroEL/results/1us_charmm_tmp_plus_2026-11-22/ucbshift"
FIGURES = "/n/home00/ewang03/lab/GroEL/figures/charmm_nadp_tmp_plus_20261202"
SPECTRA = "/n/home00/ewang03/lab/GroEL/files_from_Junlang/structure_dynamics/nmr/hsqc_2d/hsqc_overlay/spectra"
LOOPS = {"M20 loop": (9, 23), "F-G loop": (117, 131), "G-H loop": (142, 149)}
STATES = ["closed", "intermediate", "open", "occluded"]
STATE_COLORS = {"closed": "#3f8f5a", "intermediate": "#e0a43a", "occluded": "#c4473f", "open": "#7b5ea7"}
SYS_COLORS = {"WT": "#1E5B98", "M20I": "#AE282D"}    # as in plot_hsqc_overlay.py
FIT_STYLE = {"pool": ("MD pool (unweighted)", "0.65"), "abs": ("fit to absolute shifts", "#9ecae1"),
             "csp": ("fit to M20I - WT differences", "#08519c")}
H_RANGE, N_RANGE = (10.9, 5.8), (135.0, 102.0)    # as in plot_hsqc_overlay.py


def weighted_distance(dH, dN, resnames, w):
    ww = w.reindex(resnames)
    return np.sqrt((ww.w_H.to_numpy() * dH) ** 2 + (ww.w_N.to_numpy() * dN) ** 2)


# ---------------------------------------------------------------- figure 1
def to_xy(p):
    '''ternary coordinates: closed bottom left, open bottom right, intermediate top'''
    closed, inter, opn = p[..., 0], p[..., 1], p[..., 2]
    return opn + 0.5 * inter, inter * np.sqrt(3) / 2


def ternary(ax, fit, title):
    grid, vals = fit["grid"], np.sqrt(np.maximum(fit["values"], 0))
    x, y = to_xy(grid)
    dv = vals - vals.min()
    tri = mtri.Triangulation(x, y)
    cs = ax.tricontourf(tri, dv, levels=np.linspace(0, np.percentile(dv, 95), 15), cmap="viridis_r", extend="max")
    bx, by = to_xy(fit["boot"])
    ax.scatter(bx + np.random.default_rng(0).normal(0, 0.004, len(bx)), by, s=3, color="k", alpha=0.25, lw=0,
               label="bootstrap best fits")
    px, py = to_xy(fit["p_pool"])
    ax.plot(px, py, "o", mfc="none", mec="k", ms=9, mew=1.5, label="MD pool")
    fx, fy = to_xy(fit["best"])
    ax.plot(fx, fy, "*", color="#ffdd00", mec="k", ms=15, label="best fit")
    ax.plot([0, 1, 0.5, 0], [0, 0, np.sqrt(3) / 2, 0], color="k", lw=0.8)
    for (tx, ty), lab, ha in [((-0.06, -0.045), "closed", "center"), ((1.06, -0.045), "open", "center"),
                              ((0.5, np.sqrt(3) / 2 + 0.03), "intermediate", "center")]:
        ax.text(tx, ty, lab, ha=ha, va="top" if ty < 0 else "bottom", fontsize=9)
    for f in (0.25, 0.5, 0.75):    # open-fraction ticks along the bottom edge
        ax.plot([f, f], [0, -0.012], color="k", lw=0.6)
        ax.text(f, -0.02, f"{f:g}", ha="center", va="top", fontsize=7)
    ax.set_aspect("equal")
    ax.set_xlim(-0.08, 1.08)
    ax.set_ylim(-0.12, 0.95)
    ax.axis("off")
    ax.set_title(title, fontsize=10)
    ax.legend(loc="upper left", fontsize=7, frameon=False)
    return cs


def figure_populations(pops, fits, out):
    fig = plt.figure(figsize=(12, 8.6))
    gs = fig.add_gridspec(2, 2, height_ratios=[1, 1.15], hspace=0.3, wspace=0.18)
    for col, system in enumerate(["M20I", "WT"]):
        ax = fig.add_subplot(gs[0, col])
        sub = pops[pops.system == system]
        states = [s for s in STATES if s in set(sub.state)]
        fits_here = ["pool"] + [f for f in ["abs", "csp"] if f"{system} {f}" in set(sub.fit)]
        width = 0.8 / len(fits_here)
        for j, f in enumerate(fits_here):
            label, color = FIT_STYLE[f]
            xs = np.arange(len(states)) + (j - (len(fits_here) - 1) / 2) * width
            if f == "pool":
                r = sub[sub.fit == f"{system} abs"].set_index("state").reindex(states)
                ax.bar(xs, r.p_pool, width, color=color, label=label)
                for x, v in zip(xs, r.p_pool):
                    ax.text(x, v + 0.015, f"{v:.2f}", ha="center", fontsize=7, zorder=5,
                            bbox=dict(fc="white", ec="none", pad=0.5, alpha=0.8))
                continue
            r = sub[sub.fit == f"{system} {f}"].set_index("state").reindex(states)
            ax.bar(xs, r.p_fit, width, color=color, label=label)
            ax.vlines(xs, r.p_boot_2_5, r.p_boot_97_5, color="k", lw=0.8)
            ax.vlines(xs, r.p_boot_16, r.p_boot_84, color="k", lw=2.5)
            for x, v in zip(xs, r.p_fit):
                ax.text(x, v + 0.015, f"{v:.2f}", ha="center", fontsize=7, zorder=5,
                        bbox=dict(fc="white", ec="none", pad=0.5, alpha=0.8))
        ax.set_xticks(range(len(states)), states)
        ax.set_ylim(0, 1.1)
        ax.set_ylabel("Population")
        n = sub[sub.fit == f"{system} abs"].n_frames.sum()
        ax.set_title(f"{system} (pool: {n} frames, all 5 replicas)", fontsize=10)
        ax.spines[["top", "right"]].set_visible(False)
        if col == 0:
            ax.legend(frameon=False, fontsize=8, loc="upper right")
            ax.text(0.99, 0.62, "bars: best fit\nthick line: 68% bootstrap\nthin line: 95% bootstrap",
                    transform=ax.transAxes, ha="right", fontsize=7, color="0.3")
    for col, (name, title) in enumerate([("M20I abs", "M20I, fit to absolute shifts"),
                                         ("M20I csp", "M20I, fit to M20I - WT differences (WT = MD pool)")]):
        ax = fig.add_subplot(gs[1, col])
        cs = ternary(ax, fits[name], title)
        cb = fig.colorbar(cs, ax=ax, shrink=0.7, pad=0.02, format="%.3f")
        cb.set_label("RMS weighted distance above the best fit (ppm)", fontsize=8)
    fig.suptitle("Met20 loop state populations that best match the experimental amide shifts (UCBShift-X, CHARMM TMP+)\n"
                 "black dots: best fit of each bootstrap resample (residues and frame blocks)", fontsize=10)
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------- figure 2
def csp_profiles(pred, w):
    exp_d = weighted_distance((pred.M20I_H_exp - pred.WT_H_exp).to_numpy(), (pred.M20I_N_exp - pred.WT_N_exp).to_numpy(),
                              pred.M20I_resname, w)
    prof = {"experiment": exp_d}
    for key, (mt, wt) in {"MD pools": ("pool", "pool"), "M20I fit to differences, WT pool": ("fit_csp", "pool"),
                          "fits to absolute shifts (both)": ("fit_abs", "fit_abs")}.items():
        dH = (pred[f"M20I_H_{mt}"] - pred[f"WT_H_{wt}"]).to_numpy()
        dN = (pred[f"M20I_N_{mt}"] - pred[f"WT_N_{wt}"]).to_numpy()
        prof[key] = weighted_distance(dH, dN, pred.M20I_resname, w)
    return prof


def figure_csp(pred, w, out):
    prof = csp_profiles(pred, w)
    res = pred.residue.to_numpy()
    pro = pred.M20I_resname.to_numpy() == "PRO"
    have = np.isfinite(prof["experiment"])
    fig, axes = plt.subplots(len(prof), 2, figsize=(14, 2.5 * len(prof)), sharex="col",
                             gridspec_kw=dict(width_ratios=[4, 1], wspace=0.15, hspace=0.35))
    ymax = max(np.nanmax(v[have]) for v in prof.values()) * 1.08
    for i, (name, d) in enumerate(prof.items()):
        ax = axes[i, 0]
        for lab, (lo, hi) in LOOPS.items():
            ax.axvspan(lo, hi, color="pink", alpha=0.3, lw=0)
            if i == 0:
                ax.text((lo + hi) / 2, ymax * 0.97, f"{lab}\n({lo}-{hi})", ha="center", va="top", fontsize=8)
        if i > 0:
            ax.plot(res[have], prof["experiment"][have], color="0.6", lw=1.2, label="experiment")
        ax.plot(res[have], d[have], "-o", color="k" if i == 0 else "#AE282D", ms=3, lw=1.3,
                label="experiment" if i == 0 else "predicted")
        ax.scatter(res[~have & ~pro], np.full((~have & ~pro).sum(), ymax * 0.015), color="lightgray", s=14, zorder=3)
        ax.scatter(res[pro], np.full(pro.sum(), ymax * 0.015), color="#404040", s=14, zorder=3)
        ax.set_ylim(0, ymax)
        ax.set_ylabel("d (ppm)")
        ax.set_title(name, loc="left", fontsize=10)
        ax.spines[["top", "right"]].set_visible(False)
        if i == 1:
            ax.legend(frameon=False, fontsize=8, loc="upper right")
        sx = axes[i, 1]
        if i == 0:
            sx.axis("off")
            sx.text(0, 0.5, "light gray dots: missing assignment\ndark gray dots: proline\n\n"
                    "right column: predicted vs experimental d\n(residue 20 left out of r and rho)", fontsize=8, va="center")
            continue
        ok = have & np.isfinite(d) & (res != 20)
        sx.scatter(prof["experiment"][ok], d[ok], s=8, color="k")
        sx.scatter(prof["experiment"][res == 20], d[res == 20], s=14, color="#AE282D")
        lim = ymax
        sx.plot([0, lim], [0, lim], color="0.6", lw=0.8, ls="--")
        sx.set_xlim(0, lim)
        sx.set_ylim(0, lim)
        r = stats.pearsonr(prof["experiment"][ok], d[ok])[0]
        rho = stats.spearmanr(prof["experiment"][ok], d[ok])[0]
        sx.text(0.04, 0.96, f"r = {r:.2f}\nrho = {rho:.2f}", transform=sx.transAxes, va="top", fontsize=8)
        sx.set_ylabel("predicted d", fontsize=8)
        sx.tick_params(labelsize=7)
    axes[-1, 0].set_xlabel("Residue index")
    axes[-1, 1].set_xlabel("experimental d", fontsize=8)
    axes[-1, 0].set_xlim(0, 160)
    fig.suptitle("Weighted 1H/15N chemical shift distance, M20I vs WT: experiment and UCBShift-X predictions", fontsize=11)
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------- figure 3
def figure_scatter(pred, out):
    fig, axes = plt.subplots(2, 3, figsize=(13, 8.2))
    panels = [(0, 0, "WT", "H", "WT_H_exp", "WT_H_pool", "WT: 1H (MD pool)"),
              (0, 1, "WT", "N", "WT_N_exp", "WT_N_pool", "WT: 15N (MD pool)"),
              (1, 0, "M20I", "H", "M20I_H_exp", "M20I_H_fit_csp", "M20I: 1H (fit to differences)"),
              (1, 1, "M20I", "N", "M20I_N_exp", "M20I_N_fit_csp", "M20I: 15N (fit to differences)")]
    for r, c, system, atom, xe, yp, title in panels:
        ax = axes[r, c]
        x, y = pred[xe].to_numpy(), pred[yp].to_numpy()
        ok = np.isfinite(x) & np.isfinite(y)
        ax.scatter(x[ok], y[ok], s=9, color=SYS_COLORS[system], alpha=0.8)
        lo, hi = np.nanmin(np.r_[x[ok], y[ok]]), np.nanmax(np.r_[x[ok], y[ok]])
        ax.plot([lo, hi], [lo, hi], color="0.5", ls="--", lw=0.8)
        rmse = np.sqrt(np.mean((y[ok] - x[ok]) ** 2))
        ax.text(0.04, 0.96, f"RMSE {rmse:.2f} ppm\nr = {np.corrcoef(x[ok], y[ok])[0, 1]:.2f}\nn = {ok.sum()}",
                transform=ax.transAxes, va="top", fontsize=8)
        ax.set_xlabel(f"experimental {atom} (ppm)")
        ax.set_ylabel(f"predicted {atom} (ppm)")
        ax.set_title(title, fontsize=10)
    for r, atom in enumerate(["H", "N"]):
        ax = axes[r, 2]
        x = (pred[f"M20I_{atom}_exp"] - pred[f"WT_{atom}_exp"]).to_numpy()
        for key, color, lab in [("pool", "0.6", "MD pools"), ("fit_csp", "#08519c", "M20I fit to differences")]:
            y = (pred[f"M20I_{atom}_{key}"] - pred[f"WT_{atom}_pool"]).to_numpy()
            ok = np.isfinite(x) & np.isfinite(y)
            ax.scatter(x[ok], y[ok], s=9, color=color, alpha=0.8,
                       label=f"{lab}: r = {np.corrcoef(x[ok & (pred.residue != 20)], y[ok & (pred.residue != 20)])[0, 1]:.2f}")
        lim = np.nanmax(np.abs(np.r_[x[np.isfinite(x)]])) * 1.1
        ax.axhline(0, color="0.8", lw=0.6)
        ax.axvline(0, color="0.8", lw=0.6)
        ax.plot([-lim, lim], [-lim, lim], color="0.5", ls="--", lw=0.8)
        ax.set_xlabel(f"experimental {atom}(M20I) - {atom}(WT) (ppm)")
        ax.set_ylabel(f"predicted {atom}(M20I) - {atom}(WT) (ppm)")
        ax.set_title(f"M20I - WT, {atom} (r without residue 20; r < 0: opposite directions)", fontsize=9)
        ax.legend(frameon=False, fontsize=7, loc="upper left")
    fig.suptitle("UCBShift-X predicted vs experimental amide shifts (WT: MD pool; M20I: fit to M20I - WT differences)",
                 fontsize=11)
    fig.tight_layout()
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------- figure 4
def load_ft2(path):
    dic, data = ng.pipe.read(path)
    uc_f1, uc_f2 = ng.pipe.make_uc(dic, data, 0), ng.pipe.make_uc(dic, data, 1)
    return np.asarray(data), (*uc_f2.ppm_limits(), *uc_f1.ppm_limits())


def contour_levels(data, pct=99.0, mult=0.21, factor=1.3, num=8):    # as in plot_hsqc_overlay.py
    pos = data[data > 0]
    return np.percentile(pos, pct) * mult * factor ** np.arange(num)


def synthetic_spectrum(H, N, fwhm_h=0.03, fwhm_n=0.35):
    h = np.linspace(min(H_RANGE), max(H_RANGE), 900)
    n = np.linspace(min(N_RANGE), max(N_RANGE), 700)
    sh, sn = fwhm_h / 2.355, fwhm_n / 2.355
    gh = np.exp(-0.5 * ((h[None, :] - H[:, None]) / sh) ** 2)    # peaks x h
    gn = np.exp(-0.5 * ((n[None, :] - N[:, None]) / sn) ** 2)    # peaks x n
    return h, n, gn.T @ gh                                         # n x h


def style_hsqc(ax):
    ax.set_xlim(*H_RANGE)
    ax.set_ylim(*N_RANGE)
    ax.set_box_aspect(1)
    ax.set_xlabel(r"$^{1}$H (ppm)")
    ax.set_ylabel(r"$^{15}$N (ppm)")


def figure_hsqc(pred, w, out_main, out_zoom):
    spec = {s: load_ft2(f"{SPECTRA}/DHFR_{s}_NADPH_TMP_HSQC.ft2") for s in ["WT", "M20I"]}
    pk = {"WT": ("WT_H_pool", "WT_N_pool"), "M20I": ("M20I_H_fit_csp", "M20I_N_fit_csp")}
    fig, axes = plt.subplots(1, 3, figsize=(17, 6))
    ax = axes[0]
    for s, (data, extent) in spec.items():
        ax.contour(data, levels=contour_levels(data), colors=SYS_COLORS[s], linewidths=0.3, extent=extent)
    for s in spec:    # assigned peak centres on top, to check the spectra and the table agree
        ax.plot(pred[f"{s}_H_exp"], pred[f"{s}_N_exp"], "+", color="k" if s == "WT" else "#ff7f0e", ms=4, mew=0.7)
    ax.set_title("Experimental HSQC (contours); assigned peaks + (black WT, orange M20I)", fontsize=10)
    ax = axes[1]
    for s, (hc, nc) in pk.items():
        ok = pred[hc].notna() & pred[nc].notna()
        h, n, z = synthetic_spectrum(pred[hc][ok].to_numpy(), pred[nc][ok].to_numpy())
        ax.contour(h, n, z, levels=0.25 * 1.3 ** np.arange(8), colors=SYS_COLORS[s], linewidths=0.4)
    ax.set_title("Predicted HSQC (UCBShift-X; WT: MD pool, M20I: fitted ensemble)", fontsize=10)
    ax = axes[2]
    data, extent = spec["M20I"]
    ax.contour(data, levels=contour_levels(data), colors="0.8", linewidths=0.3, extent=extent)
    ok = pred.M20I_H_exp.notna() & pred.M20I_H_fit_csp.notna()
    for _, r in pred[ok].iterrows():
        ax.plot([r.M20I_H_exp, r.M20I_H_fit_csp], [r.M20I_N_exp, r.M20I_N_fit_csp], color="0.5", lw=0.4)
    ax.plot(pred.M20I_H_exp[ok], pred.M20I_N_exp[ok], "o", color=SYS_COLORS["M20I"], ms=2.5, label="experimental peak")
    ax.plot(pred.M20I_H_fit_csp[ok], pred.M20I_N_fit_csp[ok], "o", mfc="none", mec=SYS_COLORS["M20I"], ms=3, mew=0.6,
            label="predicted peak")
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    ax.set_title("M20I: predicted vs experimental peak positions", fontsize=10)
    for ax in axes:
        style_hsqc(ax)
    for i, (s, c) in enumerate(SYS_COLORS.items()):
        axes[0].text(0.02, 0.98 - 0.05 * i, f"{s}:NADPH:TMP", color=c, transform=axes[0].transAxes, va="top", fontsize=9)
        axes[1].text(0.02, 0.98 - 0.05 * i, s, color=c, transform=axes[1].transAxes, va="top", fontsize=9)
    fig.tight_layout()
    fig.savefig(out_main, dpi=300, bbox_inches="tight")
    plt.close(fig)

    # zoom panels: residues with the largest experimental shift distance; predicted M20I peak = experimental WT
    # peak + predicted M20I - WT difference (so the panel compares the shift vectors, not absolute positions)
    d_exp = weighted_distance((pred.M20I_H_exp - pred.WT_H_exp).to_numpy(), (pred.M20I_N_exp - pred.WT_N_exp).to_numpy(),
                              pred.M20I_resname, w)
    top = pred.residue[np.argsort(-np.nan_to_num(d_exp))[:8]].to_numpy()
    fig, axes = plt.subplots(2, 4, figsize=(14, 7.4))
    for ax, res in zip(axes.ravel(), top):
        r = pred.set_index("residue").loc[res]
        h0, n0 = r.WT_H_exp, r.WT_N_exp
        dh = {k: r[f"M20I_H_{k}"] - r[f"WT_H_pool"] for k in ["pool", "fit_csp"]}
        dn = {k: r[f"M20I_N_{k}"] - r[f"WT_N_pool"] for k in ["pool", "fit_csp"]}
        span_h = max(0.12, 1.6 * max(abs(r.M20I_H_exp - h0), *map(abs, dh.values())))
        span_n = max(0.8, 1.6 * max(abs(r.M20I_N_exp - n0), *map(abs, dn.values())))
        for s, (data, extent) in spec.items():
            ax.contour(data, levels=contour_levels(data), colors=SYS_COLORS[s], linewidths=0.4, extent=extent, alpha=0.5)
        ax.annotate("", (r.M20I_H_exp, r.M20I_N_exp), (h0, n0), arrowprops=dict(arrowstyle="->", color="k", lw=1.4))
        for k, color, ls in [("pool", "0.55", "--"), ("fit_csp", "#08519c", "-")]:
            ax.annotate("", (h0 + dh[k], n0 + dn[k]), (h0, n0),
                        arrowprops=dict(arrowstyle="->", color=color, lw=1.4, ls=ls))
        ax.plot(h0, n0, "o", color=SYS_COLORS["WT"], ms=5)
        ax.plot(r.M20I_H_exp, r.M20I_N_exp, "o", color=SYS_COLORS["M20I"], ms=5)
        ax.set_xlim(h0 + span_h, h0 - span_h)
        ax.set_ylim(n0 + span_n, n0 - span_n)
        ax.set_title(f"{r.M20I_resname.title()}{res}  (exp d = {d_exp[pred.residue == res][0]:.2f})", fontsize=9)
        ax.tick_params(labelsize=7)
    for ax in axes[1]:
        ax.set_xlabel(r"$^{1}$H (ppm)", fontsize=8)
    for ax in axes[:, 0]:
        ax.set_ylabel(r"$^{15}$N (ppm)", fontsize=8)
    handles = [plt.Line2D([], [], color="k", lw=1.4, label="experimental WT -> M20I"),
               plt.Line2D([], [], color="0.55", lw=1.4, ls="--", label="predicted, MD pools"),
               plt.Line2D([], [], color="#08519c", lw=1.4, label="predicted, M20I fitted ensemble")]
    fig.legend(handles=handles, loc="upper center", ncol=3, frameon=False, fontsize=9, bbox_to_anchor=(0.5, 1.0))
    fig.suptitle("Largest experimental WT -> M20I peak shifts and the predicted shift vectors "
                 "(drawn from the experimental WT peak)", fontsize=10, y=1.04)
    fig.tight_layout()
    fig.savefig(out_zoom, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--stamp", default=f"{date.today():%Y%m%d}", help="date stamp of the fit_ensemble.py outputs")
    p.add_argument("--results", default=RESULTS)
    p.add_argument("--figures", default=FIGURES)
    args = p.parse_args()
    R, F, st = args.results, args.figures, args.stamp
    pops = pd.read_csv(f"{R}/ensemble_fit_populations_{st}.csv")
    pred = pd.read_csv(f"{R}/ensemble_fit_predicted_shifts_{st}.csv")
    fits = {n: dict(np.load(f"{R}/ensemble_fit_{n.replace(' ', '_')}_{st}.npz")) for n in ["M20I abs", "M20I csp"]}
    w = pd.read_csv(f"{HERE}/aa_weights_ref43.csv").set_index("resname")
    tag = f"charmm_tmp_plus_{st}"
    outs = [f"{F}/ensemble_fit_populations_{tag}.png", f"{F}/ensemble_fit_predicted_csp_{tag}.png",
            f"{F}/ensemble_fit_shift_scatter_{tag}.png", f"{F}/ensemble_fit_hsqc_{tag}.png",
            f"{F}/ensemble_fit_hsqc_zoom_{tag}.png"]
    figure_populations(pops, fits, outs[0])
    figure_csp(pred, w, outs[1])
    figure_scatter(pred, outs[2])
    figure_hsqc(pred, w, outs[3], outs[4])
    print("\n".join(f"wrote {o}" for o in outs))


if __name__ == "__main__":
    main()
