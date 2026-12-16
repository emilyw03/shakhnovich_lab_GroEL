"""UCBShift-X on the WT (6XG5) and M20I NADPH:TMP crystal structures, compared with experiment and the MD ensembles.

Question: the MD ensembles predict M20I - WT amide shift changes in the Met20 loop that point the opposite way to the
experiment (signed r_N about -0.7 for residues 9-24). If the crystal structures, run through the same predictor,
get the direction right, the MD loop structure is at fault; if they get it wrong too, the predictor is.

Inputs: the crystal run (prep_crystals.py -> run_ucbshift_x.py, set = crystal), the experimental shifts
(shifts_data_summary.xlsx), and fit_ensemble.py's outputs for the MD side (predicted shifts and direction check).

Same definitions as fit_ensemble.py: experimental M20I - WT, weighted distance d with the M20I residue's Ref. 43
weights (Ile at 20, as in the sheet), residue 20 left out of every correlation, regions 9-24 / outside / F-G
(116-132) + G-H (142-150), 15N sign agreement on the 25 largest experimental |dN|.

Run with the openMM env:
  python scripts/ucbshift/crystal_check.py --run ~/scratch/GroEL/runs/2026-12-15_ucbshift_crystal
"""
import argparse
import os
import sys
from datetime import date

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt    # noqa: E402
import numpy as np    # noqa: E402
import pandas as pd    # noqa: E402
from scipy.stats import spearmanr    # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from fit_ensemble import RESULTS, SYSTEMS, load_exp    # noqa: E402

FIGURES = "/n/home00/ewang03/lab/GroEL/figures/charmm_nadp_tmp_plus_20261202"
LOOPS = {"M20 loop": (9, 23), "F-G loop": (117, 131), "G-H loop": (142, 149)}    # shading, as in plot_ensemble_fit.py
WRONG_WAY = [14, 15, 18, 23, 118]    # residues that drove the MD's wrong-direction loop signal
# bar colors, checked for separation under protan/deutan/tritan simulation (adjacent pairs >= 15 normal, >= 12 CVD)
COLORS = {"crystals": "#e8601c", "MD pools": "#c4c4c4", "M20I closed only, WT pool": "#3f8f5a",
          "M20I open only, WT pool": "#7b5ea7"}
LABELS = {"crystals": "crystals (6XG5 / M20I)", "MD pools": "MD pools (all frames)",
          "M20I closed only, WT pool": "MD: M20I closed only", "M20I open only, WT pool": "MD: M20I open only"}


def load_crystals(run):
    frames = pd.read_csv(f"{run}/frames.csv")
    frames = frames[frames["set"] == "crystal"]
    out = {}
    for row in frames.itertuples():
        csv = f"{run}/shifts/" + os.path.basename(row.pdb).replace(".pdb", ".csv")
        if not os.path.exists(csv):
            raise SystemExit(f"no shifts yet for {row.pdb}")
        out[(row.system, row.group)] = pd.read_csv(csv).set_index("RESNUM")
    return frames, out


def regions(r):
    in_m20 = (r >= 9) & (r <= 24)
    in_fg_gh = ((r >= 116) & (r <= 132)) | ((r >= 142) & (r <= 150))
    return {"all residues": np.ones(len(r), bool), "M20 loop 9-24": in_m20, "outside 9-24": ~in_m20,
            "F-G and G-H loops": in_fg_gh}


def direction_rows(name, pH, pN, eH, eN, r):
    big = np.zeros(len(r), bool)
    big[np.argsort(-np.nan_to_num(np.abs(eN) * (r != 20)))[:25]] = True
    rows = []
    for reg, mask in regions(r).items():
        k = mask & (r != 20) & np.isfinite(eH) & np.isfinite(eN) & np.isfinite(pH) & np.isfinite(pN)
        rows.append(dict(comparison=name, region=reg, n=int(k.sum()),
                         r_H=np.corrcoef(eH[k], pH[k])[0, 1], r_N=np.corrcoef(eN[k], pN[k])[0, 1],
                         N_sign_agree_top25=np.mean(np.sign(eN[k & big]) == np.sign(pN[k & big]))))
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", required=True, help="crystal run folder (frames.csv, shifts/)")
    p.add_argument("--md-stamp", default="20261215", help="date stamp of fit_ensemble.py outputs to compare with")
    p.add_argument("--results", default=RESULTS)
    p.add_argument("--figures", default=FIGURES)
    args = p.parse_args()
    stamp = f"{date.today():%Y%m%d}"

    frames, cry = load_crystals(args.run)
    exp, w = load_exp()
    md = pd.read_csv(f"{args.results}/ensemble_fit_predicted_shifts_{args.md_stamp}.csv").set_index("residue")
    md_dir = pd.read_csv(f"{args.results}/ensemble_fit_direction_check_{args.md_stamp}.csv")
    res = exp["WT"].index.to_numpy()
    for (system, group), d in cry.items():
        names = d.RESNAME.reindex(res)
        bad = (exp[system]["Amino Acid"].str.upper() != names).sum()
        assert bad == 0, f"{system} {group}: {bad} residue names differ from experiment"

    # per-residue table: experiment, crystals (alt A, alt B), MD pools
    wm = w.reindex(exp["M20I"]["Amino Acid"].str.upper())
    wH, wN = wm.w_H.to_numpy(), wm.w_N.to_numpy()
    tab = pd.DataFrame({"residue": res, "WT_resname": exp["WT"]["Amino Acid"].str.upper().to_numpy(),
                        "M20I_resname": exp["M20I"]["Amino Acid"].str.upper().to_numpy()})
    for s in SYSTEMS:
        tab[f"{s}_H_exp"], tab[f"{s}_N_exp"] = exp[s].H.to_numpy(), exp[s].N.to_numpy()
        for g in ["altA", "altB"]:
            tab[f"{s}_H_crystal_{g}"] = cry[(s, g)].H_X.reindex(res).to_numpy()
            tab[f"{s}_N_crystal_{g}"] = cry[(s, g)].N_X.reindex(res).to_numpy()
        tab[f"{s}_H_pool"], tab[f"{s}_N_pool"] = md[f"{s}_H_pool"].reindex(res).to_numpy(), md[f"{s}_N_pool"].reindex(res).to_numpy()
    has_phenix = ("M20I", "phenixH_altA") in cry
    if has_phenix:    # M20I model with its deposited riding H (WT 6XG5 has none: compared with WT + reduce H)
        tab["M20I_H_crystal_phenixH"] = cry[("M20I", "phenixH_altA")].H_X.reindex(res).to_numpy()
        tab["M20I_N_crystal_phenixH"] = cry[("M20I", "phenixH_altA")].N_X.reindex(res).to_numpy()
        tab["WT_H_crystal_phenixH"], tab["WT_N_crystal_phenixH"] = tab.WT_H_crystal_altA, tab.WT_N_crystal_altA
    diffs = [("exp", "exp"), ("crystal", "crystal_altA"), ("crystal_altB", "crystal_altB"), ("pool", "pool")]
    diffs += [("crystal_phenixH", "crystal_phenixH")] if has_phenix else []
    for tag, col in diffs:
        tab[f"dH_{tag}"] = tab[f"M20I_H_{col}"] - tab[f"WT_H_{col}"]
        tab[f"dN_{tag}"] = tab[f"M20I_N_{col}"] - tab[f"WT_N_{col}"]
        tab[f"d_{tag}"] = np.sqrt((wH * tab[f"dH_{tag}"]) ** 2 + (wN * tab[f"dN_{tag}"]) ** 2)
    tab.to_csv(f"{args.results}/crystal_shifts_per_residue_{stamp}.csv", index=False)

    # nulls: what the predictor does to one structure when nothing biological changes (d, same weights)
    def null_d(s, ga, gb):
        return np.sqrt((wH * (tab[f"{s}_H_crystal_{ga}"] - tab[f"{s}_H_crystal_{gb}"])) ** 2
                       + (wN * (tab[f"{s}_N_crystal_{ga}"] - tab[f"{s}_N_crystal_{gb}"])) ** 2).to_numpy()
    null_conf = np.r_[null_d("WT", "altA", "altB"), null_d("M20I", "altA", "altB")]
    null_h = null_d("M20I", "altA", "phenixH") if has_phenix else None

    r = res
    eH, eN = tab.dH_exp.to_numpy(), tab.dN_exp.to_numpy()
    rows = []
    comps = [("crystals", "crystal"), ("crystals, alt B", "crystal_altB"), ("MD pools", "pool")]
    comps += [("crystals, M20I phenix H", "crystal_phenixH")] if has_phenix else []
    for name, tag in comps:
        rows += direction_rows(name, tab[f"dH_{tag}"].to_numpy(), tab[f"dN_{tag}"].to_numpy(), eH, eN, r)
    dcheck = pd.DataFrame(rows)
    # the MD pools row must match fit_ensemble.py's own direction check (same data, same definitions)
    mine = dcheck[dcheck.comparison == "MD pools"].set_index("region")[["r_H", "r_N"]]
    theirs = md_dir[md_dir.comparison == "MD pools"].set_index("region")[["r_H", "r_N"]]
    assert np.allclose(mine.loc[theirs.index], theirs), "MD pools direction check does not reproduce fit_ensemble.py"
    others = md_dir[md_dir.comparison.isin(["M20I closed only, WT pool", "M20I open only, WT pool",
                                            "M20I fit to differences, WT pool"])]
    dcheck = pd.concat([dcheck, others], ignore_index=True)
    dcheck.to_csv(f"{args.results}/crystal_direction_check_{stamp}.csv", index=False)

    # ---------------------------------------------------------------- report
    print("== signed r of predicted vs experimental M20I - WT, 15N (residue 20 left out)")
    print(dcheck.pivot(index="comparison", columns="region", values="r_N").round(2).to_string())
    print("\n== same, 1H")
    print(dcheck.pivot(index="comparison", columns="region", values="r_H").round(2).to_string())
    print("\n== 15N sign agreement, 25 largest experimental |dN|")
    print(dcheck.pivot(index="comparison", columns="region", values="N_sign_agree_top25").round(2).to_string())

    ok = (r != 20) & np.isfinite(tab.d_exp)
    print("\n== weighted distance d profile vs experiment (residue 20 left out)")
    for tag, lab in [(t, n) for n, t in comps]:
        k = ok & np.isfinite(tab[f"d_{tag}"])
        print(f"  {lab:15s} Pearson {np.corrcoef(tab.d_exp[k], tab[f'd_{tag}'][k])[0, 1]:.2f}  "
              f"Spearman {spearmanr(tab.d_exp[k], tab[f'd_{tag}'][k])[0]:.2f}  median d {tab[f'd_{tag}'][k].median():.3f} "
              f"(experiment {tab.d_exp[k].median():.3f}), d at residue 20 {tab.loc[r == 20, f'd_{tag}'].iloc[0]:.3f} "
              f"(experiment {tab.loc[r == 20, 'd_exp'].iloc[0]:.3f})")

    print("\n== absolute shifts vs experiment (all assigned residues): RMSE / Pearson r")
    for s in SYSTEMS:
        for col, lab in [("crystal_altA", "crystal alt A"), ("pool", "MD pool")]:
            out = []
            for a in ["H", "N"]:
                x, y = tab[f"{s}_{a}_exp"], tab[f"{s}_{a}_{col}"]
                k = np.isfinite(x) & np.isfinite(y)
                out.append(f"{a} {np.sqrt(((x[k] - y[k]) ** 2).mean()):.2f} / {np.corrcoef(x[k], y[k])[0, 1]:.2f}")
            print(f"  {s:5s} {lab:14s} " + "   ".join(out))

    print("\n== nulls (same structure, nothing biological changed): weighted d, median / 90th percentile / max")
    for lab, y in [("conformer A vs B (both crystals)", null_conf), ("M20I reduce H vs phenix H", null_h)]:
        if y is not None:
            y = y[np.isfinite(y)]
            print(f"  {lab:34s} {np.median(y):.3f} / {np.percentile(y, 90):.3f} / {y.max():.3f}  "
                  f"(experiment M20I - WT: {tab.d_exp.median():.3f} / {tab.d_exp.quantile(0.9):.3f} / {tab.d_exp.max():.3f})")
    for s in SYSTEMS:
        dh = (tab[f"{s}_H_crystal_altA"] - tab[f"{s}_H_crystal_altB"]).abs()
        dn = (tab[f"{s}_N_crystal_altA"] - tab[f"{s}_N_crystal_altB"]).abs()
        print(f"  {s:5s} conformer A vs B, largest: H {dh.max():.3f} (res {r[dh.idxmax()]}), "
              f"N {dn.max():.3f} (res {r[dn.idxmax()]}); residues with |dN| > 0.1: {(dn > 0.1).sum()}")

    top = tab.loc[ok].nlargest(12, "d_exp").index.tolist()
    extra = [i for i in tab.index[np.isin(r, WRONG_WAY)] if i not in top]
    cols = ["residue", "M20I_resname", "d_exp", "dH_exp", "dN_exp", "d_crystal", "dH_crystal", "dN_crystal",
            "d_pool", "dH_pool", "dN_pool"]
    print("\n== largest experimental changes, plus residues 14, 15, 18, 23, 118 (ppm, M20I - WT)")
    print(tab.loc[top + extra, cols].round(3).to_string(index=False))

    # ---------------------------------------------------------------- figure
    plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False})
    fig = plt.figure(figsize=(12.5, 9.5))
    gs = fig.add_gridspec(3, 3, height_ratios=[1, 1.1, 1.1], hspace=0.5, wspace=0.32)

    # A: d profile. Log scale: the crystal-to-crystal differences sit an order of magnitude above the experiment.
    ax = fig.add_subplot(gs[0, :2])
    for lab, (lo, hi) in LOOPS.items():
        ax.axvspan(lo, hi, color="pink", alpha=0.3, lw=0)
        ax.text((lo + hi) / 2, 1.0, lab, transform=ax.get_xaxis_transform(), ha="center", va="bottom", fontsize=7)
    for tag, lab, color, lw, ms in [("pool", "MD pools (all frames)", "#a6a6a6", 1.2, 0),
                                    ("crystal", "crystals (6XG5 / M20I model)", COLORS["crystals"], 1.2, 2.5),
                                    ("exp", "experiment", "k", 1.4, 2.5)]:
        y = tab[f"d_{tag}"].to_numpy()
        have = np.isfinite(y) & np.isfinite(tab.d_exp.to_numpy())
        ax.plot(r[have], np.clip(y[have], 3e-3, None), "-o" if ms else "-", color=color, lw=lw, ms=ms, label=lab)
    ax.set_yscale("log")
    ax.set_ylim(3e-3, 3)
    ax.set_xlim(0, 160)
    ax.set_xlabel("residue")
    ax.set_ylabel("weighted distance d (ppm)")
    ax.legend(loc="lower center", frameon=False, ncol=3, fontsize=7, bbox_to_anchor=(0.5, -0.02))
    ax.set_title("A  M20I - WT weighted amide shift distance (log scale)", loc="left", pad=14)

    # B: how big the differences are, next to two nulls where nothing biological changes: the same crystal with
    # conformer A vs B, and the M20I model with reduce vs its own phenix riding hydrogens
    bx = fig.add_subplot(gs[0, 2])
    curves = [("experiment", tab.d_exp.to_numpy(), "k", "-"),
              ("crystals", tab.d_crystal.to_numpy(), COLORS["crystals"], "-"),
              ("MD pools", tab.d_pool.to_numpy(), "#8c8c8c", "-"),
              ("null: conformer A vs B", null_conf, COLORS["crystals"], ":")]
    if null_h is not None:
        curves.append(("null: reduce vs phenix H", null_h, COLORS["crystals"], "-."))
    for lab, y, color, ls in curves:
        y = np.sort(y[np.isfinite(y)])
        bx.step(np.clip(y, 3e-3, None), np.arange(1, len(y) + 1) / len(y), where="post", color=color, ls=ls, lw=1.6,
                label=lab)
    bx.set_xscale("log")
    bx.set_xlim(3e-3, 3)
    bx.set_ylim(0, 1)
    bx.set_xlabel("weighted distance d (ppm)")
    bx.set_ylabel("fraction of residues below")
    bx.legend(loc="center left", bbox_to_anchor=(1.02, 0.5), frameon=False, fontsize=7)
    bx.set_title("B  size of the differences", loc="left")

    in_m20 = (r >= 9) & (r <= 24) & (r != 20)
    for row_i, atom in [(1, "N"), (2, "H")]:
        e = tab[f"d{atom}_exp"].to_numpy()
        for col_i, (tag, lab) in enumerate([("crystal", "crystals"), ("pool", "MD pools")]):
            sx = fig.add_subplot(gs[row_i, col_i])
            pr = tab[f"d{atom}_{tag}"].to_numpy()
            k = np.isfinite(e) & np.isfinite(pr) & (r != 20)
            lim = np.nanmax(np.abs(np.r_[e[k], pr[k]])) * 1.08
            sx.axhline(0, color="0.85", lw=0.6)
            sx.axvline(0, color="0.85", lw=0.6)
            sx.plot([-lim, lim], [-lim, lim], color="0.6", ls="--", lw=0.8)
            sx.scatter(e[k & ~in_m20], pr[k & ~in_m20], s=10, color="#c4c4c4", lw=0, label="other residues")
            sx.scatter(e[k & in_m20], pr[k & in_m20], s=16, color="k", lw=0, label="M20 loop 9-24 (not 20)")
            far = np.maximum(np.abs(e), np.abs(pr)) > 0.15 * lim    # label only points clear of the origin cluster
            for i in np.where(k & np.isin(r, WRONG_WAY) & far)[0]:
                sx.annotate(str(r[i]), (e[i], pr[i]), xytext=(3, 2), textcoords="offset points", fontsize=7)
            rr = dcheck[(dcheck.comparison == ("crystals" if tag == "crystal" else "MD pools"))].set_index("region")
            sx.text(0.03, 0.97, f"r all {rr.loc['all residues', f'r_{atom}']:.2f}\n"
                    f"r loop 9-24 {rr.loc['M20 loop 9-24', f'r_{atom}']:.2f}",
                    transform=sx.transAxes, va="top", fontsize=7.5)
            sx.set_xlim(-lim, lim)
            sx.set_ylim(-lim, lim)
            sx.set_aspect("equal")
            unit = "$^{15}$N" if atom == "N" else "$^{1}$H"
            sx.set_xlabel(f"experimental {unit} M20I - WT (ppm)")
            sx.set_ylabel(f"predicted {unit} M20I - WT (ppm)")
            sx.set_title(f"{'CD'[row_i - 1]}{col_i + 1}  {lab}: {unit}", loc="left")
            if row_i == 1 and col_i == 0:
                sx.legend(loc="lower right", frameon=False, fontsize=7, handletextpad=0.2)

        rx = fig.add_subplot(gs[row_i, 2])
        regs = ["all residues", "M20 loop 9-24", "outside 9-24", "F-G and G-H loops"]
        bars = [("crystals", COLORS["crystals"], None, "crystals, conformer A"),
                ("crystals, alt B", COLORS["crystals"], "///", "crystals, conformer B")]
        bars += [("crystals, M20I phenix H", COLORS["crystals"], "...", "crystals, M20I with phenix H")] if has_phenix else []
        bars += [("MD pools", "#c4c4c4", None, "MD pools (all frames)")]
        width = 0.8 / len(bars)
        piv = dcheck.pivot(index="comparison", columns="region", values=f"r_{atom}")
        for j, (c, color, hatch, lab) in enumerate(bars):
            xs = np.arange(len(regs)) + (j - (len(bars) - 1) / 2) * width
            rx.bar(xs, piv.loc[c, regs], width * 0.9, color=color, label=lab, hatch=hatch,
                   edgecolor="w" if hatch else ("0.45" if c == "MD pools" else "none"), lw=0.5)
        rx.axhline(0, color="k", lw=0.6)
        rx.set_xticks(np.arange(len(regs)))
        rx.set_xticklabels(["all", "M20 loop\n9-24", "outside\n9-24", "F-G + G-H\nloops"])
        rx.set_ylim(-1, 1)
        rx.set_ylabel(f"signed r vs experimental {'$^{15}$N' if atom == 'N' else '$^{1}$H'}")
        rx.set_title(f"{'CD'[row_i - 1]}3  direction agreement (r > 0: same way)", loc="left")
        if row_i == 2:    # the lower half of the 1H panel is empty
            rx.legend(loc="lower center", frameon=False, fontsize=7)

    os.makedirs(args.figures, exist_ok=True)
    out = f"{args.figures}/crystal_check_charmm_tmp_plus_{stamp}.png"
    fig.suptitle("Does the wrong-direction M20-loop signal come from the MD or from UCBShift-X?", x=0.09, ha="left", fontsize=10)
    fig.savefig(out, dpi=200, bbox_inches="tight")
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
