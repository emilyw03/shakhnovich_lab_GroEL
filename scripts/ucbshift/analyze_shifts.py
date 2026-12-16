"""Predicted M20I vs WT amide chemical shift distances from UCBShift-X shifts of MD frames.

For each comparison (a group of M20I frames vs a group of WT frames) the H and N shifts are averaged over the frames of
each group first, then
    d(i) = sqrt( (w_N,j * dN(i))^2 + (w_H,j * dH(i))^2 ),   dX(i) = <X>_M20I(i) - <X>_WT(i)
with the amino-acid-specific weights of Ref. 43 (aa_weights_ref43.csv), j the residue type (M20I sequence, so Ile at 20
unless --res20 MET). Prolines and residue 1 (no backbone amide H) are left out.

Uncertainty: bootstrap, resampling within each group with replacement; the unit is the replica when the group's frames
come from at least 3 replicas, otherwise 100 ns blocks. Noise floor: the same d between two halves of the WT replicas
(01+03 vs 04+05), which shows how large d gets from sampling alone (d is never negative, so noise only adds to it).

Run with the openMM env:  python scripts/ucbshift/analyze_shifts.py --run ~/scratch/GroEL/runs/<run>
"""
import argparse
import glob
import os
from datetime import date

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt    # noqa: E402
import numpy as np    # noqa: E402
import pandas as pd    # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = "/n/home00/ewang03/lab/GroEL/results/1us_charmm_tmp_plus_2026-11-22/ucbshift"
FIGURES = "/n/home00/ewang03/lab/GroEL/figures/charmm_nadp_tmp_plus_20261202"
LOOPS = {"M20 loop": (9, 23), "F-G loop": (117, 131), "G-H loop": (142, 149)}
N_BOOT = 1000
BLOCK_NS = 100

WT4 = ["01", "03", "04", "05"]    # WT replicas for these comparisons (frames.csv also has rep 02, used by fit_ensemble.py)
WT_ALL = dict(system="WT", replica=WT4)
COMPARISONS = {    # name: (M20I frame filter, WT frame filter); filters are column == value (lists: isin)
    "M20I all vs WT all": (dict(system="M20I"), WT_ALL),
    "M20I rep 05 vs WT all": (dict(system="M20I", replica="05"), WT_ALL),
    "M20I closed vs WT closed": (dict(system="M20I", state="closed"), dict(system="WT", replica=WT4, state="closed")),
    "M20I open vs WT closed": (dict(system="M20I", state="open"), dict(system="WT", replica=WT4, state="closed")),
    "M20I rep 05 closed vs WT closed": (dict(system="M20I", replica="05", state="closed"), dict(system="WT", replica=WT4, state="closed")),
    "M20I rep 05 open vs WT closed": (dict(system="M20I", replica="05", state="open"), dict(system="WT", replica=WT4, state="closed")),
}
NOISE = ("noise floor: WT 01+03 vs WT 04+05", dict(system="WT", replica=["01", "03"]), dict(system="WT", replica=["04", "05"]))


def select(frames, filt):
    m = np.ones(len(frames), bool)
    for col, val in filt.items():
        m &= frames[col].isin(val if isinstance(val, list) else [val]).to_numpy()
    return frames[m]


def units(sub):
    '''bootstrap unit of each frame: replica if >= 3 replicas, else (replica, 100 ns block)'''
    if sub.replica.nunique() >= 3:
        return sub.system + " " + sub.replica
    return sub.system + " " + sub.replica + " " + (sub.time_ns // BLOCK_NS).astype(int).astype(str)


def group_sums(sub, H, N):
    '''per bootstrap unit: frame count and sums of H and N shifts (residues as columns)'''
    u = units(sub).to_numpy()
    out = {}
    for name in np.unique(u):
        idx = sub.index[u == name]
        out[name] = (len(idx), H.loc[idx].sum().to_numpy(), N.loc[idx].sum().to_numpy())
    return out


def mean_of(sums, names):
    n = sum(sums[k][0] for k in names)
    return sum(sums[k][1] for k in names) / n, sum(sums[k][2] for k in names) / n


def distance(dH, dN, wH, wN):
    return np.sqrt((wN * dN) ** 2 + (wH * dH) ** 2)


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--run", required=True, help="run folder with frames.csv and shifts/")
    p.add_argument("--res20", default="ILE", choices=["ILE", "MET"], help="residue type for the weights at 20")
    p.add_argument("--results", default=RESULTS, help="folder for the CSV")
    p.add_argument("--figures", default=FIGURES, help="folder for the figure")
    args = p.parse_args()

    frames = pd.read_csv(f"{args.run}/frames.csv", dtype={"replica": str})
    frames = frames[frames["set"] == "ensemble"].copy()
    frames["csv"] = [f"{args.run}/shifts/" + os.path.basename(x).replace(".pdb", ".csv") for x in frames.pdb]
    done = frames.csv.map(os.path.exists)
    if not done.all():
        print(f"warning: {(~done).sum()} of {len(frames)} frames have no shifts yet; using the {done.sum()} done")
    frames = frames[done].reset_index(drop=True)

    H, N, resname = {}, {}, None
    for i, f in zip(frames.index, frames.csv):
        s = pd.read_csv(f).set_index("RESNUM")
        H[i], N[i] = s.H_X, s.N_X
        if resname is None and frames.system[i] == "M20I":
            resname = s.RESNAME
    H, N = pd.DataFrame(H).T, pd.DataFrame(N).T    # frames x residues
    residues = H.columns.to_numpy()
    if args.res20 == "MET":
        resname = resname.copy()
        resname.loc[20] = "MET"
    w = pd.read_csv(f"{HERE}/aa_weights_ref43.csv").set_index("resname")
    wH, wN = w.w_H.reindex(resname).to_numpy(), w.w_N.reindex(resname).to_numpy()
    keep = (resname.to_numpy() != "PRO") & (residues != 1)

    rng = np.random.default_rng(0)
    rows, summary = [], []
    for name, fm, fw in [(k, *v) for k, v in COMPARISONS.items()] + [NOISE]:
        sm, sw = select(frames, fm), select(frames, fw)
        if len(sm) == 0 or len(sw) == 0:
            print(f"{name}: no frames in one group, skipped")
            continue
        um, uw = group_sums(sm, H, N), group_sums(sw, H, N)
        (Hm, Nm), (Hw, Nw) = mean_of(um, list(um)), mean_of(uw, list(uw))
        dH, dN = Hm - Hw, Nm - Nw
        d = distance(dH, dN, wH, wN)
        boot = []
        for _ in range(N_BOOT):
            (bHm, bNm), (bHw, bNw) = mean_of(um, list(rng.choice(list(um), len(um)))), mean_of(uw, list(rng.choice(list(uw), len(uw))))
            boot.append(distance(bHm - bHw, bNm - bNw, wH, wN))
        lo, hi = np.percentile(boot, [16, 84], axis=0)
        rows.append(pd.DataFrame({"comparison": name, "residue": residues, "resname": resname.to_numpy(),
                                  "used": keep, "dH": dH, "dN": dN, "d_weighted": d, "d_p16": lo, "d_p84": hi,
                                  "n_frames_m20i": len(sm), "n_frames_wt": len(sw),
                                  "boot_units_m20i": len(um), "boot_units_wt": len(uw)}))
        dk = pd.Series(d[keep], index=residues[keep])
        summary.append({"comparison": name, "frames M20I": len(sm), "frames WT": len(sw),
                        "median d": dk.median(), "mean d": dk.mean(),
                        "top residues (d)": ", ".join(f"{r} ({v:.2f})" for r, v in dk.drop(20, errors="ignore").nlargest(6).items()),
                        "d at 20": dk.get(20, np.nan)})
    if not rows:
        raise SystemExit("no comparison has frames in both groups yet")
    table = pd.concat(rows, ignore_index=True)

    os.makedirs(args.results, exist_ok=True)
    stamp = f"{date.today():%Y%m%d}"
    out_csv = f"{args.results}/predicted_csp_m20i_vs_wt_ucbshift_x_{stamp}.csv"
    table.to_csv(out_csv, index=False)
    pd.set_option("display.width", 250, "display.max_colwidth", 80, "display.precision", 3)
    print(pd.DataFrame(summary).to_string(index=False))
    print(f"\nwrote {out_csv}")

    # ---- figure: one panel per comparison, styled like the experimental plot ----
    names = [n for n in COMPARISONS if n in set(table.comparison)]
    noise = table[table.comparison == NOISE[0]].set_index("residue")
    fig, axes = plt.subplots(len(names), 1, figsize=(11, 2.6 * len(names)), sharex=True)
    for ax, name in zip(np.atleast_1d(axes), names):
        t = table[(table.comparison == name) & table.used]
        for label, (lo, hi) in LOOPS.items():
            ax.axvspan(lo, hi, color="#f6dde3", zorder=0)
        if len(noise):
            nz = noise[noise.used]
            ax.plot(nz.index, nz.d_weighted, color="0.6", lw=1, label="noise floor (WT 01+03 vs 04+05)", zorder=1)
        ax.fill_between(t.residue, t.d_p16, t.d_p84, color="0.2", alpha=0.2, lw=0, zorder=2)
        ax.plot(t.residue, t.d_weighted, "-o", color="k", ms=3, lw=1, zorder=3)
        ax.set_title(f"{name}  ({t.n_frames_m20i.iloc[0]} vs {t.n_frames_wt.iloc[0]} frames)", fontsize=10, loc="left")
        ax.set_ylabel("predicted d (ppm)")
        ax.set_ylim(bottom=0)
    ax.set_xlim(0, 160)
    ax.set_xlabel("Residue index")
    np.atleast_1d(axes)[0].legend(loc="upper right", fontsize=8, frameon=False)
    fig.suptitle("UCBShift-X predicted weighted amide shift distance, M20I vs WT (CHARMM, NADPH + TMP+, pH 7); "
                 "band = 16-84% bootstrap", fontsize=10)
    fig.tight_layout()
    out_png = f"{args.figures}/predicted_csp_m20i_vs_wt_ucbshift_x_charmm_tmp_plus_{stamp}.png"
    fig.savefig(out_png, dpi=200)
    print(f"wrote {out_png}")


if __name__ == "__main__":
    main()
