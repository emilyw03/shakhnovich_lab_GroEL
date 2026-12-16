"""Fit Met20-loop state populations of the pooled MD frames to the experimental amide 1H/15N shifts.

Pool: every ensemble frame in frames.csv (all replicas of a system, one frame per 5 ns after 100 ns), with its
UCBShift-X H and N shifts and its loop state (closed, intermediate, open, occluded; prep_frames.py).

Ensemble model: a mixture of the states. Frames within a state are weighted equally, so the predicted shift of
residue r is  sum_s p_s <shift_r>_s  for state populations p (p_s >= 0, sum 1). Fitting state populations rather
than one weight per frame keeps the number of free parameters (3 or 4) far below the number of observables
(about 300), which matters because UCBShift-X's error on absolute shifts (about 0.5 ppm 1H, 2.7 ppm 15N) is several
times larger than the shift differences between states.

Objective: mean over residues of the squared weighted distance between predicted and experimental peaks,
    D^2(p) = mean_r [ (w_H,r * (H_pred - H_exp))^2 + (w_N,r * (N_pred - N_exp))^2 ],
with the residue-type weights of Ref. 43 (aa_weights_ref43.csv). Reported as RMS weighted distance D (ppm).

Fits:
  abs: each system against its own experimental shifts (WT: 4 states, M20I: the states present in its pool).
  csp: M20I against the experimental M20I - WT differences, with WT fixed at its MD pool; residue-specific
       prediction errors shared by WT and M20I cancel here. Weights use the M20I residue type (Ile at 20), as in
       the weighted_cs_distance sheet.
The minimum is found on a grid over the simplex (step 0.01).

Uncertainty: bootstrap (N_BOOT): residues resampled with replacement, and frames resampled within each state in
blocks (replica x 100 ns). Cross-validation (N_CV): fit on a random half of the residues, score the other half,
compared with the unweighted pool.

Run with the openMM env:  python scripts/ucbshift/fit_ensemble.py --run ~/scratch/GroEL/runs/<run>
"""
import argparse
import itertools
import os
from datetime import date

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
EXP_XLSX = ("/n/home00/ewang03/lab/GroEL/files_from_Junlang/structure_dynamics/nmr/hsqc_2d/"
            "weighted_chemical_shift_distance/shifts_data_summary.xlsx")
RESULTS = "/n/home00/ewang03/lab/GroEL/results/1us_charmm_tmp_plus_2026-11-22/ucbshift"
STATES = ["closed", "intermediate", "open", "occluded"]
SYSTEMS = ["WT", "M20I"]
BLOCK_NS = 100
GRID_STEP = 0.01
N_BOOT = 1000
N_CV = 200


# ---------------------------------------------------------------- data
def load_pool(run, allow_missing=False):
    frames = pd.read_csv(f"{run}/frames.csv", dtype={"replica": str})
    frames = frames[frames["set"] == "ensemble"].reset_index(drop=True)
    csv = [f"{run}/shifts/" + os.path.basename(p).replace(".pdb", ".csv") for p in frames.pdb]
    have = np.array([os.path.exists(c) for c in csv])
    if not have.all():
        if not allow_missing:
            raise SystemExit(f"{(~have).sum()} frames have no shifts yet (--allow-missing to fit without them)")
        print(f"WARNING: fitting without {(~have).sum()} frames that have no shifts yet")
        frames, csv = frames[have].reset_index(drop=True), [c for c, h in zip(csv, have) if h]
    H, N, resname = [], [], {}
    for c, system in zip(csv, frames.system):
        d = pd.read_csv(c).set_index("RESNUM")
        H.append(d.H_X)
        N.append(d.N_X)
        resname.setdefault(system, d.RESNAME)
    H, N = pd.DataFrame(H).reset_index(drop=True), pd.DataFrame(N).reset_index(drop=True)
    frames["unit"] = frames.replica + "_" + (frames.time_ns // BLOCK_NS).astype(int).astype(str)
    return frames, H, N, resname


def load_exp():
    exp = {s: pd.read_excel(EXP_XLSX, sheet_name=s).set_index("Index")[["Amino Acid", "H", "N"]] for s in SYSTEMS}
    w = pd.read_csv(f"{HERE}/aa_weights_ref43.csv").set_index("resname")
    return exp, w


# ---------------------------------------------------------------- simplex grid and fitting
def simplex_grid(k, step=GRID_STEP):
    n = int(round(1 / step))
    pts = [c for c in itertools.product(range(n + 1), repeat=k - 1) if sum(c) <= n]
    return np.array([list(c) + [n - sum(c)] for c in pts], float) / n


def quad(A, b, m):
    '''D^2(p) = p.G.p - 2 h.p + c for predicted = p @ A; A (k, obs), b (obs,), m (obs,) observable multiplicities;
    each residue contributes two observables (H and N), so the mean over residues is sum / (sum(m) / 2)'''
    nres = m.sum() / 2
    Am = A * m
    return Am @ A.T / nres, Am @ b / nres, (b * b * m).sum() / nres


def grid_values(grid, G, h, c):
    return np.einsum("ij,jk,ik->i", grid, G, grid) - 2 * grid @ h + c


class Fit:
    '''one fit: state-mean matrix from unit sums, experimental target, and the simplex grid'''

    def __init__(self, name, system, frames, X, target, ref=None):
        self.name, self.system = name, system
        sub = frames[frames.system == system]
        self.states = [s for s in STATES if (sub.state == s).any()]
        self.p_pool = np.array([(sub.state == s).mean() for s in self.states])
        # per state: list of (unit frame count, unit sum of the observables)
        self.units = {}
        for s in self.states:
            g = sub[sub.state == s].groupby("unit").groups
            self.units[s] = [(len(ix), X[ix].sum(0)) for ix in g.values()]
        self.ref = ref    # for csp: (units of the reference system pool) subtracted from every state mean
        self.target = target
        self.grid = simplex_grid(len(self.states))

    @staticmethod
    def pooled_mean(units, pick=None):
        pick = range(len(units)) if pick is None else pick
        n = sum(units[i][0] for i in pick)
        return sum(units[i][1] for i in pick) / n

    def A(self, rng=None):
        def mean(units):
            pick = None if rng is None else rng.integers(0, len(units), len(units))
            return self.pooled_mean(units, pick)
        A = np.stack([mean(self.units[s]) for s in self.states])
        if self.ref is not None:
            A = A - mean(self.ref)
        return A

    def values(self, A, m):
        G, h, c = quad(A, self.target, m)
        return grid_values(self.grid, G, h, c)

    def rms(self, A, p, m):
        G, h, c = quad(A, self.target, m)
        return float(np.sqrt(max(p @ G @ p - 2 * h @ p + c, 0)))


def run_fit(fit, nres, rng):
    m_all = np.ones(2 * nres)
    A0 = fit.A()
    v = fit.values(A0, m_all)
    best = fit.grid[np.argmin(v)]
    boot = []
    for _ in range(N_BOOT):
        r = np.bincount(rng.integers(0, nres, nres), minlength=nres).astype(float)
        boot.append(fit.grid[np.argmin(fit.values(fit.A(rng), np.concatenate([r, r])))])
    cv = []
    for _ in range(N_CV):
        train = np.zeros(nres)
        train[rng.choice(nres, nres // 2, replace=False)] = 1
        mt, ms = np.concatenate([train, train]), np.concatenate([1 - train, 1 - train])
        p = fit.grid[np.argmin(fit.values(A0, mt))]
        cv.append((fit.rms(A0, fit.p_pool, ms), fit.rms(A0, p, ms)))
    return dict(best=best, boot=np.array(boot), grid_values=v, cv=np.array(cv),
                rms_pool=fit.rms(A0, fit.p_pool, m_all), rms_best=fit.rms(A0, best, m_all), A=A0)


# ---------------------------------------------------------------- main
def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--run", required=True)
    p.add_argument("--results", default=RESULTS)
    p.add_argument("--allow-missing", action="store_true", help="fit without frames whose shifts are not done (tests)")
    args = p.parse_args()
    rng = np.random.default_rng(0)
    stamp = f"{date.today():%Y%m%d}"

    frames, H, N, resname = load_pool(args.run, args.allow_missing)
    exp, w = load_exp()
    for s in SYSTEMS:
        bad = (exp[s]["Amino Acid"].str.upper() != resname[s]).sum()
        assert bad == 0, f"{s}: {bad} residue names differ between experiment and prediction"

    # check the experimental weighted distance against the sheet (Ile weights at 20)
    wt_m = w.reindex(resname["M20I"])
    dH, dN = (exp["M20I"].H - exp["WT"].H).to_numpy(), (exp["M20I"].N - exp["WT"].N).to_numpy()
    d_exp = pd.Series(np.sqrt((wt_m.w_H.to_numpy() * dH) ** 2 + (wt_m.w_N.to_numpy() * dN) ** 2), index=exp["WT"].index)
    sheet = pd.read_excel(EXP_XLSX, sheet_name="weighted_cs_distance").set_index("Index").weighted_distance
    print(f"experimental weighted distance vs sheet: max |difference| {(d_exp - sheet.reindex(d_exp.index)).abs().max():.2e}")

    fits, obs = {}, {}
    for system in SYSTEMS:    # absolute fits
        e = exp[system]
        ww = w.reindex(resname[system])
        ok = (e.H.notna() & e.N.notna() & H.loc[frames.system == system].mean().notna()).to_numpy()
        res = e.index.to_numpy()[ok]
        wH, wN = ww.w_H.to_numpy()[ok], ww.w_N.to_numpy()[ok]
        X = np.hstack([H[res].to_numpy() * wH, N[res].to_numpy() * wN])
        target = np.concatenate([e.H.to_numpy()[ok] * wH, e.N.to_numpy()[ok] * wN])
        fits[f"{system} abs"] = Fit(f"{system} abs", system, frames, X, target)
        obs[f"{system} abs"] = (res, wH, wN)
    # csp fit: M20I state means minus the WT pool, against experimental M20I - WT
    ok = (np.isfinite(dH) & np.isfinite(dN) & H.mean().notna().to_numpy())
    res = exp["WT"].index.to_numpy()[ok]
    wH, wN = wt_m.w_H.to_numpy()[ok], wt_m.w_N.to_numpy()[ok]
    X = np.hstack([H[res].to_numpy() * wH, N[res].to_numpy() * wN])
    wt = frames[frames.system == "WT"]
    wt_units = [(len(ix), X[ix].sum(0)) for ix in wt.groupby("unit").groups.values()]
    fits["M20I csp"] = Fit("M20I csp", "M20I", frames, X, np.concatenate([dH[ok] * wH, dN[ok] * wN]), ref=wt_units)
    obs["M20I csp"] = (res, wH, wN)

    os.makedirs(args.results, exist_ok=True)
    rows, out = [], {}
    for name, fit in fits.items():
        r = run_fit(fit, len(obs[name][0]), rng)
        out[name] = r
        lo68, hi68 = np.percentile(r["boot"], [16, 84], axis=0)
        lo95, hi95 = np.percentile(r["boot"], [2.5, 97.5], axis=0)
        cv = r["cv"]
        print(f"\n== {name}: {len(obs[name][0])} residues, states {fit.states}, "
              f"RMS weighted distance pool {r['rms_pool']:.4f} -> fit {r['rms_best']:.4f} ppm")
        print(f"   cross-validation (held-out half): pool {cv[:, 0].mean():.4f}, fit {cv[:, 1].mean():.4f} ppm; "
              f"fit better in {(cv[:, 1] < cv[:, 0]).mean():.0%} of {N_CV} splits")
        for i, s in enumerate(fit.states):
            print(f"   {s:12s} pool {fit.p_pool[i]:.3f}   fit {r['best'][i]:.2f}  "
                  f"(68% {lo68[i]:.2f}-{hi68[i]:.2f}, 95% {lo95[i]:.2f}-{hi95[i]:.2f})")
            rows.append(dict(fit=name, system=fit.system, state=s, n_frames=int((frames[frames.system == fit.system].state == s).sum()),
                             p_pool=fit.p_pool[i], p_fit=r["best"][i], p_boot_median=np.median(r["boot"][:, i]),
                             p_boot_16=lo68[i], p_boot_84=hi68[i], p_boot_2_5=lo95[i], p_boot_97_5=hi95[i],
                             rms_pool=r["rms_pool"], rms_fit=r["rms_best"], cv_rms_pool=cv[:, 0].mean(),
                             cv_rms_fit=cv[:, 1].mean(), cv_frac_improved=(cv[:, 1] < cv[:, 0]).mean()))
        np.savez(f"{args.results}/ensemble_fit_{name.replace(' ', '_')}_{stamp}.npz", states=fit.states,
                 grid=fit.grid, values=r["grid_values"], best=r["best"], boot=r["boot"], p_pool=fit.p_pool, cv=cv)
    pd.DataFrame(rows).to_csv(f"{args.results}/ensemble_fit_populations_{stamp}.csv", index=False)

    # predicted shifts per residue: pool and fitted ensembles (unweighted shifts, ppm)
    def state_means(system, Y):
        sub = frames[frames.system == system]
        return {s: Y.loc[sub.index[sub.state == s]].mean() for s in fits[f"{system} abs"].states}
    pred = pd.DataFrame({"residue": exp["WT"].index})
    for system in SYSTEMS:
        sub = frames[frames.system == system]
        pred[f"{system}_resname"] = resname[system].to_numpy()
        pred[f"{system}_H_exp"], pred[f"{system}_N_exp"] = exp[system].H.to_numpy(), exp[system].N.to_numpy()
        pred[f"{system}_H_pool"], pred[f"{system}_N_pool"] = H.loc[sub.index].mean().to_numpy(), N.loc[sub.index].mean().to_numpy()
        mH, mN = state_means(system, H), state_means(system, N)
        for name in [f"{system} abs"] + (["M20I csp"] if system == "M20I" else []):
            p_fit = dict(zip(fits[name].states, out[name]["best"]))
            tag = name.split()[1]
            pred[f"{system}_H_fit_{tag}"] = sum(p_fit[s] * mH[s] for s in p_fit).to_numpy()
            pred[f"{system}_N_fit_{tag}"] = sum(p_fit[s] * mN[s] for s in p_fit).to_numpy()
    pred.to_csv(f"{args.results}/ensemble_fit_predicted_shifts_{stamp}.csv", index=False)

    # direction check: do predicted M20I - WT changes point the same way as the experimental ones? (signed r,
    # and sign agreement of 15N on the 25 largest experimental changes), by residue region; residue 20 left out
    mH_m, mN_m = state_means("M20I", H), state_means("M20I", N)
    comps = {"MD pools": (pred.M20I_H_pool, pred.M20I_N_pool, pred.WT_H_pool, pred.WT_N_pool),
             "M20I fit to differences, WT pool": (pred.M20I_H_fit_csp, pred.M20I_N_fit_csp, pred.WT_H_pool, pred.WT_N_pool),
             "fits to absolute shifts": (pred.M20I_H_fit_abs, pred.M20I_N_fit_abs, pred.WT_H_fit_abs, pred.WT_N_fit_abs)}
    comps.update({f"M20I {s} only, WT pool": (mH_m[s].to_numpy(), mN_m[s].to_numpy(), pred.WT_H_pool, pred.WT_N_pool)
                  for s in mH_m})
    r = pred.residue.to_numpy()
    in_m20 = (r >= 9) & (r <= 24)
    in_fg_gh = ((r >= 116) & (r <= 132)) | ((r >= 142) & (r <= 150))
    regions = {"all residues": np.ones(len(r), bool), "M20 loop 9-24": in_m20, "outside 9-24": ~in_m20,
               "F-G and G-H loops": in_fg_gh}
    eH, eN = (pred.M20I_H_exp - pred.WT_H_exp).to_numpy(), (pred.M20I_N_exp - pred.WT_N_exp).to_numpy()
    big = np.zeros(len(r), bool)
    big[np.argsort(-np.nan_to_num(np.abs(eN) * (r != 20)))[:25]] = True
    drows = []
    for comp, (mh, mn, wh, wn) in comps.items():
        pH, pN = np.asarray(mh) - np.asarray(wh), np.asarray(mn) - np.asarray(wn)
        for reg, mask in regions.items():
            k = mask & (r != 20) & np.isfinite(eH) & np.isfinite(eN) & np.isfinite(pH) & np.isfinite(pN)
            drows.append(dict(comparison=comp, region=reg, n=int(k.sum()),
                              r_H=np.corrcoef(eH[k], pH[k])[0, 1], r_N=np.corrcoef(eN[k], pN[k])[0, 1],
                              N_sign_agree_top25=np.mean(np.sign(eN[k & big]) == np.sign(pN[k & big])) if (k & big).any() else np.nan))
    dcheck = pd.DataFrame(drows)
    dcheck.to_csv(f"{args.results}/ensemble_fit_direction_check_{stamp}.csv", index=False)
    print("\n== direction check (signed r of predicted vs experimental M20I - WT, residue 20 left out)")
    print(dcheck.pivot(index="comparison", columns="region", values="r_N").round(2).to_string())

    # the optimized ensembles as frame weights (all frames of a state share the state's population equally)
    fw = frames[["system", "replica", "frame", "time_ns", "state", "pdb"]].copy()
    for col, names in [("w_pool", None), ("w_fit_abs", "abs"), ("w_fit_csp", "csp")]:
        wcol = np.zeros(len(fw))
        for system in SYSTEMS:
            sub = fw.system == system
            n_state = fw[sub].state.value_counts()
            key = f"{system} {names}"
            if names and key in fits:
                p_s = dict(zip(fits[key].states, out[key]["best"]))
            else:    # no fit of this kind for this system (WT in the csp fit is held at its pool)
                p_s = (n_state / sub.sum()).to_dict()
            wcol[sub] = [p_s.get(s, 0) / n_state[s] for s in fw.state[sub]]
        fw[col] = wcol
    fw.to_csv(f"{args.results}/ensemble_fit_frame_weights_{stamp}.csv", index=False)
    print(f"\nwrote ensemble_fit_* ({stamp}) to {args.results}")


if __name__ == "__main__":
    main()
