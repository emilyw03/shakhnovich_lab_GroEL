"""Does adding the Monte Carlo loop candidates to the MD pool bring the predicted shifts closer to experiment?

Pools
  MD  every ensemble frame of the UCBShift run on the CHARMM TMP+ trajectories (one frame per 5 ns after 100 ns).
  MC  the Monte Carlo loop candidates, keeping only models that leave the ligand sites open
      (ligand_site_occupancy.csv any_blocked == False): a model whose loop sits where NADPH or TMP binds cannot be
      part of the ternary complex the experiment measures.

Components of the ensemble are (source, Met20-loop state) pairs, so the fit may prefer an MC closed loop over an MD
closed loop; populations are reported both per state and per source. Frames inside a component are weighted equally.

Objective, as in fit_ensemble.py: the RMS weighted distance between predicted and experimental M20I - WT peak
movements,  D^2(p) = mean_r [ (w_H,r * (dH_pred - dH_exp))^2 + (w_N,r * (dN_pred - dN_exp))^2 ],  with the Ref. 43
residue-type weights. M20I populations are fitted; WT is held at its unweighted pool, as before, so the three fits
differ only in which conformers M20I may draw on. D^2 is convex in p (a Gram matrix), so the constrained minimum
over the simplex is unique and SLSQP finds it; the grid search of fit_ensemble.py cannot be used with this many
components.

Uncertainty: bootstrap over residues, with frames resampled in blocks within each component (MD: replica x 100 ns,
MC: Monte Carlo run).

Run with the openMM env:  python scripts/ucbshift/fit_mc_ensemble.py
"""
import argparse
import os
import sys
from datetime import date

import numpy as np
import pandas as pd
from scipy.optimize import minimize

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fit_ensemble import load_exp, quad  # noqa: E402

RUNS = "/n/home00/ewang03/scratch/GroEL/runs"
MD_RUN = f"{RUNS}/2026-12-15_ucbshift"
MC_RUN = f"{RUNS}/2026-12-17_ucbshift_candidates"
RESULTS = "/n/home00/ewang03/lab/GroEL/results/1us_charmm_tmp_plus_2026-11-22/ucbshift"
STATES = ["closed", "intermediate", "open", "occluded"]
SYSTEMS = ["WT", "M20I"]
BLOCK_NS = 100
N_BOOT = 500


# ---------------------------------------------------------------- pools
def load_run(run, source):
    '''frames (with `source` and a bootstrap `unit`), and the H / N shift tables, one row per frame'''
    frames = pd.read_csv(f"{run}/frames.csv", dtype={"replica": str})
    if source == "MD":
        frames = frames[frames["set"] == "ensemble"].copy()
        frames["unit"] = "MD_" + frames.replica + "_" + (frames.time_ns // BLOCK_NS).astype(int).astype(str)
    else:
        n_all = len(frames)
        frames = frames[~frames.mc_any_blocked].copy()       # loop out of the NADPH and TMP sites
        frames["unit"] = "MC_" + frames.mc_run
        print(f"MC: kept {len(frames)} of {n_all} models with every ligand site clear")
    frames["source"] = source
    frames = frames.reset_index(drop=True)

    H, N, resname = [], [], {}
    for pdb, system in zip(frames.pdb, frames.system):
        d = pd.read_csv(f"{run}/shifts/" + os.path.basename(pdb).replace(".pdb", ".csv")).set_index("RESNUM")
        H.append(d.H_X)
        N.append(d.N_X)
        resname.setdefault(system, d.RESNAME)
    return frames, pd.DataFrame(H).reset_index(drop=True), pd.DataFrame(N).reset_index(drop=True), resname


def load_pools():
    md, H_md, N_md, rn = load_run(MD_RUN, "MD")
    mc, H_mc, N_mc, rn_mc = load_run(MC_RUN, "MC")
    for s in SYSTEMS:
        assert (rn[s].to_numpy() == rn_mc[s].to_numpy()).all(), f"{s}: MD and MC residue names differ"
    frames = pd.concat([md, mc], ignore_index=True)
    frames["component"] = frames.source + " " + frames.state
    H = pd.concat([H_md, H_mc], ignore_index=True)
    N = pd.concat([N_md, N_mc], ignore_index=True)
    return frames, H, N, rn


# ---------------------------------------------------------------- fitting
def solve_simplex(G, h, extra_starts=()):
    '''argmin over the simplex of p.G.p - 2 h.p (convex: G is a Gram matrix)'''
    k = len(h)
    f = lambda p: p @ G @ p - 2 * h @ p
    jac = lambda p: 2 * (G @ p - h)
    cons = [{"type": "eq", "fun": lambda p: p.sum() - 1, "jac": lambda p: np.ones(k)}]
    best = None
    for p0 in [np.full(k, 1 / k), *extra_starts]:
        r = minimize(f, p0, jac=jac, method="SLSQP", bounds=[(0, 1)] * k, constraints=cons,
                     options=dict(maxiter=500, ftol=1e-12))
        if best is None or r.fun < best.fun:
            best = r
    p = np.clip(best.x, 0, None)
    return p / p.sum()


class Fit:
    '''M20I component populations against the experimental M20I - WT movements, WT held at its pool'''

    def __init__(self, name, frames, X, target, sources):
        self.name, self.sources, self.target = name, sources, target
        sub = frames[(frames.system == "M20I") & frames.source.isin(sources)]
        self.components = [c for c in (f"{s} {st}" for s in sources for st in STATES)
                           if (sub.component == c).any()]
        self.p_pool = np.array([(sub.component == c).mean() for c in self.components])
        self.units = {c: [(len(ix), X[ix].sum(0)) for ix in sub[sub.component == c].groupby("unit").groups.values()]
                      for c in self.components}
        wt = frames[(frames.system == "WT") & frames.source.isin(sources)]
        self.ref = [(len(ix), X[ix].sum(0)) for ix in wt.groupby("unit").groups.values()]
        self.n_frames = {c: int((sub.component == c).sum()) for c in self.components}
        self.n_wt = len(wt)

    @staticmethod
    def _mean(units, rng=None):
        pick = range(len(units)) if rng is None else rng.integers(0, len(units), len(units))
        return sum(units[i][1] for i in pick) / sum(units[i][0] for i in pick)

    def A(self, rng=None):
        return np.stack([self._mean(self.units[c], rng) for c in self.components]) - self._mean(self.ref, rng)

    def D(self, A, p, m):
        G, h, c = quad(A, self.target, m)
        return float(np.sqrt(max(p @ G @ p - 2 * h @ p + c, 0)))

    def fit(self, A, m):
        G, h, _ = quad(A, self.target, m)
        return solve_simplex(G, h, extra_starts=[self.p_pool, *np.eye(len(h))])


def run_fit(fit, nres, rng):
    m = np.ones(2 * nres)
    A0 = fit.A()
    best = fit.fit(A0, m)
    boot = []
    for _ in range(N_BOOT):
        r = np.bincount(rng.integers(0, nres, nres), minlength=nres).astype(float)
        boot.append(fit.fit(fit.A(rng), np.concatenate([r, r])))
    return dict(best=best, boot=np.array(boot), A=A0,
                D_pool=fit.D(A0, fit.p_pool, m), D_fit=fit.D(A0, best, m))


# ---------------------------------------------------------------- main
def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--results", default=RESULTS)
    args = p.parse_args()
    rng = np.random.default_rng(0)
    stamp = f"{date.today():%Y%m%d}"
    os.makedirs(args.results, exist_ok=True)

    frames, H, N, resname = load_pools()
    print("\npool composition (frames):")
    print(pd.crosstab([frames.system, frames.source], frames.state).to_string())

    exp, w = load_exp()
    dH = (exp["M20I"].H - exp["WT"].H).to_numpy()
    dN = (exp["M20I"].N - exp["WT"].N).to_numpy()
    wt_m = w.reindex(resname["M20I"])                      # Ile weights at residue 20, as in the sheet
    ok = np.isfinite(dH) & np.isfinite(dN) & H.mean().notna().to_numpy()
    res = exp["WT"].index.to_numpy()[ok]
    wH, wN = wt_m.w_H.to_numpy()[ok], wt_m.w_N.to_numpy()[ok]
    X = np.hstack([H[res].to_numpy() * wH, N[res].to_numpy() * wN])
    target = np.concatenate([dH[ok] * wH, dN[ok] * wN])
    print(f"\n{len(res)} residues with an assignment in both systems")

    fits = {"MD only": ["MD"], "MC only": ["MC"], "MD + MC": ["MD", "MC"]}
    rows, out = [], {}
    for name, sources in fits.items():
        fit = Fit(name, frames, X, target, sources)
        r = run_fit(fit, len(res), rng)
        out[name] = (fit, r)
        lo, hi = np.percentile(r["boot"], [16, 84], axis=0)
        print(f"\n== {name}: {len(fit.components)} components, {fit.n_wt} WT frames in the reference pool")
        print(f"   RMS weighted distance D: pool {r['D_pool']:.4f} -> fit {r['D_fit']:.4f} ppm")
        for i, c in enumerate(fit.components):
            print(f"   {c:18s} n={fit.n_frames[c]:4d}  pool {fit.p_pool[i]:.3f}   fit {r['best'][i]:.3f} "
                  f"(68% {lo[i]:.3f}-{hi[i]:.3f})")
            rows.append(dict(fit=name, component=c, source=c.split()[0], state=c.split(maxsplit=1)[1],
                             n_frames=fit.n_frames[c], p_pool=fit.p_pool[i], p_fit=r["best"][i],
                             p_boot_16=lo[i], p_boot_84=hi[i], D_pool=r["D_pool"], D_fit=r["D_fit"]))
    pops = pd.DataFrame(rows)
    pops.to_csv(f"{args.results}/mc_fit_populations_{stamp}.csv", index=False)

    # per-residue predicted shifts for every ensemble (unweighted ppm), for the d_weighted profiles
    pred = pd.DataFrame({"residue": exp["WT"].index, "resname": resname["M20I"].to_numpy(),
                         "H_exp_diff": dH, "N_exp_diff": dN})
    for system in SYSTEMS:
        for src in ["MD", "MC"]:
            s = (frames.system == system) & (frames.source == src)
            pred[f"{system}_{src}_H_pool"] = H.loc[s[s].index].mean().to_numpy()
            pred[f"{system}_{src}_N_pool"] = N.loc[s[s].index].mean().to_numpy()
    for name, (fit, r) in out.items():
        tag = name.replace(" ", "").replace("+", "_")
        sub = frames[(frames.system == "M20I") & frames.source.isin(fit.sources)]
        wtsub = frames[(frames.system == "WT") & frames.source.isin(fit.sources)]
        p_c = dict(zip(fit.components, r["best"]))
        for Y, lab in [(H, "H"), (N, "N")]:
            means = {c: Y.loc[sub.index[sub.component == c]].mean() for c in fit.components}
            pred[f"M20I_{tag}_{lab}_fit"] = sum(p_c[c] * means[c] for c in p_c).to_numpy()
            pred[f"M20I_{tag}_{lab}_pool"] = Y.loc[sub.index].mean().to_numpy()
            pred[f"WT_{tag}_{lab}_pool"] = Y.loc[wtsub.index].mean().to_numpy()
    pred.to_csv(f"{args.results}/mc_fit_predicted_shifts_{stamp}.csv", index=False)
    print(f"\nwrote mc_fit_populations_{stamp}.csv and mc_fit_predicted_shifts_{stamp}.csv to {args.results}")


if __name__ == "__main__":
    main()
