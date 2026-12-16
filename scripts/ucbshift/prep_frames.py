"""Pick MD frames for UCBShift chemical-shift prediction (CHARMM TMP+ runs, WT vs M20I) and write them as PDBs.

1. Met20-loop position state of every frame of every replica, computed the same way as section 5 of
   notebooks/md_analysis_charmm_tmp_plus.ipynb: tip C-alphas (16-23), after aligning the core onto 1RX3, projected
   onto closed->open (a) and closed->occluded (b), smoothed over 10 ns, then
   displaced (= "open") if residual > 4 A, else open-like (= "intermediate") / occluded-like (= "occluded") if a or
   b >= 0.5, else closed. The `state` column uses the new names, `position_state` the notebook's.
   The populations are checked against the CSV the notebook saved.
2. Pilot frames: the frame closest to its group's mean loop-tip position, for M20I rep 05 closed, M20I rep 05 open
   (displaced) and WT closed (WT reps 01, 03, 04, 05). Frames after EQUIL_NS only.
3. Ensemble frames: every --stride ns after EQUIL_NS, all five WT and all five M20I reps.

Writes protein-only PDBs plus frames.csv (one row per PDB: system, replica, frame, time, loop state) to --out, and the
per-frame loop states of all frames to the results folder.

Run with the openMM env (has mdtraj):  python scripts/ucbshift/prep_frames.py --out ~/scratch/GroEL/runs/<run>
"""
import argparse
import os
from datetime import date

import mdtraj as md
import numpy as np
import pandas as pd

RESULTS = "/n/home00/ewang03/lab/GroEL/results/1us_charmm_tmp_plus_2026-11-22"
REFDIR = "/n/home00/ewang03/lab/GroEL/raw/m20_loop_refs"
POPS_CHECK = f"{RESULTS}/m20_loop_position_populations_20261214.csv"   # saved by the notebook, section 5

# Section 5 parameters (same values as the notebook)
REF_GROUPS = {"closed": ["1rx3"], "open": ["1ra1", "1ra2", "1ra9"],
              "occluded": ["1rx5", "1rx7", "1rx4", "1rc4", "1rx6"]}
CORE_EXCLUDE = [(9, 24), (64, 72), (116, 132), (142, 150)]
TIP = list(range(16, 24))
SMOOTH_NS = 10
STATE_CUT = 0.5
RES_CUT = 4.0
POS_STATES = ["closed", "open-like", "occluded-like", "displaced"]
STATE_NAMES = {"closed": "closed", "open-like": "intermediate", "occluded-like": "occluded", "displaced": "open"}   # names used since 2026-12-14

EQUIL_NS = 100
WT_REPS = ["01", "03", "04", "05"]                  # pilot frames and the original CSP comparison
ENSEMBLE_WT_REPS = ["01", "02", "03", "04", "05"]   # ensemble frames: rep 02 added 2026-12-15 for ensemble fitting
M20I_REPS = ["01", "02", "03", "04", "05"]


def ca_coords(traj):
    '''resSeq -> C-alpha coordinates in Angstrom, shape (n_frames, 3); protein, first chain'''
    return {a.residue.resSeq: traj.xyz[:, a.index] * 10 for a in traj.topology.atoms
            if a.name == "CA" and a.residue.is_protein and a.residue.chain.index == 0}


def fit_onto(X, Q):
    '''best rotation + translation of every frame of X (n, m, 3) onto Q (m, 3); returns a function that applies it'''
    xc, qc = X.mean(1, keepdims=True), Q.mean(0)
    U, S, Vt = np.linalg.svd(np.einsum("nmi,mj->nij", X - xc, Q - qc))
    d = np.sign(np.linalg.det(U @ Vt))
    D = np.ones((len(d), 3))
    D[:, 2] = d
    R = U @ (D[:, :, None] * Vt)
    return lambda Y: np.einsum("nki,nij->nkj", Y - xc, R) + qc


closed_ca = {r: v[0] for r, v in ca_coords(md.load(f"{REFDIR}/1rx3.pdb")).items()}
CORE = [r for r in closed_ca if not any(lo <= r <= hi for lo, hi in CORE_EXCLUDE)]


def tip_in_closed_frame(ca):
    '''loop-tip C-alphas (n, 8, 3) after aligning the core onto 1RX3'''
    core = [r for r in CORE if r in ca]
    fit = fit_onto(np.stack([ca[r] for r in core], 1), np.array([closed_ca[r] for r in core]))
    return fit(np.stack([ca[r] for r in TIP], 1))


ref_tip = {g: np.mean([tip_in_closed_frame(ca_coords(md.load(f"{REFDIR}/{p}.pdb")))[0] for p in ids], 0)
           for g, ids in REF_GROUPS.items()}
BASIS = np.stack([(ref_tip["open"] - ref_tip["closed"]).ravel(),
                  (ref_tip["occluded"] - ref_tip["closed"]).ravel()], 1)


def loop_position(tip):
    '''per frame: a (toward open), b (toward occluded), residual (Angstrom, rms over the tip C-alphas)'''
    x = (tip - ref_tip["closed"]).reshape(-1, BASIS.shape[0])
    ab = np.linalg.lstsq(BASIS, x.T, rcond=None)[0].T
    residual = np.linalg.norm(x - ab @ BASIS.T, axis=1) / np.sqrt(len(TIP))
    return ab[:, 0], ab[:, 1], residual


def position_state(a, b, residual):
    if residual > RES_CUT:
        return "displaced"
    if max(a, b) >= STATE_CUT:
        return "open-like" if a >= b else "occluded-like"
    return "closed"


def replicas():
    for system, tag, reps in [("WT", "wt", ["01", "02", "03", "04", "05"]), ("M20I", "m20i", M20I_REPS)]:
        for rep in reps:
            yield system, tag, rep, f"{RESULTS}/{tag}/{tag}_nadph_tmp_dry.pdb", f"{RESULTS}/{tag}/{tag}_sparse_dry_{rep}.xtc"


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--out", required=True, help="run folder for the PDBs and frames.csv (scratch)")
    p.add_argument("--stride", type=int, default=5, help="ensemble: one frame every this many ns (default 5)")
    args = p.parse_args()
    pdb_dir = os.path.join(args.out, "pdbs")
    os.makedirs(pdb_dir, exist_ok=True)

    # ---- 1. per-frame loop states ----
    trajs, tips, rows = {}, {}, []
    for system, tag, rep, pdb, xtc in replicas():
        top = md.load_topology(pdb)
        traj = md.load(xtc, top=top, atom_indices=top.select("protein"))
        tip = tip_in_closed_frame(ca_coords(traj))
        a, b, res = loop_position(tip)
        window = max(1, round(SMOOTH_NS * 1000 / (traj.time[1] - traj.time[0])))
        smooth = lambda v: pd.Series(v).rolling(window, center=True, min_periods=1).mean().to_numpy()
        a_s, b_s, res_s = smooth(a), smooth(b), smooth(res)
        state = [position_state(*v) for v in zip(a_s, b_s, res_s)]
        trajs[(system, rep)], tips[(system, rep)] = traj, tip
        rows.append(pd.DataFrame({"system": system, "replica": rep, "frame": np.arange(traj.n_frames),
                                  "time_ns": traj.time / 1000, "a": a, "b": b, "residual": res,
                                  "a_smooth": a_s, "b_smooth": b_s, "residual_smooth": res_s,
                                  "position_state": state, "state": [STATE_NAMES[s] for s in state]}))
    states = pd.concat(rows, ignore_index=True)
    os.makedirs(f"{RESULTS}/ucbshift", exist_ok=True)
    states.to_csv(f"{RESULTS}/ucbshift/m20_loop_position_state_per_frame_{date.today():%Y%m%d}.csv", index=False)

    # check against the populations the notebook saved
    pops = states.groupby(["system", "replica"]).position_state.value_counts(normalize=True).unstack(fill_value=0)
    saved = pd.read_csv(POPS_CHECK, dtype={"replica": str})
    saved = saved[saved.frames == "all frames"].set_index(["system", "replica"])
    diff = (pops.reindex(columns=POS_STATES, fill_value=0) - saved[POS_STATES]).abs().max().max()
    print(f"populations vs {os.path.basename(POPS_CHECK)}: largest difference {diff:.4f}")
    print(pops.reindex(columns=POS_STATES, fill_value=0).round(3).to_string())

    # ---- 2. pilot frames: closest to the group's mean tip position ----
    after = states.time_ns >= EQUIL_NS
    pilot_groups = {"M20I_05_closed": (states.system == "M20I") & (states.replica == "05") & (states.state == "closed"),
                    "M20I_05_open": (states.system == "M20I") & (states.replica == "05") & (states.state == "open"),
                    "WT_closed": (states.system == "WT") & states.replica.isin(WT_REPS) & (states.state == "closed")}
    picks = []
    for group, mask in pilot_groups.items():
        sub = states[mask & after]
        X = np.stack([tips[(s, r)][f] for s, r, f in zip(sub.system, sub.replica, sub.frame)])
        rms = np.sqrt(((X - X.mean(0)) ** 2).sum(2).mean(1))
        best = sub.iloc[int(np.argmin(rms))]
        print(f"pilot {group}: {len(sub)} frames, picked {best.system} rep {best.replica} frame {best.frame} "
              f"({best.time_ns:.0f} ns), tip {rms.min():.2f} A from the group mean")
        picks.append(dict(best, set="pilot", group=group))

    # ---- 3. ensemble frames ----
    ens = states[after & (states.frame % args.stride == 0)
                 & (((states.system == "WT") & states.replica.isin(ENSEMBLE_WT_REPS))
                    | ((states.system == "M20I") & states.replica.isin(M20I_REPS)))]
    frames = pd.concat([pd.DataFrame(picks), ens.assign(set="ensemble", group="")], ignore_index=True)
    frames = frames.drop_duplicates(["system", "replica", "frame", "set"])

    # ---- write protein-only PDBs (mdtraj standard names: H, HIS, ILE CD1) ----
    names = []
    for (system, rep, frame) in frames[["system", "replica", "frame"]].itertuples(index=False):
        name = f"{system.lower()}_{rep}_f{int(frame):04d}.pdb"
        path = os.path.join(pdb_dir, name)
        if not os.path.exists(path):
            trajs[(system, rep)][int(frame)].save_pdb(path)
        names.append(path)
    frames["pdb"] = names
    cols = ["set", "group", "system", "replica", "frame", "time_ns", "state", "position_state", "a", "b", "residual", "pdb"]
    frames[cols].to_csv(os.path.join(args.out, "frames.csv"), index=False)
    print(f"\n{len(frames)} frames written to {pdb_dir}")
    print(frames[frames.set == "ensemble"].groupby(["system", "state"]).size().to_string())


if __name__ == "__main__":
    main()
