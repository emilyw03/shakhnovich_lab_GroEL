"""Prepare the Monte Carlo loop candidates (raw/candidates: 1000 WT + 1000 M20I) for UCBShift-X.

The MC models are protein-only, heavy-atom-only, 159 residues of chain A - the same shape as the crystal inputs,
so they get the same treatment as scripts/ucbshift/prep_crystals.py: missing heavy atoms (the C-terminal OXT, and
anything else the MC model left out) built with PDBFixer, then all hydrogens added with `reduce -build`. Not
PDBFixer/OpenMM hydrogens: those come out ~1.18 A from N and ~25 deg out of the peptide plane, which UCBShift-X
turns into ~0.1 ppm of noise in N per residue (measured on the crystals, 2026-12-15).

Each model also gets its Met20-loop position state by the section-5 method (the helpers in prep_frames.py), so the
MC structures sit on the same closed / intermediate / occluded / open scale as the MD frames and the crystals.
Unlike the MD, the states are NOT smoothed over 10 ns: these are independent MC samples, not a time series.

frames.csv carries that state beside the MC pipeline's own `met20_state` label and the ligand-site occupancy
columns, so a prediction can later be restricted to, say, models that leave the NADPH and TMP sites open.

Run with the openMM env (has mdtraj, pdbfixer):
  python scripts/ucbshift/prep_candidates.py --out ~/scratch/GroEL/runs/<run>
  python scripts/ucbshift/prep_candidates.py --out <run> --limit 5      # a quick check
"""
import argparse
import os
import subprocess
import sys
import time
from glob import glob

import mdtraj as md
import numpy as np
import pandas as pd
from openmm.app import PDBFile
from pdbfixer import PDBFixer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from prep_crystals import REDUCE  # noqa: E402
from prep_frames import STATE_NAMES, ca_coords, loop_position, position_state, tip_in_closed_frame  # noqa: E402

CAND = "/n/home00/ewang03/lab/GroEL/raw/candidates"
VARIANTS = {"wt": "WT", "m20i": "M20I"}
# MC metadata worth carrying into frames.csv (the rest stays in the source CSVs, keyed by `model`)
KEEP_CAND = ["met20_state", "start", "temp", "set", "run", "seed", "E", "cluster_size", "cluster_rmsd_spread",
             "core_rmsd", "rmsd_Met20", "rmsd_FG", "rmsd_GH",
             "met20_vs_1RX2", "met20_vs_1RX6", "met20_vs_1RA1", "d_latch", "d_occl"]
KEEP_OCC = ["any_blocked", "TMP_blocked", "NADPH_nic_blocked", "NADPH_nribose_blocked", "NADPH_PPi_blocked",
            "NADPH_ade_blocked", "min_dist_any", "intruders"]


def build_one(frame, heavy_path, out_path):
    '''one MC model -> a PDB with hydrogens. Returns the heavy atoms PDBFixer had to add.'''
    frame.save_pdb(heavy_path)
    fixer = PDBFixer(filename=heavy_path)
    fixer.findMissingResidues()
    fixer.missingResidues = {}              # keep 1-159 exactly as the MC model has them
    fixer.findNonstandardResidues()
    assert not fixer.nonstandardResidues, fixer.nonstandardResidues
    fixer.findMissingAtoms()
    added = sorted({a.name for atoms in fixer.missingAtoms.values() for a in atoms}
                   | {a for atoms in fixer.missingTerminals.values() for a in atoms})
    fixer.addMissingAtoms()
    with open(heavy_path, "w") as fh:
        PDBFile.writeFile(fixer.topology, fixer.positions, fh, keepIds=True)
    # reduce exits non-zero whenever it changed something, so check the output instead of the exit code
    with open(out_path, "w") as fh:
        subprocess.run([REDUCE, "-build", "-Quiet", heavy_path], stdout=fh, stderr=subprocess.DEVNULL, check=False)
    n_h = sum(1 for line in open(out_path) if line.startswith("ATOM") and line[76:78].strip() == "H")
    assert n_h > 1000, f"reduce added only {n_h} hydrogens to {heavy_path}"
    return added, n_h


def combine(out):
    '''stitch the per-task row files of an array run into one frames.csv, checking every PDB is there'''
    parts = sorted(glob(f"{out}/rows/part_*.csv"))
    if not parts:
        sys.exit(f"no {out}/rows/part_*.csv to combine")
    frames = pd.concat([pd.read_csv(p) for p in parts], ignore_index=True)
    frames = frames.sort_values(["system", "frame"]).drop_duplicates(["pdb"])
    missing = [p for p in frames.pdb if not os.path.exists(p)]
    if missing:
        sys.exit(f"{len(missing)} PDBs in the row files are not on disk, first: {missing[0]}")
    n_pdb = len(glob(f"{out}/pdbs/*.pdb"))
    if n_pdb != len(frames):
        print(f"WARNING: {n_pdb} PDBs on disk but {len(frames)} rows - a task may not have finished")
    frames.to_csv(f"{out}/frames.csv", index=False)
    print(f"combined {len(parts)} parts into {out}/frames.csv ({len(frames)} models)")
    print(frames.groupby(["system", "state"]).size().to_string())
    print("\nMC label vs section-5 state:")
    print(pd.crosstab([frames.system, frames.mc_met20_state], frames.state).to_string())


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", required=True, help="run folder: writes pdbs/, heavy/ and frames.csv")
    p.add_argument("--variants", nargs="+", default=list(VARIANTS), choices=list(VARIANTS))
    p.add_argument("--limit", type=int, default=None, help="only the first N models of each variant (a check)")
    p.add_argument("--keep-heavy", action="store_true", help="keep heavy/ (about 100 KB per model)")
    p.add_argument("--task", type=int, default=int(os.environ.get("SLURM_ARRAY_TASK_ID", 0)))
    p.add_argument("--ntasks", type=int, default=int(os.environ.get("SLURM_ARRAY_TASK_COUNT", 1)))
    p.add_argument("--combine", action="store_true",
                   help="stitch rows/part_*.csv into frames.csv and stop (run after an array finishes)")
    args = p.parse_args()
    if args.combine:
        return combine(args.out)
    for sub in ["pdbs", "heavy", "rows"]:
        os.makedirs(f"{args.out}/{sub}", exist_ok=True)

    rows, t0 = [], time.time()
    for tag in args.variants:
        system = VARIANTS[tag]
        traj = md.load(f"{CAND}/{tag}/candidates.xtc", top=f"{CAND}/{tag}/topology.pdb")
        cand = pd.read_csv(f"{CAND}/{tag}/candidates.csv")
        occ = pd.read_csv(f"{CAND}/{tag}/ligand_site_occupancy.csv")
        assert len(traj) == len(cand) == len(occ), (len(traj), len(cand), len(occ))
        assert np.allclose(traj.time, cand.step.values), "xtc frame order does not match candidates.csv"
        # prefix every carried column: the MC CSV has its own `set`, `run` and `state`-like columns, and frames.csv
        # needs `set` to stay the UCBShift set name that run_ucbshift_x.py filters on
        meta = cand[["model"] + KEEP_CAND].merge(occ[["model"] + KEEP_OCC], on="model", validate="1:1")
        meta = meta.rename(columns={c: f"mc_{c}" for c in meta.columns if c != "model"})

        # loop state for every model at once, unsmoothed (independent samples, not a trajectory)
        a, b, resid = loop_position(tip_in_closed_frame(ca_coords(traj)))
        pos = [position_state(*v) for v in zip(a, b, resid)]

        idx = range(len(traj))[: args.limit][args.task::args.ntasks]
        print(f"{system}: {len(traj)} models, this task builds {len(idx)}", flush=True)
        t_var = time.time()      # this variant's start: `n` below counts within the variant
        for n, i in enumerate(idx, 1):
            model = int(cand.model.iloc[i])
            name = f"{tag}_mc{model:04d}"
            out_pdb = f"{args.out}/pdbs/{name}.pdb"
            heavy = f"{args.out}/heavy/{name}_heavy.pdb"
            if not os.path.exists(out_pdb):
                added, n_h = build_one(traj[i], heavy, out_pdb)
            else:
                added, n_h = ["(kept)"], sum(1 for ln in open(out_pdb)
                                             if ln.startswith("ATOM") and ln[76:78].strip() == "H")
            if not args.keep_heavy and os.path.exists(heavy):
                os.remove(heavy)
            rows.append(dict(set="candidate", group=f"mc_{tag}", system=system, replica="", frame=model,
                             time_ns=0.0, state=STATE_NAMES[pos[i]], position_state=pos[i],
                             a=float(a[i]), b=float(b[i]), residual=float(resid[i]), n_hydrogens=n_h,
                             added_heavy=" ".join(added), pdb=os.path.abspath(out_pdb),
                             **meta.iloc[i].drop("model").to_dict()))
            if n % 100 == 0 or n == len(idx):
                print(f"  [{n}/{len(idx)}] {name}, {(time.time() - t_var) / n:.2f} s per model", flush=True)

    frames = pd.DataFrame(rows)
    # under an array, each task writes its own rows; combine_rows() below stitches them into frames.csv
    part = f"{args.out}/rows/part_{args.task:03d}.csv" if args.ntasks > 1 else f"{args.out}/frames.csv"
    frames.to_csv(part, index=False)
    print(f"\nwrote {len(frames)} rows to {part} in {time.time() - t0:.0f} s")

    print(frames.groupby(["system", "state"]).size().to_string())
    print("\nMC label vs section-5 state:")
    print(pd.crosstab([frames.system, frames.mc_met20_state], frames.state).to_string())
    bad = frames[frames.n_hydrogens < 1100]
    if len(bad):
        print(f"\nWARNING: {len(bad)} models got unusually few hydrogens:\n{bad[['pdb', 'n_hydrogens']].to_string()}")


if __name__ == "__main__":
    main()
