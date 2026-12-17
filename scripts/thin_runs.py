'''
thin_runs.py
Date: Dec 16, 2026

Write a dry topology and a thinned, dry trajectory for finished production runs, so the long runs can be
analysed without reading the full-resolution trajectories.

This is section 2 of notebooks/md_analysis_charmm_tmp_plus.ipynb (read_run_info / run_pieces / log_steps /
thin_pieces / thin_run / latest_run_dir) as a script, so a run can be thinned in a batch job instead of in the
notebook. The functions are unchanged; keep them in step with the notebook.

Each job's newest folder is used (its last _requeueN if it was requeued). A run that was resumed from checkpoints
is stitched: each piece is cut just before the first step of the piece that resumed it, the same rule as
scripts/join_runs.py, and the kept frames sit on the same 1 ns grid as an unbroken run. Water and ions are dropped;
protein + NADPH (+ TMP, when present) are kept. A job whose thinned trajectory already exists is skipped.

Usage:
    python scripts/thin_runs.py <job id> [<job id> ...] [--tag no_tmp] [--copy-to <dir>]

    --tag         file tag of the run: with_ligands (default; NADPH + TMP) or no_tmp (NADPH only)
    --copy-to     also copy the dry PDB and the thinned trajectory into this results folder, as
                  <system>/<prefix>_<tag or nadph_tmp>_dry.pdb and <prefix>_<...>_sparse_dry_<NN>.xtc
                  (NN = the replica number at the end of the job name)
'''

import argparse
import os
import shutil
from glob import glob

import MDAnalysis as mda
import mdtraj as md
import numpy as np

RUNS = "/n/home00/ewang03/scratch/GroEL/runs"
STRIDE = 100   # keep every 100th frame: frames are saved every 10 ps, so one frame per 1 ns


def read_run_info(run_dir):
    with open(os.path.join(run_dir, "run_info.txt")) as f:
        return {k.strip(): v.strip() for k, v in (line.split(":", 1) for line in f if ":" in line)}


def run_pieces(run_dir):
    '''folders of a run and of the runs it resumed from (--checkpoint in run_info.txt), earliest first'''
    pieces = [run_dir]
    while "--checkpoint" in (script := read_run_info(pieces[0])["script"]):
        pieces.insert(0, os.path.dirname(script.split("--checkpoint")[1].split()[0]))
    return pieces


def log_steps(run_dir, prefix, tag="with_ligands"):
    '''MD step of every frame in a piece's xtc, from its _prod.csv (one row per frame; drops a partial last line)'''
    with open(os.path.join(run_dir, f"{prefix}_{tag}_prod.csv")) as f:
        n_cols = len(f.readline().split(","))
        return np.array([int(line.split(",")[0]) for line in f if len(line.split(",")) == n_cols])


def thin_pieces(pieces, prefix, solute, sparse_xtc, tag="with_ligands"):
    '''stitch a run that was resumed from checkpoints and keep every STRIDE-th frame, on the same 1 ns grid as an
    unbroken run (frames 0, 100, 200, ... = steps 5000, 505000, ...). Each piece is cut before the next piece's first step'''
    steps = [log_steps(d, prefix, tag) for d in pieces]
    report = steps[0][1] - steps[0][0]                     # steps between saved frames
    idx = solute.indices
    kept_steps = []
    with md.formats.XTCTrajectoryFile(sparse_xtc, "w") as out:
        for i, d in enumerate(pieces):
            cutoff = steps[i + 1][0] if i + 1 < len(pieces) else np.inf
            n_keep = int((steps[i] < cutoff).sum())        # frames of this piece that are used
            print(f"  {os.path.basename(d)}: steps {steps[i][0]}-{steps[i][n_keep - 1]} ({n_keep} frames)", flush=True)
            with md.formats.XTCTrajectoryFile(os.path.join(d, f"{prefix}_{tag}.xtc"), "r") as f:
                n_read = 0
                while n_read < n_keep:
                    xyz, _, _, box = f.read(n_frames=min(1000, n_keep - n_read))
                    if len(xyz) == 0:
                        raise ValueError(f"{d}: xtc has {n_read} frames, log needs {n_keep}")
                    s = steps[i][n_read:n_read + len(xyz)]
                    sel = (s - steps[0][0]) % (STRIDE * report) == 0
                    if box is None:                    # the resumed pieces were saved without a box: write a zero box
                        box = np.zeros((len(xyz), 3, 3), dtype=np.float32)   # (xtc's "no box"), mdtraj can't mix the two
                    if sel.any():
                        out.write(xyz[sel][:, idx], time=s[sel] * 0.002, step=s[sel], box=box[sel])   # 2 fs timestep
                        kept_steps.extend(s[sel])
                    n_read += len(xyz)
    gaps = set(np.diff(kept_steps))
    assert gaps == {STRIDE * report}, f"thinned frames are not evenly spaced: {gaps}"
    print(f"  {len(kept_steps)} frames, steps {kept_steps[0]}-{kept_steps[-1]}", flush=True)


def thin_run(run_dir, prefix, tag="with_ligands"):
    '''Step 1: write a dry topology and a thinned, dry trajectory. Skipped if the thinned trajectory already exists.
    tag: output file tag, "with_ligands" (<prefix>_with_ligands.xtc, start/dry PDBs <prefix>_nadph_tmp_*.pdb)
    or "no_tmp" for the NADPH-only runs (<prefix>_no_tmp.xtc, <prefix>_no_tmp_*.pdb)'''
    stem = "nadph_tmp" if tag == "with_ligands" else tag
    dry_pdb = os.path.join(run_dir, f"{prefix}_{stem}_dry.pdb")
    sparse_xtc = os.path.join(run_dir, f"{prefix}_{tag}_sparse.xtc")
    if not os.path.exists(sparse_xtc):
        u = mda.Universe(os.path.join(run_dir, f"{prefix}_{stem}_start.pdb"),
                         os.path.join(run_dir, f"{prefix}_{tag}.xtc"))
        solute = u.select_atoms("protein or resname TMP NDP")   # protein + TMP + NADPH; drops water and ions
        solute.write(dry_pdb)
        tmp = sparse_xtc[:-4] + ".part.xtc"    # renamed when complete, so an interrupted run is redone next time
        pieces = run_pieces(run_dir)
        if len(pieces) == 1:
            with mda.Writer(tmp, solute.n_atoms) as W:
                for ts in u.trajectory[::STRIDE]:
                    W.write(solute)
        else:                                  # resumed from checkpoints: stitch the pieces
            thin_pieces(pieces, prefix, solute, tmp, tag)
        os.replace(tmp, sparse_xtc)
    return dry_pdb, sparse_xtc


def latest_run_dir(job):
    '''a job's newest folder: the original one, or its last _requeueN folder if it was requeued (None if it hasn't started)'''
    dirs = glob(f"{RUNS}/*_{job}") + glob(f"{RUNS}/*_{job}_requeue*")
    if not dirs:
        return None
    return max(dirs, key=lambda d: int(d.rsplit("_requeue", 1)[1]) if "_requeue" in d else 0)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("jobs", type=int, nargs="+", help="Slurm job ids of the production runs")
    p.add_argument("--tag", default="with_ligands", choices=["with_ligands", "no_tmp"])
    p.add_argument("--copy-to", default=None, help="results folder to copy the dry PDB and thinned trajectory into")
    args = p.parse_args()

    for job in args.jobs:
        run_dir = latest_run_dir(job)
        if run_dir is None:
            print(f"{job}: no run folder, skipped")
            continue
        info = read_run_info(run_dir)
        name = info["job_name"]                            # e.g. wt_charmm_no_tmp_1us_02
        if "finished" not in info:
            print(f"{job} {name}: not finished yet, skipped")
            continue
        prefix = name.split("_")[0]                        # wt or m20i
        done = os.path.exists(os.path.join(run_dir, f"{prefix}_{args.tag}_sparse.xtc"))
        pdb, xtc = thin_run(run_dir, prefix, tag=args.tag)
        traj = md.load(xtc, top=md.load_topology(pdb))
        print(f"{job} {name}: {'already thinned' if done else 'thinned'} ({os.path.basename(run_dir)}), "
              f"{traj.n_frames} frames, {traj.time[-1] / 1000:.0f} ns, {traj.n_atoms} atoms", flush=True)

        if args.copy_to:
            stem = "nadph_tmp" if args.tag == "with_ligands" else args.tag
            dest = os.path.join(args.copy_to, prefix)
            os.makedirs(dest, exist_ok=True)
            out_pdb = os.path.join(dest, os.path.basename(pdb))
            if not os.path.exists(out_pdb):
                shutil.copy2(pdb, out_pdb)
                print(f"  copied {out_pdb}")
            out_xtc = os.path.join(dest, f"{prefix}_{stem}_sparse_dry_{name.rsplit('_', 1)[1]}.xtc")
            shutil.copy2(xtc, out_xtc)
            print(f"  copied {out_xtc}")


if __name__ == "__main__":
    main()
