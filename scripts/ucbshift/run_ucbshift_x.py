"""Run UCBShift-X (the structure-based module, same as `CSpred.py -x`) on many PDB frames in one process.

Why not `CSpred.py -b`: its batch mode runs frames one after another (-w is ignored) and reloads every model from
disk for every frame (8 GB for -x). Here each model is read once per process, and only the atoms asked for are
predicted (default amide H and N, the atoms in the experimental weighted shift distance).

UCBShift-Y (transfer from the reference database) is left out on purpose: E. coli DHFR is in UCBShift's refDB, so
the default mode copies measured WT shifts onto every frame and hides differences between frames.

Frames come from the frames.csv written by prep_frames.py. Under a Slurm job array, each task takes every
N-th frame (N = array size). Frames whose output CSV already exists are skipped, so a rerun resumes.

Run with the ucbshift env:
  python scripts/ucbshift/run_ucbshift_x.py --frames <run>/frames.csv --out <run>/shifts [--set pilot]
"""
import argparse
import functools
import os
import shutil
import sys
import time

CSPRED = "/n/home00/ewang03/lab/CSpred"
sys.path.insert(0, CSPRED)

# Biopython runs DSSP by name from PATH. If it is missing, every residue gets "DSSP failed" and zero-filled features
# (or, when all fail, an empty feature table). Put this env's bin (dssp/mkdssp links) first, and stop if not found.
os.environ["PATH"] = os.path.dirname(sys.executable) + os.pathsep + os.environ.get("PATH", "")
if not shutil.which("dssp"):
    sys.exit("dssp not found on PATH: link CSpred/bins/mkdssp into the ucbshift env's bin as dssp")
import joblib    # noqa: E402
import pandas as pd    # noqa: E402
import CSpred    # noqa: E402
import toolbox    # noqa: E402

NCPU = len(os.sched_getaffinity(0))    # cores this process may use (the Slurm allocation)
_joblib_load = joblib.load             # the real loader (CSpred.joblib is the joblib module, patched below)


@functools.lru_cache(maxsize=None)    # read each model file once per process
def load_model(path):
    model = _joblib_load(path)
    if hasattr(model, "n_jobs"):
        model.n_jobs = NCPU    # the saved forests ask for 16 threads; match the allocation instead
    return model


CSpred.joblib.load = load_model


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--frames", required=True, help="frames.csv from prep_frames.py")
    p.add_argument("--out", required=True, help="folder for one CSV of shifts per frame")
    p.add_argument("--set", default=None, help="only frames of this set (pilot or ensemble); default all")
    p.add_argument("--atoms", nargs="+", default=["H", "N"], help="atoms to predict (default H N)")
    p.add_argument("--ph", type=float, default=7.0)
    p.add_argument("--task", type=int, default=int(os.environ.get("SLURM_ARRAY_TASK_ID", 0)))
    p.add_argument("--ntasks", type=int, default=int(os.environ.get("SLURM_ARRAY_TASK_COUNT", 1)))
    args = p.parse_args()

    unknown = set(args.atoms) - set(toolbox.ATOMS)
    if unknown:
        sys.exit(f"not UCBShift atoms: {sorted(unknown)}")
    toolbox.ATOMS = list(args.atoms)
    os.makedirs(args.out, exist_ok=True)

    frames = pd.read_csv(args.frames)
    if args.set:
        frames = frames[frames["set"] == args.set]
    pdbs = sorted(set(frames.pdb))[args.task::args.ntasks]
    print(f"task {args.task}/{args.ntasks}: {len(pdbs)} frames, atoms {args.atoms}, pH {args.ph}", flush=True)

    for i, pdb in enumerate(pdbs, 1):
        out = os.path.join(args.out, os.path.basename(pdb).replace(".pdb", ".csv"))
        if os.path.exists(out):
            continue
        t0 = time.time()
        preds = CSpred.calc_sing_pdb(pdb, args.ph, TP=False, ML=True)
        preds.to_csv(out + ".tmp", index=False)
        os.replace(out + ".tmp", out)    # only complete files get the final name
        print(f"[{i}/{len(pdbs)}] {os.path.basename(pdb)}: {len(preds)} residues, {time.time() - t0:.1f} s", flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()
