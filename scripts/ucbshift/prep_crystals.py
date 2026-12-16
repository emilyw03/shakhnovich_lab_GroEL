"""Prepare the WT and M20I DHFR:NADPH:TMP crystal structures for UCBShift-X (same prediction as the MD frames).

Structures
  WT    6XG5 (E. coli DHFR, NADPH + TMP, 1.90 A; files_from_Junlang/inputs/6xg5.pdb)
  M20I  in-house M20I:NADPH:TMP model (1.90 A, phenix; files_from_Junlang/structure_dynamics/x_ray/...)

For each structure and each alternate conformer (A, B: B where an atom has one, else the single position):
protein chain A only (no ligands, water, glycerol, Cl), residues 1-159 (the 6XG5 His tag is not modelled and is not
built), existing hydrogens removed (the M20I model has phenix riding H; 6XG5 has none), missing heavy atoms built
with PDBFixer, and all hydrogens re-added with `reduce -build` (as CSpred does for PDB entries), so both crystals get
identical treatment. UCBShift needs the amide H, named H.

Also writes the M20I model with its own phenix riding hydrogens (conformer A) as a check on how much the
hydrogen placement method moves the predictions.

Also reports each crystal's Met20-loop position (a, b, residual, state) by the section-5 method, using the helpers in
prep_frames.py, and writes frames.csv (set = crystal) for run_ucbshift_x.py / slurm/ucbshift_x.sbatch.

Run with the openMM env:  python scripts/ucbshift/prep_crystals.py --out ~/scratch/GroEL/runs/<run>
"""
import argparse
import io
import os
import subprocess
import sys

import mdtraj as md
import numpy as np
import pandas as pd
from openmm.app import PDBFile
from pdbfixer import PDBFixer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from prep_frames import STATE_NAMES, ca_coords, loop_position, position_state, tip_in_closed_frame  # noqa: E402

JUNLANG = "/n/home00/ewang03/lab/GroEL/files_from_Junlang"
CRYSTALS = {
    "WT": f"{JUNLANG}/inputs/6xg5.pdb",
    "M20I": f"{JUNLANG}/structure_dynamics/x_ray/DHFR_M20I_NDP_TMP_crystal/model/DHFR_M20I_NDP_TMP_final.pdb",
}
FIRST, LAST = 1, 159
REDUCE = "/n/home00/ewang03/.conda/envs/reduce/bin/reduce"    # reduce 4.15 (bioconda), env made 2026-12-15


def protein_lines(path, alt, keep_h=False):
    '''ATOM records of chain A, residues FIRST-LAST, conformer `alt` (blank altloc kept), altloc blanked;
    heavy atoms only unless keep_h'''
    out = []
    for line in open(path):
        if not line.startswith("ATOM") or line[21] != "A":
            continue
        if not FIRST <= int(line[22:26]) <= LAST or line[16] not in (" ", alt):
            continue
        element = line[76:78].strip() or line[12:16].strip()[0]
        if element in ("H", "D") and not keep_h:
            continue
        out.append(line[:16] + " " + line[17:])
    return "".join(out) + "END\n"


def add_hydrogens(pdb_text, out_path, heavy_path):
    '''missing heavy atoms with PDBFixer, then hydrogens with `reduce -build`, the command CSpred itself uses
    (toolbox.download_pdb). Not PDBFixer/OpenMM hydrogens: those start from random positions and are minimized
    with a crude force field, so amide H come out 1.17-1.20 A from N, ~25 deg out of the peptide plane and different
    on every run (up to 1.8 A), which UCBShift-X turns into ~0.1 ppm of noise in N per residue.'''
    fixer = PDBFixer(pdbfile=io.StringIO(pdb_text))
    fixer.findMissingResidues()
    fixer.missingResidues = {}           # no SEQRES-based residues (6XG5 His tag): keep 1-159 as in the MD
    fixer.findNonstandardResidues()
    assert not fixer.nonstandardResidues, fixer.nonstandardResidues
    fixer.findMissingAtoms()
    missing = {f"{r.name}{r.id}": [a.name for a in atoms] for r, atoms in fixer.missingAtoms.items()}
    terminal = {f"{r.name}{r.id}": [a for a in atoms] for r, atoms in fixer.missingTerminals.items()}
    fixer.addMissingAtoms()
    heavy = heavy_path
    with open(heavy, "w") as fh:
        PDBFile.writeFile(fixer.topology, fixer.positions, fh, keepIds=True)
    # reduce exits non-zero whenever it changed something, so check the output instead of the exit code
    with open(out_path, "w") as fh:
        subprocess.run([REDUCE, "-build", "-Quiet", heavy], stdout=fh, stderr=subprocess.DEVNULL, check=False)
    n_h = sum(1 for line in open(out_path) if line.startswith("ATOM") and line[76:78].strip() == "H")
    assert n_h > 1000, f"reduce added only {n_h} hydrogens to {heavy}"
    return missing, terminal


def amide_geometry(t):
    '''per residue with an amide H: N-H length (A) and angle of N-H out of the C(i-1)-N-CA plane (deg)'''
    x = t.xyz[0] * 10
    idx = {(a.residue.resSeq, a.name): a.index for a in t.topology.atoms}
    nh, oop = [], []
    for (k, name), i in idx.items():
        if name != "H" or (k - 1, "C") not in idx:
            continue
        N, H, CA, C = (x[idx[(k, "N")]], x[i], x[idx[(k, "CA")]], x[idx[(k - 1, "C")]])
        n = np.cross(C - N, CA - N)
        n /= np.linalg.norm(n)
        nh.append(np.linalg.norm(H - N))
        oop.append(np.degrees(np.arcsin(abs(np.dot(H - N, n)) / nh[-1])))
    return np.array(nh), np.array(oop)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", required=True, help="run folder: writes pdbs/ and frames.csv")
    args = p.parse_args()
    os.makedirs(f"{args.out}/pdbs", exist_ok=True)
    os.makedirs(f"{args.out}/heavy", exist_ok=True)

    rows = []
    jobs = [(system, f"alt{alt}", path, alt) for system, path in CRYSTALS.items() for alt in ["A", "B"]]
    jobs.append(("M20I", "phenixH_altA", CRYSTALS["M20I"], "A"))
    for system, group, path, alt in jobs:
        out_pdb = f"{args.out}/pdbs/{system.lower()}_crystal_{group}.pdb"
        if group.startswith("phenixH"):     # the deposited riding hydrogens, as a check on H placement
            with open(out_pdb, "w") as fh:
                fh.write(protein_lines(path, alt, keep_h=True))
            missing, terminal = "not rebuilt", "not rebuilt"
        else:
            missing, terminal = add_hydrogens(protein_lines(path, alt), out_pdb,
                                              f"{args.out}/heavy/{system.lower()}_crystal_{group}_heavy.pdb")

        t = md.load(out_pdb)
        res = [r for r in t.topology.residues if r.is_protein]
        n_amide_h = sum(1 for r in res if r.name != "PRO" and any(a.name == "H" for a in r.atoms))
        nh, oop = amide_geometry(t)
        ca = ca_coords(t)
        a, b, resid = (float(x[0]) for x in loop_position(tip_in_closed_frame(ca)))
        pos = position_state(a, b, resid)
        print(f"{system} {group}: residues {res[0].resSeq}-{res[-1].resSeq} ({len(res)}), res20 {res[19].name}, "
              f"amide H {n_amide_h} (N-H {nh.min():.2f}-{nh.max():.2f} A, out of plane median {np.median(oop):.1f} deg, "
              f"max {oop.max():.1f}), added heavy atoms {missing or 'none'}, terminal {terminal or 'none'}; "
              f"loop a {a:.2f} b {b:.2f} residual {resid:.2f} A -> {STATE_NAMES[pos]}")
        rows.append(dict(set="crystal", group=group, system=system, replica="", frame=0, time_ns=0,
                         state=STATE_NAMES[pos], position_state=pos, a=a, b=b, residual=resid,
                         pdb=os.path.abspath(out_pdb), source=path))

    frames = pd.DataFrame(rows)
    frames.to_csv(f"{args.out}/frames.csv", index=False)

    # how different are the two crystals? (C-alpha, conformer A, after superposing the core used for loop states)
    ca = {s: ca_coords(md.load(f"{args.out}/pdbs/{s.lower()}_crystal_altA.pdb")) for s in CRYSTALS}
    resids = sorted(set(ca["WT"]) & set(ca["M20I"]))
    X = md.load(f"{args.out}/pdbs/m20i_crystal_altA.pdb").atom_slice(
        md.load(f"{args.out}/pdbs/m20i_crystal_altA.pdb").topology.select("name CA"))
    Y = md.load(f"{args.out}/pdbs/wt_crystal_altA.pdb").atom_slice(
        md.load(f"{args.out}/pdbs/wt_crystal_altA.pdb").topology.select("name CA"))
    X.superpose(Y)
    d = np.linalg.norm(X.xyz[0] - Y.xyz[0], axis=1) * 10
    dev = pd.Series(d, index=resids)
    print(f"\nM20I vs WT crystal, C-alpha after global superposition: RMSD {np.sqrt((d ** 2).mean()):.2f} A, "
          f"M20 loop 9-24 RMSD {np.sqrt((dev.loc[9:24] ** 2).mean()):.2f} A")
    print("largest C-alpha deviations (A):", ", ".join(f"{r} {v:.2f}" for r, v in dev.nlargest(8).items()))


if __name__ == "__main__":
    main()
