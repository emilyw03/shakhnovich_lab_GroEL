import numpy as np
import MDAnalysis as mda
from MDAnalysis.analysis import align

u   = mda.Universe("/n/home00/ewang03/lab/GroEL/results/1us_charmm_tmp_plus_2026-11-22/m20i/m20i_nadph_tmp_dry.pdb", 
                   "/n/home00/ewang03/lab/GroEL/results/1us_charmm_tmp_plus_2026-11-22/m20i/m20i_sparse_dry_05.xtc")
ref = mda.Universe("/n/home00/ewang03/lab/GroEL/results/1us_charmm_tmp_plus_2026-11-22/m20i/m20i_05_frame01_closed.pdb")          # or a closed-state frame

loops = "resid 9-23 117-131 142-149"         # adjust to your numbering
core  = f"protein and name CA and not ({loops})"

# Frame indices assigned to the open state (from your MSM / clustering / metric)
n = len(u.trajectory)
open_frames   = np.arange(475, n)    # 475 … last frame
#closed_frames = np.arange(0, 475)    # 0 … 474
#rng = np.random.default_rng(0)
#pick = np.sort(rng.choice(open_frames, size=min(30, len(open_frames)), replace=False))

out = u.select_atoms("protein or resname NDP TMP")   # protein + ligands
with mda.Writer("/n/home00/ewang03/lab/GroEL/results/1us_charmm_tmp_plus_2026-11-22/m20i/open_ensemble_all.pdb",
                out.n_atoms, multiframe=True) as W:
    for f in open_frames:
        u.trajectory[f]
        align.alignto(u, ref, select=core)    # superpose on the core, so only the loops differ
        W.write(out)

# One representative closed-state frame for the left panel
# u.trajectory[int(np.loadtxt("closed_frames.txt", dtype=int)[0])]
# align.alignto(u, ref, select=core)
# out.write("closed.pdb")