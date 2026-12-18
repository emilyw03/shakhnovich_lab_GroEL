"""Residue 20 position relative to fixed ligand reference points, and its PCA, for any CHARMM ligand form -
including the no-TMP runs, which the notebook's section 6c-fixed skips.

Why a script: section 6c-fixed of notebooks/md_analysis_charmm_tmp_plus.ipynb measures residue 20's C-alpha to two
FIXED points (the NADPH nicotinamide and TMP pyrimidine ring centroids of that form's own WT replica 01, frame 0).
Fixed points need no ligand in the frame being measured, but the no-TMP runs have no TMP to take the second point
from, so the notebook skips them. Here the reference comes from ONE run for every form (default: the TMP+ WT
replica 01, frame 0), transferred to each frame by the same core-C-alpha superposition the notebook uses. The
no-TMP frames are then placed on the same map as the TMP and TMP+ frames: "where does residue 20 sit relative to
where the two ligand rings sit in the closed TMP+ structure".

Because the reference is shared and the PCA is fitted on every frame of every form requested, the figures of
different forms are directly comparable - unlike the notebook's per-form versions. Output names carry `sharedref`
to keep them apart from the notebook's `fixedref` figures.

Run with the openMM env:
  python scripts/res20_fixedref_ligands.py                      # all three forms
  python scripts/res20_fixedref_ligands.py --forms no_tmp       # just the no-TMP runs
"""
import argparse
import os
import textwrap
from datetime import date
from glob import glob

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt    # noqa: E402
import mdtraj as md    # noqa: E402
import numpy as np    # noqa: E402
import pandas as pd    # noqa: E402
from matplotlib.colors import LinearSegmentedColormap    # noqa: E402

# the notebook's values (sections 2, 5, 6b, 6c-fixed)
RUNS = "/n/home00/ewang03/scratch/GroEL/runs"
FIG = "/n/home00/ewang03/lab/GroEL/figures"
CORE_EXCLUDE = [(9, 24), (64, 72), (116, 132), (142, 150)]
RING_MD = "resname NDP and name N6 C16 C17 C19 C20 C21"          # nicotinamide, CGenFF names (nadph.mol2)
RING_TMP = "resname TMP and name C1 N1 C2 N3 C3 C4"              # TMP pyrimidine; same names for TMP and TMP+
ANCHOR = "protein and name CA and resSeq 27"                     # protein atom next to both rings (minimum image)
EQUIL_NS = 100
SYSTEM_COLORS = {"WT": "#2a78d6", "M20I": "#eb6834"}
DENSITY_CMAP = LinearSegmentedColormap.from_list("blue_seq", ["#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"])

FORMS = {"tmp_plus": (range(62789573, 62789583), "with_ligands", "TMP+"),
         "tmp": (range(62789583, 62789593), "with_ligands", "TMP"),
         "no_tmp": ([65881149, 65881152, 65881153, 65881154], "no_tmp", "no TMP")}
OUT = {"tmp_plus": "/n/home00/ewang03/lab/GroEL/results/1us_charmm_tmp_plus_2026-11-22",
       "tmp": "/n/home00/ewang03/lab/GroEL/results/1us_charmm_tmp_2026-11-22",
       "no_tmp": "/n/home00/ewang03/lab/GroEL/results/1us_charmm_no_tmp_2026-12-03"}
FIGDIR = {"tmp_plus": f"{FIG}/charmm_nadp_tmp_plus_20261202", "tmp": f"{FIG}/charmm_nadp_tmp_20261211",
          "no_tmp": f"{FIG}/charmm_nadp_no_tmp_20261211"}

in_core = lambda r: not any(lo <= r <= hi for lo, hi in CORE_EXCLUDE)


def read_run_info(run_dir):
    with open(os.path.join(run_dir, "run_info.txt")) as f:
        return {k.strip(): v.strip() for k, v in (line.split(":", 1) for line in f if ":" in line)}


def latest_run_dir(job):
    dirs = glob(f"{RUNS}/*_{job}") + glob(f"{RUNS}/*_{job}_requeue*")
    if not dirs:
        return None
    return max(dirs, key=lambda d: int(d.rsplit("_requeue", 1)[1]) if "_requeue" in d else 0)


def form_runs(form):
    '''{(system, replica): (dry pdb, thinned xtc)} of one ligand form, from the thinned runs in scratch'''
    jobs, tag, _ = FORMS[form]
    stem = "nadph_tmp" if tag == "with_ligands" else tag
    out = {}
    for job in jobs:
        run_dir = latest_run_dir(job)
        if run_dir is None:
            continue
        info = read_run_info(run_dir)
        if "finished" not in info:
            print(f"  {job} {info['job_name']}: not finished, skipped")
            continue
        name = info["job_name"]                       # e.g. wt_charmm_tmp_plus_1us_05
        prefix = name.split("_")[0]
        xtc = os.path.join(run_dir, f"{prefix}_{tag}_sparse.xtc")
        if not os.path.exists(xtc):
            print(f"  {job} {name}: not thinned yet, skipped (scripts/thin_runs.py)")
            continue
        out[("WT" if prefix == "wt" else "M20I", name[-2:])] = (os.path.join(run_dir, f"{prefix}_{stem}_dry.pdb"), xtc)
    return out


def ring_centroid(frame, ring_sel):
    '''centroid (Angstrom) of a ring in one frame, ring atoms placed next to ANCHOR by minimum image'''
    a, ring = frame.topology.select(ANCHOR)[0], frame.topology.select(ring_sel)
    assert len(ring) == 6, f"{ring_sel}: {len(ring)} atoms"
    boxed = frame.unitcell_lengths is not None and (frame.unitcell_lengths > 0).all()
    disp = md.compute_displacements(frame, [[a, j] for j in ring], periodic=boxed)[0]
    return (frame.xyz[0, a] + disp.mean(axis=0)) * 10


def ca_traj(traj):
    '''C-alpha-only copy, the core C-alpha indices, the residue 20 index, and the core residue numbers'''
    t = traj.atom_slice(traj.topology.select("protein and name CA"))
    resseq = [a.residue.resSeq for a in t.topology.atoms]
    return t, [i for i, r in enumerate(resseq) if in_core(r)], resseq.index(20), [r for r in resseq if in_core(r)]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--forms", nargs="+", default=["tmp_plus", "tmp", "no_tmp"], choices=list(FORMS))
    p.add_argument("--ref-form", default="tmp_plus", choices=["tmp_plus", "tmp"],
                   help="form whose WT replica 01 frame 0 gives the two fixed points (needs TMP)")
    p.add_argument("--cache", default=f"{RUNS}/res20_sharedref_distances.npz",
                   help="per-frame distances, so redrawing the figures needs no trajectory pass")
    p.add_argument("--refresh", action="store_true", help="recompute the distances even if the cache has them")
    args = p.parse_args()
    stamp = f"{date.today():%Y%m%d}"

    # the per-frame distances are the only expensive part: reuse them when the cache already holds this
    # reference form and every form asked for, so a figure tweak costs seconds instead of a trajectory pass
    cached = {}
    if os.path.exists(args.cache) and not args.refresh:
        z = dict(np.load(args.cache, allow_pickle=False))
        if str(z.pop("ref_form")) == args.ref_form and all(any(k.startswith(f"d|{f}|") for k in z)
                                                           for f in args.forms):
            cached = z
            print(f"using cached distances from {args.cache} (--refresh to recompute)")

    runs = {}
    if not cached:
        for form in args.forms + ([args.ref_form] if args.ref_form not in args.forms else []):
            print(f"{form}:")
            runs[form] = form_runs(form)
            print(f"  {len(runs[form])} replicas: " + ", ".join(f"{s} {r}" for s, r in sorted(runs[form])))

    dist, start, rows = {}, {}, []
    if cached:
        for k, v in cached.items():
            form, system, *rep = k.split("|")[1:]
            if form not in args.forms:
                continue
            if k.startswith("d|"):
                dist[(form, system, rep[0])] = (v[0], v[1])
            else:
                start[(form, system)] = (float(v[0]), float(v[1]))
    else:
        # the two fixed points, from the reference form's WT replica 01, frame 0
        ref_pdb, ref_xtc = runs[args.ref_form][("WT", "01")]
        ref_full = md.load_frame(ref_xtc, 0, top=ref_pdb)
        REF_POINTS = {"nicotinamide": ring_centroid(ref_full, RING_MD), "TMP pyrimidine": ring_centroid(ref_full, RING_TMP)}
        ref_ca, ref_core, _, ref_core_res = ca_traj(ref_full)
        print(f"\nreference: {args.ref_form} WT 01 frame 0 (t = {ref_full.time[0]:.0f} ps); " + ", ".join(
            f"{k} centroid ({', '.join(f'{c:.2f}' for c in v)}) A" for k, v in REF_POINTS.items()))

        def res20_to_fixed(traj):
            '''superpose on the reference core C-alphas; residue 20 C-alpha distances (A) to the two fixed points'''
            t, core, i20, core_res = ca_traj(traj)
            assert core_res == ref_core_res
            t.superpose(ref_ca, atom_indices=core, ref_atom_indices=ref_core)
            x = t.xyz[:, i20] * 10
            return tuple(np.linalg.norm(x - REF_POINTS[k], axis=1) for k in ["nicotinamide", "TMP pyrimidine"])

        # how far is each form's own NADPH from the reference nicotinamide point? (a check that the shared point is fair)
        def core_fit(frame):
            '''rigid transform (as a function on Angstrom coordinates) taking `frame`'s core C-alphas onto the reference'''
            t, core, _, core_res = ca_traj(frame)
            assert core_res == ref_core_res
            x, q = t.xyz[0, core] * 10, ref_ca.xyz[0, ref_core] * 10
            xc, qc = x.mean(0), q.mean(0)
            U, _, Vt = np.linalg.svd((x - xc).T @ (q - qc))
            R = U @ np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))]) @ Vt
            return lambda y: (y - xc) @ R + qc

        print("\n=== each form's own nicotinamide ring vs the shared reference point (WT replica 01 frame 0, core-superposed)")
        for form in args.forms:
            pdb, xtc = runs[form][("WT", "01")]
            f0 = md.load_frame(xtc, 0, top=pdb)
            own = core_fit(f0)(ring_centroid(f0, RING_MD))       # centroid built under minimum image, then superposed
            print(f"  {FORMS[form][2]:7s} nicotinamide centroid is {np.linalg.norm(own - REF_POINTS['nicotinamide']):.2f} A "
                  f"from the reference point")

        # residue 20 distances, every frame after EQUIL_NS
        for form in args.forms:
            for system in ["WT", "M20I"]:
                s = md.load(glob(os.path.dirname(runs[form][(system, "01")][0]) + "/*_start.pdb")[0])
                start[(form, system)] = tuple(float(d[0]) for d in res20_to_fixed(s))
            for (system, rep), (pdb, xtc) in sorted(runs[form].items()):
                traj = md.load(xtc, top=pdb)
                keep = traj.time / 1000 >= EQUIL_NS
                d_nic, d_tmp = (d[keep] for d in res20_to_fixed(traj))
                dist[(form, system, rep)] = (d_nic, d_tmp)
        np.savez_compressed(args.cache, ref_form=np.array(args.ref_form),
                            **{f"d|{f}|{s}|{r}": np.vstack(v) for (f, s, r), v in dist.items()},
                            **{f"s|{f}|{s}": np.array(v) for (f, s), v in start.items()})
        print(f"\ncached per-frame distances to {args.cache}")

    rows = [{"form": f, "system": s, "replica": r, "frames": len(d_nic),
             "nicotinamide mean": d_nic.mean(), "nicotinamide std": d_nic.std(ddof=1),
             "TMP mean": d_tmp.mean(), "TMP std": d_tmp.std(ddof=1)}
            for (f, s, r), (d_nic, d_tmp) in sorted(dist.items())]
    print(f"\n=== residue 20 C-alpha to the shared fixed ring centroids (A), frames after {EQUIL_NS} ns")
    print(pd.DataFrame(rows).to_string(index=False, float_format="%.2f"))

    # PCA fitted on every frame of every form requested, so all forms share the PCs
    FEATURES = ["res20-nicotinamide (fixed)", "res20-TMP pyrimidine (fixed)"]
    X = {k: np.column_stack(v) for k, v in dist.items()}
    X_all = np.vstack(list(X.values()))
    mean = X_all.mean(axis=0)
    _, sv, axes_pca = np.linalg.svd(X_all - mean, full_matrices=False)
    axes_pca *= np.sign(axes_pca[np.arange(2), np.abs(axes_pca).argmax(axis=1)])[:, None]
    var = sv ** 2 / (len(X_all) - 1)
    frac = var / var.sum()
    project = lambda Y: (np.atleast_2d(Y) - mean) @ axes_pca.T
    print(f"\n=== PCA on {len(X_all)} frames ({', '.join(FORMS[f][2] for f in args.forms)})")
    for i in range(2):
        print(f"PC{i + 1}: {100 * frac[i]:.1f}% of variance (std {np.sqrt(var[i]):.2f} A); loadings "
              + ", ".join(f"{f} {w:+.2f}" for f, w in zip(FEATURES, axes_pca[i])))
    pc = {k: project(v) for k, v in X.items()}
    pc_start = {k: project(np.array(v))[0] for k, v in start.items()}
    prow = [{"form": f, "system": s, "replica": r, "PC1 mean": p[:, 0].mean(), "PC1 std": p[:, 0].std(ddof=1),
             "PC2 mean": p[:, 1].mean(), "PC2 std": p[:, 1].std(ddof=1)} for (f, s, r), p in sorted(pc.items())]
    print(pd.DataFrame(prow).to_string(index=False, float_format="%.2f"))

    for form in args.forms:
        pd.concat([pd.DataFrame([r for r in rows if r["form"] == form]),
                   pd.DataFrame({"PC": ["PC1", "PC2"], "explained variance": frac,
                                 FEATURES[0]: axes_pca[:, 0], FEATURES[1]: axes_pca[:, 1]}),
                   pd.DataFrame([r for r in prow if r["form"] == form])], ignore_index=True).to_csv(
            f"{OUT[form]}/res20_sharedref_ligand_distance_pca_{stamp}.csv", index=False)

    # ---------------------------------------------------------------- figures (axes shared by every form)
    def pair_figure(xy, lims, labels, title, subtitle, path, stars, equal=False, stacked=False, binw=0.25):
        '''title is the short headline; subtitle carries the provenance in smaller, lighter type, so the
        headline stays readable at the size a slide or a figure panel shows it at'''
        bx = np.arange(lims[0][0], lims[0][1] + binw, binw)
        by = np.arange(lims[1][0], lims[1][1] + binw, binw)
        vmax = max(np.histogram2d(x, y, bins=[bx, by])[0].max() for x, y, _ in xy.values())
        # stacked panels carry equal aspect, so their height follows the data range: extra figure height would
        # only open gaps between them
        shape, size = ((2, 1), (11, 6.2)) if stacked else ((1, 2), (13.5, 5.8))
        fig, axs = plt.subplots(*shape, figsize=size, sharex=True, sharey=True, layout="constrained")
        for ax, (system, (x, y, panel)) in zip(axs, xy.items()):
            h = ax.hist2d(x, y, bins=[bx, by], cmap=DENSITY_CMAP, cmin=1, vmin=1, vmax=vmax, rasterized=True)
            ax.plot(*stars[system], marker="*", ms=15, color="black", mec="white", mew=1, ls="none", zorder=5,
                    label="start structure (closed)")
            if equal:
                ax.set_aspect("equal")
            ax.set_xlim(lims[0])
            ax.set_ylim(lims[1])
            ax.set_title(panel, fontsize=15)
            ax.tick_params(labelsize=13)
            if stacked or ax is axs[0]:
                ax.set_ylabel(labels[1], fontsize=15)
            ax.spines[["top", "right"]].set_visible(False)
        for ax in ([axs[-1]] if stacked else axs):
            ax.set_xlabel(labels[0], fontsize=15)
        axs[0].legend(frameon=False, fontsize=13, loc="upper left")
        cb = fig.colorbar(h[3], ax=axs, pad=0.01)
        cb.set_label(f"Frames per {binw} Å × {binw} Å bin", fontsize=14)
        cb.ax.tick_params(labelsize=12)
        # constrained layout reserves room for the suptitle, so the small provenance line goes there and the
        # headline sits just above it, outside the figure box, where bbox_inches="tight" still picks it up
        fig.suptitle("\n".join(textwrap.wrap(subtitle, 120)), fontsize=11, color="#555555")
        fig.text(0.5, 1.012, title, fontsize=18, ha="center", va="bottom")
        fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"wrote {path}")

    fx = np.concatenate([v[0] for v in dist.values()] + [np.array([v[0] for v in start.values()])])
    fy = np.concatenate([v[1] for v in dist.values()] + [np.array([v[1] for v in start.values()])])
    lims_d = ((np.floor(fx.min()) - 0.5, np.ceil(fx.max()) + 0.5), (np.floor(fy.min()) - 0.5, np.ceil(fy.max()) + 0.5))
    allp = np.vstack(list(pc.values()))
    lims_p = ((np.floor(allp[:, 0].min()) - 0.5, np.ceil(allp[:, 0].max()) + 0.5),
              (np.floor(allp[:, 1].min()) - 0.5, np.ceil(allp[:, 1].max()) + 0.5))
    ref_note = f"reference points from {FORMS[args.ref_form][2]} WT 01 frame 0"
    ref_label = FORMS[args.ref_form][2]

    for form in args.forms:
        label = FORMS[form][2]
        os.makedirs(FIGDIR[form], exist_ok=True)
        # these runs have no TMP, so the y axis is the distance to where TMP's ring WOULD be: say so on the axis
        has_tmp = form != "no_tmp"
        dist_labels = ("Distance to NADPH (Å)", "Distance to TMP (Å)" if has_tmp else "Distance to TMP site (Å)")
        d_tmp = "d(TMP)" if has_tmp else "d(TMP site)"
        pc_label = lambda i: (f"PC{i + 1} ({100 * frac[i]:.0f}% of variance, Å) = {axes_pca[i, 0]:+.2f}·d(NADPH) "
                              f"{axes_pca[i, 1]:+.2f}·{d_tmp}")

        def pooled(system, source):
            '''x, y and a panel title for one system, every replica of this form pooled.
            source maps (form, system, replica) -> an (n, 2) array of the two values plotted'''
            reps = sorted(r for f, s, r in source if f == form and s == system)
            xy = np.vstack([source[(form, system, r)] for r in reps])
            return xy[:, 0], xy[:, 1], f"{system} ({len(xy)} frames, {len(reps)} replicas)"

        site_note = ("" if has_tmp else " TMP site = where the TMP pyrimidine ring sits in that reference, "
                                        "as there is no TMP in these runs.")
        provenance = (f"Residue 20 Cα to the NADPH nicotinamide and TMP pyrimidine ring centroids, held fixed "
                      f"({ref_note}) and transferred to every frame by core-Cα superposition; after "
                      f"{EQUIL_NS} ns.{site_note}")
        pair_figure({s: pooled(s, X) for s in ["WT", "M20I"]}, lims_d, dist_labels,
                    f"Residue 20 distance to ligands, {label}", provenance,
                    f"{FIGDIR[form]}/m20_res20_sharedref_nicotinamide_vs_tmp_density_charmm_{form}_{stamp}.png",
                    {s: start[(form, s)] for s in ["WT", "M20I"]})
        pair_figure({s: pooled(s, pc) for s in ["WT", "M20I"]}, lims_p,
                    (pc_label(0), f"PC2 ({100 * frac[1]:.0f}%, Å)"),
                    f"PCA of residue 20 distances to ligands, {label}",
                    f"Fitted on {', '.join(FORMS[f][2] for f in args.forms)}. " + provenance,
                    f"{FIGDIR[form]}/res20_sharedref_ligand_distance_pca_density_charmm_{form}_{stamp}.png",
                    {s: pc_start[(form, s)] for s in ["WT", "M20I"]}, equal=True, stacked=True)


if __name__ == "__main__":
    main()
