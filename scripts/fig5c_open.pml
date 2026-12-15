# fig5c_open.pml
reinitialize
load open_ensemble.pdb, ens          # each MODEL becomes a state

# CHARMM histidine names -> HIS so cartoons don't break; drop hydrogens
alter resn HSD+HSE+HSP, resn='HIS'
remove hydro
dss ens

# Loop residues (colored) and loops + 2 flanking residues (for seamless joins)
select loops,     ens and polymer and (resi 9-23 or resi 117-131 or resi 142-149)
select loops_ext, ens and polymer and (resi 7-25 or resi 115-133 or resi 140-151)

create core,     ens and polymer and not loops, 1, 1
create core_lig, ens and organic, 1, 1
create loopens,  loops_ext
delete ens

alter loopens, ss='L'
rebuild

hide everything
show cartoon, core or loopens
show sticks, core_lig
set all_states, on, loopens

# No dashed lines across the removed loop residues
set cartoon_gap_cutoff, 0

# Colors (flanks gray first, then loops on top)
set_color greycore, [0.88, 0.88, 0.89]
set_color m20c,     [0.62, 0.13, 0.15]
set_color fgc,      [0.80, 0.33, 0.31]
set_color ghc,      [0.78, 0.52, 0.36]
set_color ligdark,  [0.40, 0.40, 0.42]
set_color ligblue,  [0.62, 0.74, 0.86]
color greycore, core or loopens
color m20c, loopens and resi 9-23
color fgc,  loopens and resi 117-131
color ghc,  loopens and resi 142-149
color ligdark, core_lig
color ligblue, core_lig and resn TMP      # <- your ligand name

# Cartoon / stick style
set cartoon_fancy_helices, 1
set cartoon_loop_radius, 0.25
set cartoon_tube_radius, 0.25
set cartoon_smooth_loops, 0
set cartoon_sampling, 14
set stick_radius, 0.15

# Soft, matte look
bg_color white
set ray_opaque_background, 0
set specular, 0
set ambient, 0.45
set direct, 0.55
set reflect, 0.2
set ray_shadows, 0
set depth_cue, 0
set antialias, 2

orient core