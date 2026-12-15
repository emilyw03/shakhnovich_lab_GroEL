reinitialize
load m20i_05_frame01_closed.pdb, ens

alter resn HSD+HSE+HSP, resn='HIS'
remove hydro
dss ens

create core,     ens and polymer
create core_lig, ens and organic
delete ens

hide everything
show cartoon, core
show sticks, core_lig

# Colors: same palette as the open panel
set_color greycore, [0.88, 0.88, 0.89]
set_color m20c,     [0.62, 0.13, 0.15]
set_color fgc,      [0.80, 0.33, 0.31]
set_color ghc,      [0.78, 0.52, 0.36]
set_color ligdark,  [0.40, 0.40, 0.42]
set_color ligblue,  [0.62, 0.74, 0.86]
color greycore, core
color m20c, core and resi 9-23
color fgc,  core and resi 117-131
color ghc,  core and resi 142-149
color ligdark, core_lig
color ligblue, core_lig and resn TMP      # <- your ligand name

# Same cartoon / stick style
set cartoon_fancy_helices, 1
set cartoon_loop_radius, 0.25
set cartoon_tube_radius, 0.25
set cartoon_smooth_loops, 0
set cartoon_sampling, 14
set stick_radius, 0.15

# Same lighting
bg_color white
set ray_opaque_background, 0
set specular, 0
set ambient, 0.45
set direct, 0.55
set reflect, 0.2
set ray_shadows, 0
set depth_cue, 0
set antialias, 2

# Paste the SAME set_view ( ... ) block as in render_open.pml here