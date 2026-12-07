#!/bin/sh
cd /Users/dimitargueorguiev/git/ml/semsimula-paper/notebooks/conservative_arch/scaleup
until grep -q ALLDONE results/hallucination_capture/report_output.txt 2>/dev/null; do sleep 20; done
for spec in "sr2-np-l8 semsimula_fock_cfc_baoab_owt_xi5long_topk16_dt32da16_mh4_aniso_dcvt5x8_vtjoint_cgqk_norc_nophi_xilive_sr2_L8probe_ob_untied_wsd_e5c_plgate_rep0.05_fockreg0.005_g0.1_baoab_cfc_lowrank_lr0p0012_noattn" "l8-pmx-k16-np semsimula_fock_cfc_baoab_owt_xi5long_topk16_dt32da16_mh4_aniso_dcvt5x8_vtjoint_cgqk_norc_nophi_xilive_pm16_pmx16_sr2_L8probe_ob_untied_wsd_e5c_plgate_rep0.05_fockreg0.005_g0.1_baoab_cfc_lowrank_lr0p0012_noattn" "ff14 ff14"; do
  set -- $spec
  /usr/bin/time -l /Users/dimitargueorguiev/.pyenv/versions/3.12.11/bin/python3 debug/structure_geometry.py results/structure_geometry states $1 $2 > results/structure_geometry/states_$1_output.txt 2>&1
done
echo ALLDONE > results/structure_geometry/states_done.txt
