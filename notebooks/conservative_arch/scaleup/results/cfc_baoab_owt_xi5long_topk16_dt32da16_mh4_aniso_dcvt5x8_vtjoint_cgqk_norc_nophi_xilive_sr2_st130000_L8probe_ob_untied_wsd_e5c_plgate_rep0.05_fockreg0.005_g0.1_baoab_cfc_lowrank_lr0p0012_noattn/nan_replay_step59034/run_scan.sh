#!/bin/sh
cd /Users/dimitargueorguiev/git/ml/semsimula-paper/notebooks/conservative_arch/scaleup
/usr/bin/time -l /Users/dimitargueorguiev/.pyenv/versions/3.12.11/bin/python3 debug/replay_nonfinite_step.py results/cfc_baoab_owt_xi5long_topk16_dt32da16_mh4_aniso_dcvt5x8_vtjoint_cgqk_norc_nophi_xilive_sr2_st130000_L8probe_ob_untied_wsd_e5c_plgate_rep0.05_fockreg0.005_g0.1_baoab_cfc_lowrank_lr0p0012_noattn/nan_replay_step59034 "/Users/dimitargueorguiev/Downloads/spikebatch_archive/fock_cfc_owt_xi5long_topk16_dt32da16_mh4_aniso_dcvt5x8_vtjoint_cgqk_norc_nophi_xilive_sr2_st130000_L8probe_ob_untied_wsd_e5c_plgate_rep0.05_fockreg0.005_g0.1_baoab_cfc_lowrank_lr0p0012_noattn_step59034_spikebatch.pt" semsimula_fock_cfc_baoab_owt_xi5long_topk16_dt32da16_mh4_aniso_dcvt5x8_vtjoint_cgqk_norc_nophi_xilive_sr2_st130000_L8probe_ob_untied_wsd_e5c_plgate_rep0.05_fockreg0.005_g0.1_baoab_cfc_lowrank_lr0p0012_noattn scan threads=6 > results/cfc_baoab_owt_xi5long_topk16_dt32da16_mh4_aniso_dcvt5x8_vtjoint_cgqk_norc_nophi_xilive_sr2_st130000_L8probe_ob_untied_wsd_e5c_plgate_rep0.05_fockreg0.005_g0.1_baoab_cfc_lowrank_lr0p0012_noattn/nan_replay_step59034/scan_output.txt 2>&1 &
TPID=$!
sleep 3
PY=$(pgrep -P $TPID)
while kill -0 $TPID 2>/dev/null; do
  RSS=$(ps -o rss= -p $PY 2>/dev/null | tr -d ' ')
  FREE=$(memory_pressure | awk '/free percentage/ {gsub("%","",$NF); print $NF}')
  if [ -n "$RSS" ] && [ "$RSS" -gt 41943040 ]; then echo "GUARD kill: RSS $RSS KB" >> results/cfc_baoab_owt_xi5long_topk16_dt32da16_mh4_aniso_dcvt5x8_vtjoint_cgqk_norc_nophi_xilive_sr2_st130000_L8probe_ob_untied_wsd_e5c_plgate_rep0.05_fockreg0.005_g0.1_baoab_cfc_lowrank_lr0p0012_noattn/nan_replay_step59034/scan_output.txt; kill $PY; fi
  if [ -n "$FREE" ] && [ "$FREE" -lt 10 ]; then echo "GUARD kill: free $FREE%" >> results/cfc_baoab_owt_xi5long_topk16_dt32da16_mh4_aniso_dcvt5x8_vtjoint_cgqk_norc_nophi_xilive_sr2_st130000_L8probe_ob_untied_wsd_e5c_plgate_rep0.05_fockreg0.005_g0.1_baoab_cfc_lowrank_lr0p0012_noattn/nan_replay_step59034/scan_output.txt; kill $PY; fi
  sleep 5
done
echo GUARD_EXIT >> results/cfc_baoab_owt_xi5long_topk16_dt32da16_mh4_aniso_dcvt5x8_vtjoint_cgqk_norc_nophi_xilive_sr2_st130000_L8probe_ob_untied_wsd_e5c_plgate_rep0.05_fockreg0.005_g0.1_baoab_cfc_lowrank_lr0p0012_noattn/nan_replay_step59034/scan_output.txt
