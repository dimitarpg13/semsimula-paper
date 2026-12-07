#!/bin/sh
# float32 then float64 SCAF audit of the step-88,843 autosave, one process at a time, after the NaN-replay scan exits.
cd /Users/dimitargueorguiev/git/ml/semsimula-paper/notebooks/conservative_arch/scaleup
until grep -q GUARD_EXIT results/cfc_baoab_owt_xi5long_topk16_dt32da16_mh4_aniso_dcvt5x8_vtjoint_cgqk_norc_nophi_xilive_sr2_st130000_L8probe_ob_untied_wsd_e5c_plgate_rep0.05_fockreg0.005_g0.1_baoab_cfc_lowrank_lr0p0012_noattn/nan_replay_step59034/scan_output.txt; do sleep 5; done
for DT in float32 float64; do
  LOG=results/cfc_baoab_owt_xi5long_topk16_dt32da16_mh4_aniso_dcvt5x8_vtjoint_cgqk_norc_nophi_xilive_sr2_st130000_L8probe_ob_untied_wsd_e5c_plgate_rep0.05_fockreg0.005_g0.1_baoab_cfc_lowrank_lr0p0012_noattn/scaf_relocation_dtype_step88843/output_$DT.txt
  /usr/bin/time -l /Users/dimitargueorguiev/.pyenv/versions/3.12.11/bin/python3 debug/scaf_relocation_dtype.py results/cfc_baoab_owt_xi5long_topk16_dt32da16_mh4_aniso_dcvt5x8_vtjoint_cgqk_norc_nophi_xilive_sr2_st130000_L8probe_ob_untied_wsd_e5c_plgate_rep0.05_fockreg0.005_g0.1_baoab_cfc_lowrank_lr0p0012_noattn/scaf_relocation_dtype_step88843 "/Users/dimitargueorguiev/Downloads/fock_cfc_owt_xi5long_topk16_dt32da16_mh4_aniso_dcvt5x8_vtjoint_cgqk_norc_nophi_xilive_sr2_st130000_L8probe_ob_untied_wsd_e5c_plgate_rep0.05_fockreg0.005_g0.1_baoab_cfc_lowrank_lr0p0012_noattn_step88843_manual.pt" semsimula_fock_cfc_baoab_owt_xi5long_topk16_dt32da16_mh4_aniso_dcvt5x8_vtjoint_cgqk_norc_nophi_xilive_sr2_st130000_L8probe_ob_untied_wsd_e5c_plgate_rep0.05_fockreg0.005_g0.1_baoab_cfc_lowrank_lr0p0012_noattn $DT threads=6 > $LOG 2>&1 &
  TPID=$!
  sleep 3
  PY=$(pgrep -P $TPID)
  while kill -0 $TPID 2>/dev/null; do
    RSS=$(ps -o rss= -p $PY 2>/dev/null | tr -d ' ')
    FREE=$(memory_pressure | awk '/free percentage/ {gsub("%","",$NF); print $NF}')
    if [ -n "$RSS" ] && [ "$RSS" -gt 41943040 ]; then echo "GUARD kill: RSS $RSS KB" >> $LOG; kill $PY; fi
    if [ -n "$FREE" ] && [ "$FREE" -lt 10 ]; then echo "GUARD kill: free $FREE%" >> $LOG; kill $PY; fi
    sleep 5
  done
  echo GUARD_EXIT >> $LOG
  grep -q ALLDONE $LOG || break
done
