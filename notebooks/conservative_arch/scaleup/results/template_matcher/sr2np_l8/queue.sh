#!/bin/bash
cd /Users/dimitargueorguiev/git/ml/semsimula-paper/notebooks/conservative_arch/scaleup
PY=/Users/dimitargueorguiev/.pyenv/versions/3.12.11/bin/python3; SP=$SCRATCH/l8; R=results/template_matcher; Q=$SP/q.log; : > $Q
G=semsimula_fock_cfc_baoab_owt_xi5long_topk16_dt32da16_mh4_aniso_dcvt5x8_vtjoint_cgqk_norc_nophi_xilive_sr2_L8probe_ob_untied_wsd_e5c_plgate_rep0.05_fockreg0.005_g0.1_baoab_cfc_lowrank_lr0p0012_noattn
run() { n=$1; shift; echo "$(date +%T) start $n" >> $Q; "$@" > $SP/$n.txt 2> $SP/$n.err; echo "$(date +%T) $n rc=$?" >> $Q; }
run ext_vec   $PY debug/template_vectors_extract.py $SP/vec $G name=l8
run depth     $PY debug/template_depth_analysis.py $SP/vec $R l8
run positions $PY debug/template_depth_positions.py $SP/vec $R l8
run lexical   $PY debug/template_lexical_baseline.py $SP/vec $R l8
run ext_t2    $PY debug/template_analogy_test.py $SP/t2 $G name=l8 vec=1
run ext_bl    $PY debug/template_analogy_test.py $SP/bl $G name=l8 vec=1 bank=blogic
run ext_bc    $PY debug/template_analogy_test.py $SP/bc $G name=l8 vec=1 bank=blogic_control
run ext_bx    $PY debug/template_analogy_test.py $SP/bx $G name=l8 vec=1 bank=bcontext
run gates_t2  $PY debug/template_analogy_analysis.py $SP/vec $SP/t2 $R l8 gates
run gates_bl  $PY debug/template_analogy_analysis.py $SP/vec $SP/bl $R l8 gates items=template_blogic_items tag=blogic
run gates_bc  $PY debug/template_analogy_analysis.py $SP/vec $SP/bc $R l8 gates items=template_blogic_control_items tag=blogic_control
run gates_bx  $PY debug/template_analogy_analysis.py $SP/vec $SP/bx $R l8 gates items=template_bcontext_items tag=bcontext
run taskA     $PY debug/template_summary_state.py $SP/vec $R l8 analogy=$SP/t2
run sum_bl    $PY debug/template_summary_state.py $SP/vec $R l8 analogy=$SP/bl items=template_blogic_items tag=blogic
run sum_bc    $PY debug/template_summary_state.py $SP/vec $R l8 analogy=$SP/bc items=template_blogic_control_items tag=blogic_control
run sum_bx    $PY debug/template_summary_state.py $SP/vec $R l8 analogy=$SP/bx items=template_bcontext_items tag=bcontext
run score_t2  $PY debug/template_analogy_analysis.py $SP/vec $SP/t2 $R l8
run score_bl  $PY debug/template_analogy_analysis.py $SP/vec $SP/bl $R l8 items=template_blogic_items tag=blogic
run score_bc  $PY debug/template_analogy_analysis.py $SP/vec $SP/bc $R l8 items=template_blogic_control_items tag=blogic_control
run score_bx  $PY debug/template_analogy_analysis.py $SP/vec $SP/bx $R l8 items=template_bcontext_items tag=bcontext
echo "$(date +%T) all done" >> $Q
