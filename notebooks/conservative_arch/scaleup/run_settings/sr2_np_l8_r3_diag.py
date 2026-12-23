"""Cell 0 settings for the diagnostic cells of SR2-NP-L8-r3 (2026-12-22), for run_notebook_cells.py or for Cell 0 by hand.

The training run (sr2_np_l8_r3.py) ran Cells 0 to 6 and finished at step 32,500 (best val PPL 47.86). This file runs
the diagnostic cells of SR2-NP-L8's 0.53B card on the twin's best checkpoint, with no training:

  python run_notebook_cells.py colab_fock_cfc_baoab_lowrank_depth_ladder_openwebtext_d384.ipynb \
    --settings run_settings/sr2_np_l8_r3_diag.py \
    --cells 0,1,1b,1c,1d,2,3,4,5,5b,6b-7,6b-9,6b-10,6b-12,6b-13,7,8 --log ~/runs/<log>.txt

Cell 5b is the guard: on a finished run it prints that the arm is complete and that Cell 6 will refuse to run.
Cell 6 is not in the list: Cell 2 offers to resume from the best checkpoint (step 31,000), and Cell 6 would train the
remaining 1,500 steps into the finished run's folder if ALLOW_EXTEND_COMPLETED_RUN were set. Cell 6d (spike replay)
is not needed. Each diagnostic cell loads
<prefix>_best.pt from the run's folder itself.

The settings are the training run's, so Cell 0 computes the same tag ('..._sr2_r3_L8probe_...') and Cell 2 searches
the same folder, with one change, not in the tag: layer recompute back on (LAYER_CHECKPOINT = True, the default),
since Cell 6b-7 runs up to 32 steps per layer with gradients. The route-3 switches stay on, so the diagnostics read
the twin through its own integrator. Cell 6b-10 compares with its default GPT-2, W2 at 0.53B tokens, as on
SR2-NP-L8's 0.53B card.
"""
# SR2-NP-L8
REVERSE_CHANNEL = False
XI_GRAD_PATH = 'live'
LOWRANK_DAMPED_FLOW = True
PAIR_POTENTIAL = 'none'
LADDER_L = 8
# route 3, live operator (both as in the training run; LIVE_OPERATOR is the default)
LOWRANK_SERIES_FLOW = True
LOWRANK_SERIES_LIVE_OPERATOR = True
# diagnostics: layer recompute on (the training run had it off on the 80 GB card)
LAYER_CHECKPOINT = True
EVAL_LAYER_CHECKPOINT = True

EXPECT_VARIANT_TAG = ('xi5long_topk16_dt32da16_mh4_aniso_dcvt5x8_vtjoint_cgqk_norc_nophi_xilive_sr2_r3_L8probe_ob_untied_'
                      'wsd_e5c_plgate_rep0.05_fockreg0.005_g0.1_baoab_cfc_lowrank_lr0p0012_noattn')
