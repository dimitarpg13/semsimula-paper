"""Cell 0 settings for arm KB's relaunch on the corrected walk (2026-12-12), for run_notebook_cells.py.

SR2-NP-L8-LN0's Cell 0 (SR2-NP-L8's five changes from the notebook's defaults and the plain arm's two) and
arm KB's depth-knob settings (companion_notes/depth_ladder/The_Depth_Knob_Screen.md, §3), with the velocity
re-encoded (companion_notes/depth_ladder/The_Velocity_Across_a_Change_of_Step.md). Layer checkpointing is on:
the knob's fine walk needs it on any card. The tag below is arm KB's with 'vr' added, so the run has its own
folder, and Cell 1d stages SR2-NP-L8-LN0's step-22,500 checkpoint into it.
"""
# SR2-NP-L8
REVERSE_CHANNEL = False
XI_GRAD_PATH = 'live'
LOWRANK_DAMPED_FLOW = True
PAIR_POTENTIAL = 'none'
LADDER_L = 8
# SR2-NP-L8-LN0, the plain arm
LN_AFTER_STEP_LAYERS = (0,)
LN_READOUT = True
# arm KB, relaunched on the corrected walk
KNOB_FINE_COUNTS = (14,)
KNOB_BRANCH_STEP = 22_500
KNOB_KL_RAMP_STEPS = 1_000
KNOB_REENCODE_VELOCITY = True
LAYER_CHECKPOINT = True

EXPECT_VARIANT_TAG = ('xi5long_topk16_dt32da16_mh4_aniso_dcvt5x8_vtjoint_cgqk_norc_nophi_xilive_sr2_ln0_ro_'
                      'kb14c4-5w0p3b1r1000vr_L8probe_ob_untied_wsd_e5c_plgate_rep0.05_fockreg0.005_g0.1_'
                      'baoab_cfc_lowrank_lr0p0012_noattn')
