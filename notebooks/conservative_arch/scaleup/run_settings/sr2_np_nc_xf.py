"""Cell 0 settings for SR2-NP-NC-XF (2026-12-28), for run_notebook_cells.py or by hand in a Colab session.

SR2-NP-NC at 32,500 steps of 32 sequences of 512 tokens (0.53B tokens), from scratch, with one change: the pair
slot, empty in SR2-NP-NC, holds a conservative attention, G3''s exchange field. Its force on token t is
sum over s < t of alpha(t, s) U^T W_v h_s / sqrt(48), per head: routing weights alpha from a softmax over
query-key cosines times a learned per-head scale (capped at 100), computed from the token states and held fixed
in the gradient, and a learned map of the source. It is the xi-routed conservative attention class (Family A of
Content_Addressed_Context_Routing.md) with routing from the states, as G3', XRB-F and G3 trained it:
LADDER_MECHANISM = 'attention_potential', RELAX_GRAD_PATH = 'live' (the same force, written out so the loss
reaches the routing and the sources; the detached form trains in the starved class), RELAX_ATTN_QK_NORM = True,
RELAX_FIELD_CLIP = 0.3, and the notebook's defaults of 8 heads of key and value width 48 and a gate fixed at 1.
The context channels have no content term (XI_CONTENT_ROUTE = False) and there is no routed pair force, so the
exchange field is the model's only read of the past by content. Design and calls (XF1 to XF5, confirmed 2026-12-28):
companion_notes/pair_force_without_content/03_Conservative_Attention_Arm.md. The twin: SR2-NP-NC.

Everything else is SR2-NP-NC's Cell 0, the seed (0), the training and validation files, the schedule, learning
rate and evaluation grid. The two arms see the same batches in the same order and the same evaluation batches
at the same steps. They do not start from the same weights: the field's random draws come first in the seed's
stream, so 11 of the 32 tensors the arms share start differently (debug/verify_nc_exchange_build.py; starting
loss +7.9e-04 against the twin's), as for XRB-F against F3.1.

Checks at launch.
  - Dry run: the tag below ('xinc' and 'rglive' after 'nophi', 'rfqk_rfclip0p3' before 'sr2', 'attnpot' last).
  - Cell 5b prints 'NO PAIR POTENTIAL', 'NO CONTENT TERM (XI_CONTENT_ROUTE=False)' and '76,839,819 parameters.'
  - Cell 5 prints 'batch=16 x accum=2 (eff=32)', as for SR2-NP-NC. If it prints another split, a cell after it
    sets BATCH_SIZE, GRAD_ACCUM, EFFECTIVE_BATCH = 16, 2, 32 before Cell 6.
  - Step 50: ntp near SR2-NP-NC's (SR2-NP's 7.6010 until SR2-NP-NC has run); the field acts from step 0, so a
    small difference is expected, a difference above 0.05 means something else differs: stop for a decision.

Card and time. The build check measured the CPU step at 1.07 times SR2-NP-NC's and 0.9 GiB more saved for the
backward at 16 sequences (11.2 GiB in all). SR2-NP ran on an A100 40 GB at about 0.75 s per step: about 7 hours
is expected, with no memory switch.

Run with --cells 0,1,1b,1c,1d,2,3,4,5,5b,6.
"""
# SR2-NP
REVERSE_CHANNEL = False
XI_GRAD_PATH = 'live'
LOWRANK_DAMPED_FLOW = True
LAYER_CHECKPOINT = False
PAIR_POTENTIAL = 'none'
# no content term in the context channels
XI_CONTENT_ROUTE = False
# G3''s exchange field: conservative attention, routing from the states
LADDER_MECHANISM = 'attention_potential'
RELAX_GRAD_PATH = 'live'
RELAX_ATTN_QK_NORM = True
RELAX_FIELD_CLIP = 0.3

EXPECT_VARIANT_TAG = ('xi5long_topk16_dt32da16_mh4_aniso_dcvt5x8_vtjoint_cgqk_norc_nophi_xinc_rglive_xilive_rfqk_rfclip0p3_'
                      'sr2_L2probe_ob_untied_wsd_e5c_plgate_rep0.05_fockreg0.005_g0.1_baoab_cfc_lowrank_idt4_lr0p0012_attnpot')
