"""Cell 0 settings for SR2-NP-NC (2026-12-28), for run_notebook_cells.py or by hand in a Colab session.

SR2-NP at 32,500 steps of 32 sequences of 512 tokens (0.53B tokens), from scratch, with one change: the context
channels have no content term (XI_CONTENT_ROUTE = False). Each channel is then a moving average with a learned
decay, w_j(t, s) proportional to alpha_j^(t - s), and the query and key maps are absent (184,320 parameters):
76,249,987 parameters against SR2-NP's 76,434,307. With no pair force either, nothing reads an earlier token by
content: the model's state at each layer is the moving averages, a state of fixed size, so it is a v0 simulator
by construction. One corner of the content term x pair force factorial; the other new corner is SR2-NC
(sr2_nc.py). Design and calls: companion_notes/pair_force_without_content/01_Design_and_Calls.md. The reference:
SR2-NP, settled 58.51.

Everything else is SR2-NP's Cell 0: its five changes from the defaults (REVERSE_CHANNEL, XI_GRAD_PATH,
LOWRANK_DAMPED_FLOW, LAYER_CHECKPOINT, PAIR_POTENTIAL), the seed (0), the training file, the validation file, the
schedule, learning rate and evaluation grid. With W_q at zero, SR2-NP's starting value, the channels with a
content term compute exactly these moving averages (debug/verify_xinc_build.py: SR2-NP's starting weights give
the same loss in this arm to 4.8e-07), so the two arms start from the same function, see the same batches in the
same order and the same evaluation batches at the same steps, and compare paired by step.

Checks at launch.
  - Dry run: the tag below (the part 'xinc' after 'nophi').
  - Cell 0 prints '[xi-content] OFF ...'; Cell 5b prints 'NO PAIR POTENTIAL', 'NO CONTENT TERM
    (XI_CONTENT_ROUTE=False)' and '76,249,987 parameters.'
  - Cell 5 prints 'batch=16 x accum=2 (eff=32)', as for SR2-NP. If it prints another split, a cell after it sets
    BATCH_SIZE, GRAD_ACCUM, EFFECTIVE_BATCH = 16, 2, 32 before Cell 6, or the comparison with SR2-NP is not paired.
  - Steps 50 and 100: ntp near SR2-NP's 7.6010 and 7.4381; a difference above 0.02 at step 50 means something
    else differs: stop for a decision.
  - Eval 500 near SR2-NP's 463.11 (within a few percent).

Card and time. SR2-NP ran on an A100 40 GB at about 0.75 s per step; about 6.5 hours is expected (the build check
measured this arm's CPU step at 0.96 of SR2-NP's).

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

EXPECT_VARIANT_TAG = ('xi5long_topk16_dt32da16_mh4_aniso_dcvt5x8_vtjoint_cgqk_norc_nophi_xinc_xilive_sr2_L2probe_ob_untied_'
                      'wsd_e5c_plgate_rep0.05_fockreg0.005_g0.1_baoab_cfc_lowrank_idt4_lr0p0012_noattn')
