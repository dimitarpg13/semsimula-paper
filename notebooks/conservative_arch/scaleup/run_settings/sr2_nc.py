"""Cell 0 settings for SR2-NC (2026-12-28), for run_notebook_cells.py or by hand in a Colab session.

SR2 at 32,500 steps of 32 sequences of 512 tokens (0.53B tokens), from scratch, with one change: the context
channels have no content term (XI_CONTENT_ROUTE = False). Each channel is then a moving average with a learned
decay, w_j(t, s) proportional to alpha_j^(t - s), and the query and key maps are absent (184,320 parameters):
76,387,790 parameters against SR2's 76,572,110. The pair force (top 16 sources, routed) stays, so it is the
model's only read of earlier tokens addressed by content. One corner of the content term x pair force factorial;
the other new corner is SR2-NP-NC (sr2_np_nc.py). Design and calls:
companion_notes/pair_force_without_content/01_Design_and_Calls.md. The reference: SR2, settled 58.32.

Everything else is SR2's Cell 0: its six changes from the defaults (REVERSE_CHANNEL, VPHI_GRAD_PATH, XI_GRAD_PATH,
LOWRANK_DAMPED_FLOW, VPHI_ANALYTIC_FORCE, LAYER_CHECKPOINT), the seed (0), the schedule, learning rate and
evaluation grid. The training file is the one rebuilt on 2026-11-12, which SR2-NP also read (SR2 read the file
before it, with evidence that the draws are the same: Well_Screen_and_Precision.md). With W_q at zero, SR2's starting value, the
channels with a content term compute exactly these moving averages (debug/verify_xinc_build.py: SR2's starting
weights give the same loss in this arm to 0.00e+00), so the two arms start from the same function and see the
same batches.

Checks at launch.
  - Dry run: the tag below (the part 'xinc' after 'norc').
  - Cell 0 prints '[xi-content] OFF ...'; Cell 5b prints 'NO CONTENT TERM (XI_CONTENT_ROUTE=False)' and
    '76,387,790 parameters.'
  - Cell 5 prints 'batch=16 x accum=2 (eff=32)', as for SR2. If it prints another split, a cell after it sets
    BATCH_SIZE, GRAD_ACCUM, EFFECTIVE_BATCH = 16, 2, 32 before Cell 6, or the comparison with SR2 is not paired.
  - Steps 50 and 100: ntp near SR2's 7.6064 and 7.4470. SR2's W_q has barely left zero by then, so the two arms
    still compute nearly the same function; a difference above 0.02 at step 50 means something else differs:
    stop for a decision.
  - Eval 500 near SR2's 461.81 (within a few percent).

Card and time. SR2 ran on an A100 80 GB (evaluation peak 22.6 GB) in 15.6 hours (1.73 s per step); SR2-2B ran
later on the same card at 1.05 s per step, with the code as it is now, so about 9.5 hours is expected (the build
check measured this arm's CPU step at 0.96 of SR2's). On a 40 GB card add VPHI_FORCE_CHECKPOINT = True (the pair
force recomputed in the backward; same arithmetic, not in the tag): without it, Cell 5's probe on that card put
batch 16 over its budget for SR2-P-TE and fell back to 8 x 4, which breaks the pairing; with it SR2-P-TE ran
16 x 2 in 12.2 hours (training peak 25.0 GB). LAYER_CHECKPOINT = True also fits, but recomputes every layer
and is slower, about 14 to 15 hours.

Run with --cells 0,1,1b,1c,1d,2,3,4,5,5b,6.
"""
# SR2
REVERSE_CHANNEL = False
VPHI_GRAD_PATH = 'live'
XI_GRAD_PATH = 'live'
LOWRANK_DAMPED_FLOW = True
VPHI_ANALYTIC_FORCE = True
LAYER_CHECKPOINT = False
# no content term in the context channels
XI_CONTENT_ROUTE = False

EXPECT_VARIANT_TAG = ('xi5long_topk16_dt32da16_mh4_aniso_dcvt5x8_vtjoint_cgqk_norc_xinc_vplive_xilive_sr2_L2probe_ob_untied_'
                      'wsd_e5c_plgate_rep0.05_fockreg0.005_g0.1_baoab_cfc_lowrank_idt4_lr0p0012_noattn')
