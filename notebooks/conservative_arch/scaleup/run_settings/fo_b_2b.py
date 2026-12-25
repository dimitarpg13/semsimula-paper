"""Cell 0 settings for FO-b-2B (2026-12-25), for run_notebook_cells.py or by hand in a Colab session.

SR2-2B trained as a true first-order gradient flow, and nothing else changed: two layers, 130,000 steps of 32
sequences of 512 tokens (2.13B tokens), from scratch. It is SR2-2B's first-order twin, registered with the 2B
series on 2026-10-22 (calls TL3, TL5 and TL6): Two_Billion_Token_Runs.md, section 2. The plan:
companion_notes/depth_ladder/FO_b_at_2B_Two_Layers.md. The same model at 0.53B tokens: FO-b-OWT (settled 61.16,
against SR2's 58.32), First_vs_Second_Order_Series.md. The reference: SR2-2B (settled 48.58),
Two_Billion_Token_Runs.md, sections 3 and 4.

Settings. SR2's six changes from the defaults (REVERSE_CHANNEL, VPHI_GRAD_PATH, XI_GRAD_PATH, LOWRANK_DAMPED_FLOW,
VPHI_ANALYTIC_FORCE, LAYER_CHECKPOINT), FIRST_ORDER_OVERDAMPED = True as in FO-b-OWT (the stiff modes relax
exactly, every other force takes the gradient step, no velocity; no parameter is added and gamma is unused), and
SR2-2B's step count and nine snapshots. The seed (0), the 2B-token pool, the validation file, the learning rate
and the evaluation grid are SR2-2B's, so the two runs see the same batches and the same evaluation batches at the
same steps, and compare paired by step.

Card. A100 80 GB: no layer recompute in training, recompute during evaluation only (no change of arithmetic; a
memory setting). SR2-2B ran on an A100 80 GB with a training batch of 16 by 2 and an evaluation peak of 46 GB;
without a velocity this arm needs no more. On a 40 GB card set LAYER_CHECKPOINT = True. The batch must stay 16 by
2: if Cell 5 prints anything but 'Auto batch: 16 x accum=2', a cell after it sets BATCH_SIZE, GRAD_ACCUM,
EFFECTIVE_BATCH = 16, 2, 32 before Cell 6, or the evaluations are no longer paired with SR2-2B's.

Sessions. About 1.1 s per step expected (SR2-2B's 1.096 with evaluations; FO-b-OWT ran at 1.055), about 40 hours:
two Colab sessions, or one run on a rented A100. Each session resumes from the newest checkpoint with the
optimizer and batch sampler restored; the safety autosave before a session's 24-hour limit covers the gap.

Run with --cells 0,1,1b,1c,1d,2,3,4,5,5b,6.
"""
# SR2
REVERSE_CHANNEL = False
VPHI_GRAD_PATH = 'live'
XI_GRAD_PATH = 'live'
LOWRANK_DAMPED_FLOW = True
VPHI_ANALYTIC_FORCE = True
LAYER_CHECKPOINT = False
# first order, as FO-b-OWT
FIRST_ORDER_OVERDAMPED = True
# 2.13B tokens, as SR2-2B
LADDER_STEPS = 130_000
SNAPSHOT_STEPS = [6_500, 16_500, 32_500, 48_500, 65_000, 84_500, 97_500, 113_500, 130_000]
# A100 80 GB: recompute during evaluation only
EVAL_LAYER_CHECKPOINT = True

EXPECT_VARIANT_TAG = ('xi5long_topk16_dt32da16_mh4_aniso_dcvt5x8_vtjoint_cgqk_norc_vplive_xilive_sr2_fob_st130000_'
                      'L2probe_ob_untied_wsd_e5c_plgate_rep0.05_fockreg0.005_g0.1_baoab_cfc_lowrank_idt4_lr0p0012_noattn')
