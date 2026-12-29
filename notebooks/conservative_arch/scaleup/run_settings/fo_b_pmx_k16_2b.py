"""Cell 0 settings for FO-b-PMX-K16-2B (2026-12-28), for run_notebook_cells.py or by hand in a Colab session.

PMX-K16-2B trained as a true first-order gradient flow, and nothing else changed: two layers, the pair force,
sixteen exact Poisson-mode wells, 130,000 steps of 32 sequences of 512 tokens (2.13B tokens), from scratch. It is
PMX-K16-2B's first-order twin, and the fourth corner of the comparison of order by wells at 2.13B tokens (SR2-2B,
FO-b-2B, PMX-K16-2B, this run). The plan and the calls:
companion_notes/depth_ladder/FO_b_PMX_K16_at_2B_Two_Layers.md. The same model at 0.53B tokens: FO-b-PMX-K16
(protocol name FO-b-PM16-PMX16; settled 53.73, against PMX-K16's 54.24), First_vs_Second_Order_Series.md,
section 9. The reference: PMX-K16-2B (settled 43.34), PMX_K16_at_2B_Two_Layers.md, section 8.

Settings. PMX-K16-2B's settings (run_settings/pmx_k16_l2_2b.py) with FIRST_ORDER_OVERDAMPED = True added, as
FO-b-PMX-K16 is PMX-K16 with that switch at 0.53B tokens: SR2's six changes from the defaults (REVERSE_CHANNEL,
VPHI_GRAD_PATH, XI_GRAD_PATH, LOWRANK_DAMPED_FLOW, VPHI_ANALYTIC_FORCE, LAYER_CHECKPOINT), PMX-K16's two wells
settings (POISSON_MODES = 16, POISSON_WELLS_EXACT = True; POISSON_WELLS_EXACT_MODES keeps its default of 16), the
first-order switch (the stiff modes and the wells relax exactly, every other force takes the gradient step, no
velocity; no parameter is added and gamma is unused), and SR2-2B's step count and nine snapshots. The seed (0),
the 2B-token pool, the validation file, the learning rate and the evaluation grid are PMX-K16-2B's, so the two
runs see the same batches and the same evaluation batches at the same steps, and compare paired by step.

Card. A100 80 GB: no layer recompute in training, recompute during evaluation only (no change of arithmetic; a
memory setting). PMX-K16-2B ran on a rented A100 80 GB with a training batch of 16 by 2, a training peak of
35.8 GB and an evaluation peak of 18.6 GB; without a velocity this arm needs no more. On a 40 GB card set
LAYER_CHECKPOINT = True. The batch must stay 16 by 2: if Cell 5 prints anything but 'Auto batch: 16 x accum=2',
a cell after it sets BATCH_SIZE, GRAD_ACCUM, EFFECTIVE_BATCH = 16, 2, 32 before Cell 6, or the evaluations are
no longer paired with PMX-K16-2B's.

Sessions. About 1.3 s per step expected (PMX-K16-2B ran at 1.33 with evaluations on the same card), about 47
hours: one run on a rented A100, or three Colab sessions. Each session resumes from the newest checkpoint with
the optimizer and batch sampler restored; the safety autosave before a session's 24-hour limit covers the gap.

Run with --cells 0,1,1b,1c,1d,2,3,4,5,5b,6.
"""
# SR2
REVERSE_CHANNEL = False
VPHI_GRAD_PATH = 'live'
XI_GRAD_PATH = 'live'
LOWRANK_DAMPED_FLOW = True
VPHI_ANALYTIC_FORCE = True
LAYER_CHECKPOINT = False
# the sixteen exact wells of PMX-K16
POISSON_MODES = 16
POISSON_WELLS_EXACT = True
# first order, as FO-b-PMX-K16
FIRST_ORDER_OVERDAMPED = True
# 2.13B tokens, as SR2-2B
LADDER_STEPS = 130_000
SNAPSHOT_STEPS = [6_500, 16_500, 32_500, 48_500, 65_000, 84_500, 97_500, 113_500, 130_000]
# A100 80 GB: recompute during evaluation only
EVAL_LAYER_CHECKPOINT = True

EXPECT_VARIANT_TAG = ('xi5long_topk16_dt32da16_mh4_aniso_dcvt5x8_vtjoint_cgqk_norc_vplive_xilive_pm16_pmx16_sr2_fob_st130000_'
                      'L2probe_ob_untied_wsd_e5c_plgate_rep0.05_fockreg0.005_g0.1_baoab_cfc_lowrank_idt4_lr0p0012_noattn')
