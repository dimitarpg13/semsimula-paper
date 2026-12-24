"""Cell 0 settings for L8-PMX-K16-NP-2B (2026-12-23), for run_notebook_cells.py.

SR2-NP-L8-2B with the sixteen exact Poisson-mode wells of PMX-K16-NP added and nothing else changed: 130,000
steps of 32 sequences of 512 tokens (2.13B tokens), from scratch. The plan, the screen at step 25,000 and the
calls LW5 to LW8: companion_notes/depth_ladder/L8_PMX_K16_NP_at_2B_and_4B.md. The same model at 0.53B tokens:
L8_PMX_K16_NP_Wells_at_Depth.md (its section 2 lists the settings).

Settings. SR2-NP-L8's five changes from the defaults, PMX-K16-NP's two wells settings (POISSON_MODES = 16,
POISSON_WELLS_EXACT = True; POISSON_WELLS_EXACT_MODES keeps its default of 16), and SR2-NP-L8-2B's step count
and nine snapshots (Conservative_Parity_at_2B_Plan.md, section 8). The seed, the 2B-token pool, the validation
file and the evaluation grid are SR2-NP-L8-2B's, so the two runs see the same batches and the same evaluation
batches at the same steps, and the screen compares them paired by step.

Branch checkpoints. SR2-NP-L8-2B's 40,000 and 59,500, and 25,000 for the screen: a run that stops there can
resume from it. All three lie on the 500-step evaluation grid, so the saves leave the batches unchanged. The
4B continuation starts from step 82,500, which the notebook's 7,500-step grid keeps.

Card. A100 80 GB: no layer recompute in training, recompute during evaluation only. At 0.53B tokens the model
peaked at 55.5 GB in training and 60.0 GB in the evaluations with this pair of settings. On a 40 GB card set
LAYER_CHECKPOINT = True. The batch must stay 16 by 2 (Cell 5 prints 'Auto batch: 16 x accum=2').
"""
# SR2-NP-L8
REVERSE_CHANNEL = False
XI_GRAD_PATH = 'live'
LOWRANK_DAMPED_FLOW = True
PAIR_POTENTIAL = 'none'
LADDER_L = 8
# the sixteen exact wells of PMX-K16-NP
POISSON_MODES = 16
POISSON_WELLS_EXACT = True
# 2.13B tokens, as SR2-NP-L8-2B
LADDER_STEPS = 130_000
SNAPSHOT_STEPS = [6_500, 16_500, 32_500, 48_500, 65_000, 84_500, 97_500, 113_500, 130_000]
BRANCH_CKPT_STEPS = [25_000, 40_000, 59_500]
# A100 80 GB: no layer recompute in training, recompute during evaluation only
LAYER_CHECKPOINT = False
EVAL_LAYER_CHECKPOINT = True

EXPECT_VARIANT_TAG = ('xi5long_topk16_dt32da16_mh4_aniso_dcvt5x8_vtjoint_cgqk_norc_nophi_xilive_pm16_pmx16_sr2_st130000_'
                      'L8probe_ob_untied_wsd_e5c_plgate_rep0.05_fockreg0.005_g0.1_baoab_cfc_lowrank_lr0p0012_noattn')
