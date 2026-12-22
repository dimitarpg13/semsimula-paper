"""Cell 0 settings for SR2-NP-L8-r3 (2026-12-21), for run_notebook_cells.py: the route-3 twin of SR2-NP-L8.

SR2-NP-L8 at 32,500 steps of 32 sequences of 512 tokens (0.53B tokens), from scratch, with one change: the
low-rank part of each layer's flow comes from the Taylor series on the 32-dimensional factor space
(cfc_baoab.lowrank_series_damped_substep) instead of the per-token batched float64 SVD. The operator is live,
so autograd differentiates the series and the gradient is the exact gradient of the route-3 forward pass
(tag 'r3'; 'r3d' would detach it). Design and checks: companion_notes/productization/route3_design/;
why a twin, and why at eight layers and 0.53B tokens: Training_Step_Optimization_Roadmap.md, sections 4 and 5.

Everything else is SR2-NP-L8's Cell 0: the same five changes from the defaults, the same seed (0), the same
2B-token pool and validation file, the same schedule and evaluation grid. So the twin and SR2-NP-L8 see the same
batches in the same order, and the same evaluation batches at the same steps, and differ only in the integrator.

Layer checkpointing changes no arithmetic (checked bit-identical with the switch on, route3_design file 6,
section 6.1); it is a memory setting. Off fits an 80 GB card (the 4B run holds about 45 GB reserved at the same
micro-batch); on a 40 GB card set LAYER_CHECKPOINT = True.

The monitor: semsimula-diag 592168c (2026-12-21) carries the resonance hook on the series substep; Colab
clones it fresh each session. Cell 6 prints the series' convergence statistic as 'r3tail=' and warns above 1e-6.
"""
# SR2-NP-L8
REVERSE_CHANNEL = False
XI_GRAD_PATH = 'live'
LOWRANK_DAMPED_FLOW = True
PAIR_POTENTIAL = 'none'
LADDER_L = 8
# route 3, live operator
LOWRANK_SERIES_FLOW = True
LOWRANK_SERIES_LIVE_OPERATOR = True
# A100 80 GB: no layer recompute in training, recompute during evaluation only
LAYER_CHECKPOINT = False
EVAL_LAYER_CHECKPOINT = True

EXPECT_VARIANT_TAG = ('xi5long_topk16_dt32da16_mh4_aniso_dcvt5x8_vtjoint_cgqk_norc_nophi_xilive_sr2_r3_L8probe_ob_untied_'
                      'wsd_e5c_plgate_rep0.05_fockreg0.005_g0.1_baoab_cfc_lowrank_lr0p0012_noattn')
