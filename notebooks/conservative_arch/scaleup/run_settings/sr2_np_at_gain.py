"""Cell 0 settings for SR2-NP-AT-G, SR2-NP-AT with a trained gain on the head (2026-12-26), for
run_notebook_cells.py or by hand in a Colab session.

SR2-NP-AT plus one trained number per token type. SR2-NP-AT is SR2-NP with its input embedding and output head
replaced by closed-form tables, frozen, each times a trained 384 by 384 map (spectral_tables.py): E = E0 A,
W = W0 B. Here the head also carries a gain g, a vector of 50,257 numbers started at 1:

    W = diag(g) W0 B        logit_y = g_y z_y + b_y

with z_y the logit SR2-NP-AT's head gives type y and b the output bias. With the two maps alone no trained
number acts on a single token type after the head except the bias; the gain frees the length of each head row
and leaves its direction to the table. The model has 38,182,100 parameters against SR2-NP-AT's 38,131,843 and
SR2-NP's 76,434,307. At g = 1 it is SR2-NP-AT, so the two runs start as the same function. Form, checks and
the calls TG1 to TG4 (confirmed 2026-12-26): companion_notes/productization/analytic_tables/10_A_Trained_Gain_On_The_Output_Side.md. The references:
SR2-NP-AT (07_The_Frozen_Tables_Arm.md) and SR2-NP, settled 58.51 (Stage3_SR2_Without_Pair_Force.md).

Everything else is SR2-NP's Cell 0: the same five changes from the defaults, the same seed (0), the same
2B-token pool and validation file, the same schedule, learning rate and evaluation grid. So the three runs see
the same batches in the same order and the same evaluation batches at the same steps, and compare paired by step.

The gain in the optimizer. Its name is lm_head.gain, so it falls in the clip group 'lm_head' with the head's
map. It is a vector, so Cell 6's NO_DECAY_1D keeps it out of weight decay, which would pull it to 0, not to 1.

The tables file is SR2-NP-AT's: spectral_tables_owt_a1_r384.npz (155 MB) in the notebook's DATA_DIR. Cell 5
compares the SHA-256 of both tables with Cell 0's and stops on a mismatch or a missing file.

Checks at launch.
  - Cell 0 prints "[tables] ANALYTIC_TABLES='spectral_gain' ..." and "[tables]   plus lm_head.gain: ...".
    Cell 5 prints '[tables] FROZEN spectral tables ...', '76,434,307 -> 38,182,100 parameters' and
    '[tables]   trained: lm_head.gain (50257,), at 1: ...'.
  - Cell 5 prints 'batch=16 x accum=2 (eff=32)', as for SR2-NP and SR2-NP-AT. If it prints another split, a
    cell after it sets BATCH_SIZE, GRAD_ACCUM, EFFECTIVE_BATCH = 16, 2, 32 before Cell 6, or the per-microbatch
    clip and the paired comparison no longer hold.
  - Cell 6 prints '[clip-report] on'. Every 50 steps the log has a '[gain]' line under '[clip]' and '[maps]':
    how far the gain has moved from 1, its smallest value, 5% point, median, 95% point and largest value, and
    its correlation over the token types with the output bias.
  - The first logged training loss is near 6.2, as for SR2-NP-AT.
  - The '[gain]' line in the first few hundred steps: 'moved' grows by about the learning rate per step while
    the optimizer's steps are all of one size (0.0036 after three steps on the CPU). A smallest value near 0 or
    below, or a largest value that keeps growing beside a spike of the loss, would be a reason to stop for a
    decision.
  - Steps 500 and 1,000: the loss is below the loss at step 0; if it is not, stop.

About 5.7 hours on an A100 at SR2-NP-AT's 0.63 s per step. Run with --cells 0,1,1b,1c,1d,2,3,4,5,5b,6.
"""
# SR2-NP
REVERSE_CHANNEL = False
XI_GRAD_PATH = 'live'
LOWRANK_DAMPED_FLOW = True
LAYER_CHECKPOINT = False
PAIR_POTENTIAL = 'none'
# frozen spectral tables, each times a trained map, plus a trained gain per token type on the head
ANALYTIC_TABLES = 'spectral_gain'

EXPECT_VARIANT_TAG = ('xi5long_topk16_dt32da16_mh4_aniso_dcvt5x8_vtjoint_cgqk_norc_nophi_xilive_sr2_L2probe_ob_atgain_'
                      'wsd_e5c_plgate_rep0.05_fockreg0.005_g0.1_baoab_cfc_lowrank_idt4_lr0p0012_noattn')
