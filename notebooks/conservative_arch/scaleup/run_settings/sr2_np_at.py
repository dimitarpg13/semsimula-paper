"""Cell 0 settings for SR2-NP-AT (2026-12-26), for run_notebook_cells.py or by hand in a Colab session.

SR2-NP at 32,500 steps of 32 sequences of 512 tokens (0.53B tokens), from scratch, with one change: the input
embedding and the output head are not trained tables. Each is a closed-form table computed from next-token pair
counts, frozen, times a trained 384 by 384 map that starts at the identity (spectral_tables.py):
E = E0 A, W = W0 B. The model has 38,131,843 parameters against SR2-NP's 76,434,307. Setup, design readings and
the calls SF1 to SF4 (confirmed 2026-12-26): companion_notes/productization/analytic_tables/07_The_Frozen_Tables_Arm.md.
The reference: SR2-NP, settled 58.51 (Stage3_SR2_Without_Pair_Force.md).

Everything else is SR2-NP's Cell 0: the same five changes from the defaults, the same seed (0), the same
2B-token pool and validation file, the same schedule, learning rate and evaluation grid. So the two runs see the
same batches in the same order and the same evaluation batches at the same steps, and compare paired by step.

The tables file. spectral_tables_owt_a1_r384.npz (155 MB), written by debug/analytic_tables.py (stage arm), must
be in the notebook's DATA_DIR, the shared OpenWebText data folder that holds the token pool. Cell 5 compares the
SHA-256 of both tables with Cell 0's and stops on a mismatch or a missing file. The file holds statistics of the
corpus and no text.

Checks at launch.
  - Cell 0 prints '[tables] ANALYTIC_TABLES='spectral' ...'; Cell 5 prints '[tables] FROZEN spectral tables ...'
    and '76,434,307 -> 38,131,843 parameters'.
  - Cell 5 prints 'batch=16 x accum=2 (eff=32)', as for SR2-NP. The arm holds 38.3M fewer parameters, so the
    batch-size probe has more room: if it prints another split, a cell after it sets
    BATCH_SIZE, GRAD_ACCUM, EFFECTIVE_BATCH = 16, 2, 32 before Cell 6, or the per-microbatch clip and the paired
    comparison with SR2-NP no longer hold.
  - The first logged training loss is near 6.2, not 7.6.
  - Step 50: the largest clip group. A group pinned at its threshold (0.6 for 'E': twice the per-microbatch 0.3)
    means the clip acts on a map as it never acted on the table; stop there for a decision.
  - Steps 500 and 1,000: the loss is below the loss at step 0; if it is not, stop.

About 6.6 hours on an A100 at SR2-NP's 0.74 s per step. Run with --cells 0,1,1b,1c,1d,2,3,4,5,5b,6.
"""
# SR2-NP
REVERSE_CHANNEL = False
XI_GRAD_PATH = 'live'
LOWRANK_DAMPED_FLOW = True
LAYER_CHECKPOINT = False
PAIR_POTENTIAL = 'none'
# frozen spectral tables, each times a trained map
ANALYTIC_TABLES = 'spectral'

EXPECT_VARIANT_TAG = ('xi5long_topk16_dt32da16_mh4_aniso_dcvt5x8_vtjoint_cgqk_norc_nophi_xilive_sr2_L2probe_ob_atspec_'
                      'wsd_e5c_plgate_rep0.05_fockreg0.005_g0.1_baoab_cfc_lowrank_idt4_lr0p0012_noattn')
