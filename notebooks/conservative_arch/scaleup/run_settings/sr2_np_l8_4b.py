"""Cell 0 settings for SR2-NP-L8-4B (2026-12-17), for run_notebook_cells.py.

SR2-NP-L8 at 260,000 steps of 32 sequences of 512 tokens (4.26B tokens) on a 4B-token pool, continued from
SR2-NP-L8-2B's full checkpoint at step 82,500 (model, AdamW state and batch sampler).

Why that checkpoint is a valid start. The learning rate is a function of the step and of the schedule's
length (Cell 6, lr_schedule). At 130,000 steps the stable phase ends at step 84,500; at 260,000 steps it ends
at 169,000. From step 82,500 to 84,500 both schedules hold the peak rate of 1.2e-3, so the 2B trunk at 82,500
is a point of this run's own schedule from there on. Only the history before it differs: the trunk warmed up
over 6,500 steps, this schedule would warm up over 13,000.

Staging. The step count is in the folder tag ('st260000'), so this run has its own folder, and Cell 2 searches
only that folder. Before Cell 2 runs, copy the trunk's checkpoint into it under this run's prefix:
  <2B folder>/checkpoints/<2B prefix>_step82500.pt  ->  <4B folder>/checkpoints/<4B prefix>_step82500.pt
82,500 is on the 7,500-step grid, so Cell 2 resumes from it as a periodic checkpoint. Copy no '_best' file: a
best checkpoint from a later step of the 2B run would win Cell 2's choice.

Data. The pool is 4B tokens: the 2B pool of every earlier run followed by 2B tokens of the OpenWebText documents
after it (debug/extend_owt_pool.py, openwebtext_train_4000M.npy), with the validation set cut out. The batches are
uniform random windows of the pool (data_module.get_batch): to step 82,500 the trunk drew them from the 2B pool,
from there on they come from the 4B pool. The run reads 4.26B tokens, about 1.06 passes over 4B, as the 2B run read
2.13B over 2B. The validation file is unchanged. The pool size is in the tag ('pool4000M').

The rest as SR2-NP-L8-2B (Conservative_Parity_at_2B_Plan.md, section 8): the five SR2-NP-L8 changes, the
snapshot grid at the same fractions of the run (those past 82,500), one branch checkpoint at the end of the
stable phase (the last step any longer run shares with this one), and the A100 80 GB card's checkpointing.
"""
# SR2-NP-L8
REVERSE_CHANNEL = False
XI_GRAD_PATH = 'live'
LOWRANK_DAMPED_FLOW = True
PAIR_POTENTIAL = 'none'
LADDER_L = 8
# 4.26B tokens, on the 4B pool
LADDER_STEPS = 260_000
OWT_TRAIN_TOKENS = 4_000_000_000
SNAPSHOT_STEPS = [97_000, 130_000, 169_000, 195_000, 227_000, 260_000]
BRANCH_CKPT_STEPS = [169_000]
# A100 80 GB: no layer recompute in training, recompute during evaluation only
LAYER_CHECKPOINT = False
EVAL_LAYER_CHECKPOINT = True

EXPECT_VARIANT_TAG = ('xi5long_topk16_dt32da16_mh4_aniso_dcvt5x8_vtjoint_cgqk_norc_nophi_xilive_sr2_st260000_pool4000M_'
                      'L8probe_ob_untied_wsd_e5c_plgate_rep0.05_fockreg0.005_g0.1_baoab_cfc_lowrank_lr0p0012_noattn')
