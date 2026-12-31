"""Cell 0 settings for SR2-NP-L8-2B-VS (2026-12-31), for run_notebook_cells.py or by hand in a Colab session.

SR2-NP-L8 trained at several step counts from the first step, on 2.13B tokens of OpenWebText: 130,000 steps of
32 sequences of 512 tokens, from scratch. It is SR2-NP-L8-2B's Cell 0 with VARIABLE_STEP_COUNTS = (8, 12, 16):
every optimizer step draws the number of layer steps N from 8, 12 and 16 and walks N steps of 8 / N over the same
total time of 8; step j uses trained layer min(8 j // N, 7). The evaluations run at N = 8. The branch probe
trained this way from the trunk's step 75,000 to step 84,500 only
(companion_notes/depth_ladder/The_Variable_Step_Branch_Probe.md); this arm does so for the whole run. Plan:
companion_notes/depth_ladder/Conservative_Parity_at_2B_Plan.md, section 4.3.

Everything else is SR2-NP-L8-2B's Cell 0: the seed (0), the 2B-token pool, the validation file, the schedule,
learning rate, evaluation grid and snapshot steps. The draw of N has its own generator, so the arm sees the
trunk's batches in the trunk's order and the same evaluation batches at the same steps: the two compare paired
by step at N = 8. Both start from the same weights.

Its own folder. Without RUN_TAG_NOTE the tag would be the branch probe's ('...sr2_vs8-12-16_st130000...'), the
run would land in the probe's folder, and Cell 2 would resume from the probe's checkpoints instead of starting at
step 0. RUN_TAG_NOTE = 'fs' (from scratch) adds a part after the 'vs' part.

Card. A100 80 GB with LAYER_CHECKPOINT = True: a step at N = 16 holds twice the activations of a step at N = 8,
about 86 GB at 16 sequences without the recompute. The branch probe measured 5.69 s per step this way, the
evaluations and the refinement probe every 2,000 steps included: about 205 hours for 130,000 steps. The batch
must stay 16 by 2 (Cell 5 prints 'Auto batch: 16 x accum=2'); the batch probe measures a step at N = 8.

Checks at launch.
  - Dry run: the tag below ('vs8-12-16_fs' after 'sr2', then 'st130000_L8probe').
  - Cell 0 prints '[SR4a] VARIABLE_STEP_COUNTS=(8, 12, 16) ...'; Cell 5b prints 'NO PAIR POTENTIAL' and
    '76,594,057 parameters.'
  - Cell 2 finds no checkpoint and starts from scratch. If it prints 'Resuming from', stop: the folder is not
    this arm's.
  - Step 50: the learning rate is 9.23e-06, as in the trunk, whose warm-up is the same.
  - The first evaluations, at N = 8, against the trunk's at the same steps (its training log).

Run with --cells 0,1,1b,1c,1d,2,3,4,5,5b,6.
"""
# SR2-NP-L8
REVERSE_CHANNEL = False
XI_GRAD_PATH = 'live'
LOWRANK_DAMPED_FLOW = True
PAIR_POTENTIAL = 'none'
LADDER_L = 8
# 2.13B tokens, the trunk's snapshots, and full checkpoints at the steps the trunk was branched from
LADDER_STEPS = 130_000
SNAPSHOT_STEPS = [6_500, 16_500, 32_500, 48_500, 65_000, 84_500, 97_500, 113_500, 130_000]
BRANCH_CKPT_STEPS = [40_000, 59_500, 75_000, 82_500]
# several step counts from the first step, in a folder of its own
VARIABLE_STEP_COUNTS = (8, 12, 16)
RUN_TAG_NOTE = 'fs'
# a step at N = 16 does not fit 80 GB without the recompute
LAYER_CHECKPOINT = True
EVAL_LAYER_CHECKPOINT = True

EXPECT_VARIANT_TAG = ('xi5long_topk16_dt32da16_mh4_aniso_dcvt5x8_vtjoint_cgqk_norc_nophi_xilive_sr2_vs8-12-16_fs_'
                      'st130000_L8probe_ob_untied_wsd_e5c_plgate_rep0.05_fockreg0.005_g0.1_baoab_cfc_lowrank_lr0p0012_noattn')
