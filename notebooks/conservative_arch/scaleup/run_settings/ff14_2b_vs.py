"""Cell 0 settings for FF14-2B-VS (2026-12-31), for run_notebook_cells.py on colab_matched_gpt2_baseline_openwebtext.ipynb.

Not to be launched before its calls are set: they are proposed after FF14-VS (run_settings/ff14_vs.py) is read
(companion_notes/depth_ladder/Variable_Step_Transformer_Contrast.md, section 9).

FF14-2B-VS is FF14-2B (run_settings/ff14_2b.py) with one change: the number of steps the eight blocks are walked in is
drawn at every optimizer step, uniformly from 8, 12 and 16, from the first step. It is the like-for-like partner of
SR2-NP-L8-2B-VS (run_settings/sr2_np_l8_2b_vs.py): the same pool, 130,000 steps of 32 sequences of 512 tokens, the
same schedule (warmup to step 6,500, stable to 84,500, decay to 130,000), the same three counts, and the same sequence
of drawn counts, since both notebooks draw from a generator seeded SEED + 4,000,000 with SEED = 0. Each is read
against its own model trained at eight steps (FF14-2B, settled 37.22; SR2-NP-L8-2B, 38.90).

Data. The ladder's pool, as FF14-2B, read in place. FF14-2B read the same named pool, so the training batches and the
evaluation windows here are FF14-2B's, step for step.

Branch checkpoints: FF14-2B's steps, and 75,000, the step at which the conservative branch probe left its trunk, as
in SR2-NP-L8-2B-VS's list.

Run with --cells 0,1,2,3,4,5,6.
"""
D_FF = 5376
TIE_EMBEDDINGS = False
LR = 1.2e-3
LR_SCHEDULE = 'wsd'
TOTAL_STEPS = 130_000
VARIABLE_STEP_COUNTS = (8, 12, 16)
BRANCH_CKPT_STEPS = [21_125, 40_000, 59_500, 75_000, 82_500, 84_500, 130_000]
OWT_CACHE_DIR = '/content/drive/MyDrive/semsimula_owt_gpt2/data'

EXPECT_VARIANT_TAG = '_d384_L8_h6_untied_ff5376_wsd_lr0p0012_st130000_vs8-12-16'
