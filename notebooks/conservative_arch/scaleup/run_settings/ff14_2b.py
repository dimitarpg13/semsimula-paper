"""Cell 0 settings for FF14-2B (2026-12-22), for run_notebook_cells.py on colab_matched_gpt2_baseline_openwebtext.ipynb.

FF14 is the parameter-matched transformer of Conservative_Parity_at_2B_Plan.md (section 4.1): GPT-2 at 8 layers and
width 384 (6 heads of 64) whose feed-forward layers are 5,376 wide (14 times the width, against the usual 4), with
untied embeddings, 76,614,144 parameters (1.0003 times SR2-NP-L8 untied). The recipe is W2's, as for FF14 at 0.53B
tokens (settled 44.07, 2026-11-29): peak rate 1.2e-3, the ladder's WSD shape (warmup to 5%, stable to 65%, cosine to
LR_MIN = 6e-5). This run is the same model at 130,000 steps of 32 sequences of 512 tokens (2.13B tokens), the length
of SR2-NP-L8-2B: warmup to step 6,500, stable to 84,500, decay to 130,000, as in that run.

Data. OWT_CACHE_DIR names the ladder's token pool, the one SR2-NP-L8-2B read: openwebtext_train_2000M.npy (2B
tokens) and openwebtext_val_2M.npy (md5 a4e8b4af...). Cell 2 reads both in place and stops if either is missing, so
the run cannot fall back to another pool on Drive or to tokenising. Each batch is 32 uniform random windows of the
pool; the run reads it about 1.06 times, as SR2-NP-L8-2B did.

Branch checkpoints. Full checkpoints (model, AdamW state, batch sampler, best so far) at the steps below, named
gpt2_baseline_step{N}_branch.pt, kept for good:
  21,125, 40,000, 59,500  the decay branches of the plan's section 4.2 (0.53B, 1.01B, 1.50B tokens): from step b a
                          branch decays to b / 0.65 steps. 21,125 is optional (a separate FF14 at 0.53B exists) but
                          costs one file, and it cannot be saved after the run passes it;
  82,500                  where SR2-NP-L8-4B continued SR2-NP-L8-2B, so FF14-4B can continue from the same step;
  84,500                  the end of the stable phase, the last step a longer run shares with this one;
  130,000                 the final state: the run writes no periodic checkpoint there (25,000 does not divide it),
                          and the best checkpoint is the final one only if the last evaluation is the best.
A run continued from one of them (a branch, or FF14-4B) gets the file copied into its own checkpoint folder as
gpt2_baseline_latest.pt, and Cell 5 resumes from it. A branch to 32,500 steps would resolve to FF14 at 0.53B's
folder (the same tag): it needs a tag part of its own before it runs.

Run with --cells 0,1,2,3,4,5,6 (this notebook's cells; the runner's default list is the ladder's).
"""
D_FF = 5376
TIE_EMBEDDINGS = False
LR = 1.2e-3
LR_SCHEDULE = 'wsd'
TOTAL_STEPS = 130_000
BRANCH_CKPT_STEPS = [21_125, 40_000, 59_500, 82_500, 84_500, 130_000]
OWT_CACHE_DIR = '/content/drive/MyDrive/semsimula_owt_gpt2/data'

EXPECT_VARIANT_TAG = '_d384_L8_h6_untied_ff5376_wsd_lr0p0012_st130000'
