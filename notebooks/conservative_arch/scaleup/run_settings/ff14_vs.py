"""Cell 0 settings for FF14-VS (2026-12-31), for run_notebook_cells.py on colab_matched_gpt2_baseline_openwebtext.ipynb.

FF14-VS is FF14 at 0.53B tokens with one change: the number of steps the eight blocks are walked in is drawn at every
optimizer step, uniformly from 8, 12 and 16 (VARIABLE_STEP_COUNTS; Cell 0's comment gives the step). It is the
transformer partner of the conservative arms trained this way: the same three counts, the same uniform draw from a
generator of its own with the ladder's seed, the same 'hold' order of the layers, evaluation at eight steps. The
design, the readings and the calls TV1 to TV3 are in companion_notes/depth_ladder/Variable_Step_Transformer_Contrast.md.

FF14 is the parameter-matched transformer of Conservative_Parity_at_2B_Plan.md (section 4.1): 8 layers, width 384, 6
heads, feed-forward width 5,376, untied embeddings, 76,614,144 parameters; 32,500 steps of 32 sequences of 512 tokens;
peak rate 1.2e-3 on the ladder's WSD shape (warmup to step 1,625, stable to 21,125, cosine to LR_MIN = 6e-5). It
settled at 44.07. No parameter is added here and the initialisation is FF14's rule, which the switch does not touch.
The starting weights are NOT FF14's: the notebook builds the model in Cell 4 and seeds the random generator in
Cell 5, so every run starts from its own random weights. The cost at eight steps (TV1) therefore includes the
spread between two random starts, which has not been measured.

Data. OWT_CACHE_DIR names the ladder's token pool, the one FF14-2B read, so the run cannot fall back to another pool
or to tokenising. FF14 at 0.53B ran before this setting existed and read a pool found by Cell 2's search. Its
validation file was the ladder's (its best checkpoint reproduces its logged loss on that file and on no other;
Conservative_Parity_at_2B_Plan.md, "The 0.53B validation file"), so the evaluations here are on FF14's windows. Its
training file was not recorded: if it was the ladder's pool, the training batches here are FF14's, step for step (the
draw of the step count has its own generator); if not, the two runs are paired by the evaluation windows only. The
refinement probe reads the ladder's Cell 6b-7 batches from the same validation file, the tokens on which the
conservative models' penalties are read.

Memory. Cell 4 sizes the batch at 16 steps, the longest walk, and prints the peak. FF14's training memory was not
logged; a walk of 16 steps holds twice the block activations of FF14's. If 32 sequences do not fit, Cell 4 stops
(the matched-run guard) before any training: use a larger card.

Checkpoints: the final state at step 32,500 (model, AdamW state, batch sampler, step-count generator), which the
25,000-step grid does not reach and which the best checkpoint is only if the last evaluation is the best.

Readings while it runs: every 2,000 steps a line '>>> VS probe step N' with the perplexity at 8, 12, 16, 24 and 32
steps and the penalties in nats; every 200 steps the training loss by step count ('vs=[N8:... N12:... N16:...]').

Run with --cells 0,1,2,3,4,5,6 (this notebook's cells; the runner's default list is the ladder's).
"""
D_FF = 5376
TIE_EMBEDDINGS = False
LR = 1.2e-3
LR_SCHEDULE = 'wsd'
VARIABLE_STEP_COUNTS = (8, 12, 16)
BRANCH_CKPT_STEPS = [32_500]
OWT_CACHE_DIR = '/content/drive/MyDrive/semsimula_owt_gpt2/data'

EXPECT_VARIANT_TAG = '_d384_L8_h6_untied_ff5376_wsd_lr0p0012_vs8-12-16'
