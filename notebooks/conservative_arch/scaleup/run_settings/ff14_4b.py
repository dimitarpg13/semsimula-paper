"""Cell 0 settings for FF14-4B (2026-12-22), for run_notebook_cells.py on colab_matched_gpt2_baseline_openwebtext.ipynb.

FF14 (run_settings/ff14_2b.py) at 260,000 steps of 32 sequences of 512 tokens (4.26B tokens) on the 4B-token pool,
continued from FF14-2B's full checkpoint at step 82,500 (model, AdamW state, batch sampler, best so far), as
SR2-NP-L8-4B continued SR2-NP-L8-2B at the same step (run_settings/sr2_np_l8_4b.py).

Why that checkpoint is a valid start. The learning rate is a function of the step and of the schedule's length (Cell
5, lr_schedule). At 130,000 steps the stable phase ends at step 84,500; at 260,000 steps it ends at 169,000. From step
82,500 to 84,500 both schedules hold the peak rate of 1.2e-3, so FF14-2B at 82,500 is a point of this run's own
schedule from there on. Only the history before it differs: FF14-2B warmed up over 6,500 steps, this schedule would
warm up over 13,000. FF14-2B's final checkpoint cannot serve: it has decayed to the floor rate.

Staging. The step count and the pool are in the tag ('_st260000_pool4000M'), so this run has its own folders. Before
Cell 5 runs, copy FF14-2B's branch file into this run's checkpoint folder as the latest checkpoint:
  checkpoints_<2B tag>/gpt2_baseline_step82500_branch.pt  ->  checkpoints_<4B tag>/gpt2_baseline_latest.pt
Copy nothing else: Cell 5 resumes from the newer of the latest and the best checkpoint, and FF14-2B's best is from a
later, decayed step.

Data. The 4B pool of SR2-NP-L8-4B: the 2B pool followed by 2B tokens of the OpenWebText documents after it, with the
validation set cut out (debug/extend_owt_pool.py, openwebtext_train_4000M.npy), in the ladder's data folder. To step
82,500 FF14-2B drew its windows from the 2B pool; from there on they come from the 4B pool. The validation file is
unchanged, and the evaluation draws its windows from its own generator, so they are the same windows as FF14-2B's.

Checkpoints: as SR2-NP-L8-4B, a branch checkpoint at the end of the stable phase (169,000, the last step any longer
run shares with this one), and the final state (260,000), which the 25,000-step grid does not reach.

Run with --cells 0,1,2,3,4,5,6.
"""
D_FF = 5376
TIE_EMBEDDINGS = False
LR = 1.2e-3
LR_SCHEDULE = 'wsd'
TOTAL_STEPS = 260_000
MAX_TRAIN_TOKENS = 4_000_000_000
BRANCH_CKPT_STEPS = [169_000, 260_000]
OWT_CACHE_DIR = '/content/drive/MyDrive/semsimula_owt_gpt2/data'

EXPECT_VARIANT_TAG = '_d384_L8_h6_untied_ff5376_wsd_lr0p0012_st260000_pool4000M'
