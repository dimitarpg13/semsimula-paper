"""Cell 0 settings for SR2-NP-L8-4B's diagnostic cells (2026-12-22), for run_notebook_cells.py.

The training run (sr2_np_l8_4b.py) ran Cells 0 to 6 only. This file runs the diagnostic cells of SR2-NP-L8-2B's
card on SR2-NP-L8-4B's best checkpoint, with no training:

  python run_notebook_cells.py colab_fock_cfc_baoab_lowrank_depth_ladder_openwebtext_d384.ipynb \
    --settings run_settings/sr2_np_l8_4b_diag.py \
    --cells 0,1,1b,1c,1d,2,3,4,5,6b-7,6b-9,6b-10,6b-12,6b-13,7,8 --log ~/runs/<log>.txt

Cell 6 is not in the list: on a finished run it would only reach its end-of-run checks, and the diagnostic cells
need nothing from it (6b-13 imports the resonance monitor itself; Cell 8 reads the run's training_log.jsonl).
Each diagnostic cell loads <prefix>_best.pt from the run's folder itself (step 254,500, val PPL 35.65).

The settings are the training run's, so Cell 0 computes the same tag and Cell 2 searches the same folder, with
two changes, neither in the tag:
  - LAYER_CHECKPOINT = True: Cell 6b-7 runs with gradients on and up to 32 steps per layer; SR2-NP-L8-2B's
    diagnostics ran with model.cfg.use_layer_checkpoint = True for the same reason.
  - R10_GPT2_CKPT: Cell 6b-10 compares the trajectory with the 2B matched GPT-2 (W2 at 2.13B tokens), as on
    SR2-NP-L8-2B's card, so the two cards read against the same transformer. No GPT-2 at 4B tokens exists yet.
"""
# SR2-NP-L8
REVERSE_CHANNEL = False
XI_GRAD_PATH = 'live'
LOWRANK_DAMPED_FLOW = True
PAIR_POTENTIAL = 'none'
LADDER_L = 8
# the training run's length and pool (both in the tag)
LADDER_STEPS = 260_000
OWT_TRAIN_TOKENS = 4_000_000_000
SNAPSHOT_STEPS = [97_000, 130_000, 169_000, 195_000, 227_000, 260_000]
BRANCH_CKPT_STEPS = [169_000]
# diagnostics: layer recompute on (Cell 6b-7 runs up to 32 steps per layer with gradients)
LAYER_CHECKPOINT = True
EVAL_LAYER_CHECKPOINT = True
# Cell 6b-10's GPT-2: the matched GPT-2 at 2.13B tokens, as on SR2-NP-L8-2B's card
R10_GPT2_CKPT = ('/content/drive/MyDrive/semsimula_matched_gpt2_baseline_owt/'
                 'checkpoints_wsd_lr0p0012_st130000/gpt2_baseline_best.pt')

EXPECT_VARIANT_TAG = ('xi5long_topk16_dt32da16_mh4_aniso_dcvt5x8_vtjoint_cgqk_norc_nophi_xilive_sr2_st260000_pool4000M_'
                      'L8probe_ob_untied_wsd_e5c_plgate_rep0.05_fockreg0.005_g0.1_baoab_cfc_lowrank_lr0p0012_noattn')
