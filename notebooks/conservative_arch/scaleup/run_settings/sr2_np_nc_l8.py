"""Cell 0 settings for SR2-NP-NC-L8 (2026-12-31), for run_notebook_cells.py or by hand in a Colab session.

SR2-NP-L8 with one change: the context channels have no content term (XI_CONTENT_ROUTE = False), so each is a
moving average with a learned decay and the query and key maps are absent. 32,500 steps of 32 sequences of 512
tokens (0.53B tokens), from scratch. With no pair force and no exchange field, nothing in the model reads an
earlier token by content, at any of its eight layers. It is the eight-layer version of SR2-NP-NC (sr2_np_nc.py)
and the twin of two trained models: SR2-NP-L8, which differs by the content term, and SR2-NP-NC-XF-L8, which
differs by the exchange field. Design and calls:
companion_notes/pair_force_without_content/12_Testing_the_Cause_of_the_Eight_Layer_Gap.md.

Everything else is SR2-NP-L8's Cell 0: the seed (0), the 2B-token pool and the validation file, the schedule,
learning rate and evaluation grid, so the arm compares with SR2-NP-L8 and SR2-NP-NC-XF-L8 paired by step. At
fresh initialisation its loss is SR2-NP-L8's to 1e-4 (7.6100 against 7.6101,
debug/verify_nc_exchange_l8_build.py): the content term starts at zero.

Card. A100 80 GB: no layer recompute in training, recompute during evaluation only. The build check reads
37.8 GiB kept for the backward at 16 sequences, against SR2-NP-L8's 38.0, whose training peak was 44.3 GB, and a
CPU step of 0.96 of SR2-NP-L8's: about 2.3 s per step, about 21 hours. On a 40 GB card set
LAYER_CHECKPOINT = True (SR2-NP-L8 measured 3.58 s per step with it, on an 80 GB card). The batch must stay 16 by
2 (Cell 5 prints 'batch=16 x accum=2 (eff=32)').

Checks at launch.
  - Dry run: the tag below ('xinc' after 'nophi', 'L8probe', 'noattn' last).
  - Cell 0 prints '[xi-content] OFF ...'; Cell 5b prints 'NO PAIR POTENTIAL', 'NO CONTENT TERM
    (XI_CONTENT_ROUTE=False)' and '76,409,737 parameters.'
  - Step 50: ntp near SR2-NP-L8's 7.6198; a difference above 0.02 means something else differs: stop for a
    decision.
  - Evaluation at step 500 near SR2-NP-L8's 501.33 (within a few percent).

Run with --cells 0,1,1b,1c,1d,2,3,4,5,5b,6.
"""
# SR2-NP-L8
REVERSE_CHANNEL = False
XI_GRAD_PATH = 'live'
LOWRANK_DAMPED_FLOW = True
PAIR_POTENTIAL = 'none'
LADDER_L = 8
# no content term in the context channels
XI_CONTENT_ROUTE = False
# A100 80 GB: no layer recompute in training, recompute during evaluation only
LAYER_CHECKPOINT = False
EVAL_LAYER_CHECKPOINT = True

EXPECT_VARIANT_TAG = ('xi5long_topk16_dt32da16_mh4_aniso_dcvt5x8_vtjoint_cgqk_norc_nophi_xinc_xilive_sr2_L8probe_'
                      'ob_untied_wsd_e5c_plgate_rep0.05_fockreg0.005_g0.1_baoab_cfc_lowrank_lr0p0012_noattn')
