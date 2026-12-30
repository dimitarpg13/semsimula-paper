"""Cell 0 settings for SR2-NP-NC-XF-L8 (2026-12-29), for run_notebook_cells.py or by hand in a Colab session.

SR2-NP-NC-XF at eight layers: 32,500 steps of 32 sequences of 512 tokens (0.53B tokens), from scratch. The model
is SR2-NP-L8 with two changes: the context channels have no content term (XI_CONTENT_ROUTE = False), so each is a
moving average with a learned decay, and the empty pair slot holds G3''s exchange field, a conservative attention
(LADDER_MECHANISM = 'attention_potential', RELAX_GRAD_PATH = 'live', RELAX_ATTN_QK_NORM = True,
RELAX_FIELD_CLIP = 0.3; 8 heads of key and value width 48, a gate fixed at 1 at every layer, the notebook's
defaults). The field's four maps and per-head scales are shared by the eight layers. It is the two-layer arm
run_settings/sr2_np_nc_xf.py with LADDER_L = 8: eight layers at step 1 in place of two at step 4, the total
integration time held at 8. Design and calls (XL1 to XL6, confirmed 2026-12-29):
companion_notes/pair_force_without_content/08_Conservative_Attention_at_Eight_Layers.md.

Everything else is SR2-NP-L8's Cell 0: the seed (0), the 2B-token pool and the validation file, the schedule,
learning rate and evaluation grid. The two models see the same batches in the same order and the same evaluation
batches at the same steps, so they compare paired by step. They do not start from the same weights
(debug/verify_nc_exchange_l8_build.py: 23 of the 56 tensors they share differ).

Card. A100 80 GB: no layer recompute in training, recompute during evaluation only. This arm's evaluation is
not graph-free (the notebook's evaluate() keeps the graph for a model with the field), so
EVAL_LAYER_CHECKPOINT = True is needed: SR2-NP-L8 reached 76.9 GB in its evaluations without it, and the field
adds to that. On a 40 GB card set LAYER_CHECKPOINT = True; the build check finds the same loss and gradient
with the recompute as without it. The batch must stay 16 by 2 (Cell 5 prints 'batch=16 x accum=2 (eff=32)').

Checks at launch.
  - Dry run: the tag below ('xinc' and 'rglive' after 'nophi', 'rfqk_rfclip0p3' before 'sr2', 'L8probe', no
    'idt4', 'attnpot' last).
  - Cell 5b prints 'NO PAIR POTENTIAL', 'NO CONTENT TERM (XI_CONTENT_ROUTE=False)' and '76,999,569 parameters.'
  - Step 50: ntp near SR2-NP-L8's 7.6198; the field acts from step 0, so a small difference is expected, a
    difference above 0.05 means something else differs: stop for a decision.
  - Evaluations at steps 500 to 2,000, against SR2-NP-L8's 501.33, 260.63, 193.10 and 157.12.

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
# G3''s exchange field: conservative attention, routing from the states
LADDER_MECHANISM = 'attention_potential'
RELAX_GRAD_PATH = 'live'
RELAX_ATTN_QK_NORM = True
RELAX_FIELD_CLIP = 0.3
# A100 80 GB: no layer recompute in training, recompute during evaluation only
LAYER_CHECKPOINT = False
EVAL_LAYER_CHECKPOINT = True

EXPECT_VARIANT_TAG = ('xi5long_topk16_dt32da16_mh4_aniso_dcvt5x8_vtjoint_cgqk_norc_nophi_xinc_rglive_xilive_rfqk_rfclip0p3_'
                      'sr2_L8probe_ob_untied_wsd_e5c_plgate_rep0.05_fockreg0.005_g0.1_baoab_cfc_lowrank_lr0p0012_attnpot')
