"""Cell 0 settings for SR2-NP-XF-L8 (2026-12-31), for run_notebook_cells.py or by hand in a Colab session.

SR2-NP-L8 with the exchange field added: both reads of earlier tokens by content at eight layers. 32,500 steps
of 32 sequences of 512 tokens (0.53B tokens), from scratch. It is SR2-NP-NC-XF-L8 (sr2_np_nc_xf_l8.py) with one
switch changed: the context channels keep their content term (XI_CONTENT_ROUTE at its default, True). The field
is that arm's, unchanged (LADDER_MECHANISM = 'attention_potential', RELAX_GRAD_PATH = 'live',
RELAX_ATTN_QK_NORM = True, RELAX_FIELD_CLIP = 0.3; 8 heads of key and value width 48, a gate fixed at 1 at every
layer). The arm asks whether the moving-average channels are what SR2-NP-NC-XF-L8 lacks: with the field held
fixed, only the kind of channel differs between the two. Design and calls:
companion_notes/pair_force_without_content/12_Testing_the_Cause_of_the_Eight_Layer_Gap.md.

Everything else is SR2-NP-L8's Cell 0: the seed (0), the 2B-token pool and the validation file, the schedule,
learning rate and evaluation grid. The arm sees the batches of SR2-NP-L8 and of SR2-NP-NC-XF-L8 in the same
order and the same evaluation batches at the same steps, so it compares with both paired by step. It does not
start from the weights of either (debug/verify_np_exchange_l8_build.py: starting loss 7.6092 on the batch where
SR2-NP-L8 reads 7.6101 and SR2-NP-NC-XF-L8 7.6081).

Card. A100 80 GB: no layer recompute in training, recompute during evaluation only (the evaluation keeps the
graph for a model with the field). The build check reads 41.6 GiB kept for the backward at 16 sequences, against
41.4 for SR2-NP-NC-XF-L8, whose training peak was 47.4 GB. On a 40 GB card set LAYER_CHECKPOINT = True; the
build check finds the same loss and gradient with the recompute as without it, at 1.69 times the CPU time. The
batch must stay 16 by 2 (Cell 5 prints 'batch=16 x accum=2 (eff=32)').

Checks at launch.
  - Dry run: the tag below ('rglive' after 'nophi' with no 'xinc', 'rfqk_rfclip0p3' before 'sr2', 'L8probe',
    'attnpot' last).
  - Cell 0 prints '[xi-content] ON ...'; Cell 5b prints 'NO PAIR POTENTIAL' and '77,183,889 parameters.'
  - Step 50: ntp near SR2-NP-L8's 7.6198 and SR2-NP-NC-XF-L8's 7.6179; a difference above 0.05 from both means
    something else differs: stop for a decision.
  - Evaluations at steps 500 to 2,000, against SR2-NP-L8's 501.33, 260.63, 193.10 and 157.12 and
    SR2-NP-NC-XF-L8's 480.20, 262.51, 192.19 and 158.05.

Run with --cells 0,1,1b,1c,1d,2,3,4,5,5b,6.
"""
# SR2-NP-L8
REVERSE_CHANNEL = False
XI_GRAD_PATH = 'live'
LOWRANK_DAMPED_FLOW = True
PAIR_POTENTIAL = 'none'
LADDER_L = 8
# the exchange field of SR2-NP-NC-XF-L8: conservative attention, routing from the states
LADDER_MECHANISM = 'attention_potential'
RELAX_GRAD_PATH = 'live'
RELAX_ATTN_QK_NORM = True
RELAX_FIELD_CLIP = 0.3
# A100 80 GB: no layer recompute in training, recompute during evaluation only
LAYER_CHECKPOINT = False
EVAL_LAYER_CHECKPOINT = True

EXPECT_VARIANT_TAG = ('xi5long_topk16_dt32da16_mh4_aniso_dcvt5x8_vtjoint_cgqk_norc_nophi_rglive_xilive_rfqk_rfclip0p3_'
                      'sr2_L8probe_ob_untied_wsd_e5c_plgate_rep0.05_fockreg0.005_g0.1_baoab_cfc_lowrank_lr0p0012_attnpot')
