"""Cell 0 settings for SR2-NP-NC-RC (2026-12-29), the register-path arm of the no-content series, for
run_notebook_cells.py or by hand in a Colab session.

SR2-NP-NC at 32,500 steps of 32 sequences of 512 tokens (0.53B tokens), from scratch, with one change: the read of
the Fock registers, the reverse channel, is on (REVERSE_CHANNEL = True, the notebook's default). SR2-NP-NC already
builds, writes and destroys its 32 registers at every layer, prefix-causal, but nothing reads them. With the read
on, each token takes a softmax-weighted mixture of the registers, through a value map of its own, and adds it to its
state after the integrator step, a displacement outside the conservative step. The read is G2's: the stabilised
reverse channel (pre-LayerNorm, soft normalisation, cosine scores with a learned temperature), a gate tanh(s) per
layer starting at s = 0, opened linearly over the first 4,000 steps. It adds 198,147 parameters: 76,448,134 in all.
The context channels have no content term (XI_CONTENT_ROUTE = False) and there is no routed pair force, so the
register path is the model's only read of the past by content, and the only one with a state of fixed size.
Design and calls (RC1 to RC5, confirmed 2026-12-29): companion_notes/pair_force_without_content/
07_Register_Path_Arm.md. The twin: SR2-NP-NC; the companion arm: SR2-NP-NC-XF, the exchange field on the same base.

Everything else is SR2-NP-NC's Cell 0, the seed (0), the training and validation files, the schedule, learning
rate and evaluation grid. The arms see the same batches in the same order and the same evaluation batches at the
same steps. They do not start from the same weights: the read's random draws come before three of the well bank's
tensors in the seed's stream, so 3 of the 32 tensors the arms share start differently (V_theta.depth_code and two
maps of the first bank; debug/verify_nc_register_build.py; starting loss -6.5e-04 against the twin's). The read
itself starts shut (tanh(0) = 0).

Checks at launch.
  - Dry run: the tag below (SR2-NP-NC's without 'norc').
  - Cell 5b prints 'NO PAIR POTENTIAL', 'NO CONTENT TERM (XI_CONTENT_ROUTE=False)', 'Fock-SPLM (run 11)' and
    '76,448,134 parameters.', and no '[F5] REVERSE_CHANNEL=False' banner.
  - Cell 5 prints 'batch=16 x accum=2 (eff=32)', as for SR2-NP-NC. If it prints another split, a cell after it
    sets BATCH_SIZE, GRAD_ACCUM, EFFECTIVE_BATCH = 16, 2, 32 before Cell 6.
  - Step 50: ntp near SR2-NP-NC's (SR2-NP's 7.6010 until SR2-NP-NC has run). The read is nearly shut for the first
    hundred steps (its gate starts at zero and the warmup factor is at most 0.025 until step 100), so a
    difference above 0.02 at step 50 means something else differs: stop for a decision.
  - The reverse-channel gate (rev_scale) is not on the console's step line: Cell 7 reads it from the Fock capture
    (and warns if it is below 1e-3), and Cell 6b-8 prints the trained gate and warmup factor first. During the
    run, the paired gap to SR2-NP over the warmup (steps 500 to 4,000) is the sign that the read opens.

Card and time. The build check measured the CPU step at 1.22 times SR2-NP-NC's and 1.9 GiB more saved for the
backward at 16 sequences (12.2 GiB in all). SR2-NP ran on an A100 40 GB at about 0.75 s per step: about 0.85 to
0.9 s per step and 8 hours are expected on the same card, with no memory switch.

Run with --cells 0,1,1b,1c,1d,2,3,4,5,5b,6.
"""
# SR2-NP, with the register read left on (the notebook's default; SR2-NP sets it to False)
REVERSE_CHANNEL = True
XI_GRAD_PATH = 'live'
LOWRANK_DAMPED_FLOW = True
LAYER_CHECKPOINT = False
PAIR_POTENTIAL = 'none'
# no content term in the context channels
XI_CONTENT_ROUTE = False

EXPECT_VARIANT_TAG = ('xi5long_topk16_dt32da16_mh4_aniso_dcvt5x8_vtjoint_cgqk_nophi_xinc_xilive_sr2_L2probe_ob_untied_'
                      'wsd_e5c_plgate_rep0.05_fockreg0.005_g0.1_baoab_cfc_lowrank_idt4_lr0p0012_noattn')
