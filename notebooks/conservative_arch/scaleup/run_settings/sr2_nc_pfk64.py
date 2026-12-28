"""Cell 0 settings for SR2-NC-PFK64 (2026-12-28), for run_notebook_cells.py or by hand in a Colab session.

SR2-NC with one change: the pair force's router keeps the 64 highest-scoring earlier tokens instead of 16
(TOP_K = 64). SR2-NC is SR2 with no content term in the context channels (XI_CONTENT_ROUTE = False), so the
routed pair force is its only read of earlier tokens addressed by content. K sets how many sources the router
keeps, not the shape of any parameter: 76,387,790 parameters, as SR2-NC. The arm checks whether coverage limits
that read. Design: companion_notes/pair_force_without_content/ (01_Design_and_Calls.md, 02_Top_K_64_Arm.md).
The reference: SR2-NC.

Everything else is SR2-NC's Cell 0, with VPHI_FORCE_CHECKPOINT = True (the pair force recomputed in the backward;
same arithmetic, not in the tag), the memory switch SR2-NC ran with on its 40 GB card. Same seed (0): the two
arms start from identical weights (debug/verify_topk64_build.py) and see the same batches.

Checks at launch.
  - Dry run: the tag below (topk64 in place of topk16).
  - Cell 0 prints 'top_k=64' and '[xi-content] OFF ...'; Cell 5b prints 'NO CONTENT TERM (XI_CONTENT_ROUTE=False)'
    and '76,387,790 parameters.'
  - Cell 5 prints 'batch=16 x accum=2 (eff=32)', as for SR2-NC. If it prints another split, stop: the comparison
    with SR2-NC is paired only at 16 x 2.
  - Steps 50 and 100: ntp near SR2-NC's 7.6018 and 7.4450; see 02_Top_K_64_Arm.md for the tolerance.
  - Eval 500 near SR2-NC's 462.73.

Card and time: see 02_Top_K_64_Arm.md (from the CPU build check).

Stop rule at step 15,000 (decided 2026-12-28, before launch; 02_Top_K_64_Arm.md, §6). After the step-15,000
evaluation and checkpoint (..._step15000.pt), run
    python3 debug/paired_gap.py <this run's log> <SR2-NC's log> --stop-above -0.5
(steps 10,000 to 15,000, 11 evaluations). STOP: end the run there; PK4 is a miss by the rule and PK1 to PK3 are
read on both arms' step-15,000 checkpoints. CONTINUE: let it run to the end.

Run with --cells 0,1,1b,1c,1d,2,3,4,5,5b,6.
"""
# SR2
REVERSE_CHANNEL = False
VPHI_GRAD_PATH = 'live'
XI_GRAD_PATH = 'live'
LOWRANK_DAMPED_FLOW = True
VPHI_ANALYTIC_FORCE = True
LAYER_CHECKPOINT = False
# no content term in the context channels (SR2-NC)
XI_CONTENT_ROUTE = False
# the pair force recomputed in the backward (memory; same arithmetic, not in the tag)
VPHI_FORCE_CHECKPOINT = True
# this arm: the router keeps 64 earlier tokens
TOP_K = 64

EXPECT_VARIANT_TAG = ('xi5long_topk64_dt32da16_mh4_aniso_dcvt5x8_vtjoint_cgqk_norc_xinc_vplive_xilive_sr2_L2probe_ob_untied_'
                      'wsd_e5c_plgate_rep0.05_fockreg0.005_g0.1_baoab_cfc_lowrank_idt4_lr0p0012_noattn')
