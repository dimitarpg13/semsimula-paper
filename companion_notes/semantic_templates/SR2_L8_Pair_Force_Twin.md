# SR2-L8: the Pair-Force Twin of SR2-NP-L8

**Status (2026-11-28).** Set up; CPU build check passed (§3); not launched. **Calls PT1 to PT7 (§5) were drafted by the agent and confirmed by the author on 2026-11-28, as written; they are binding.** They were written before any template reading of SR2-NP-L8 and before the template battery ran on SR2 at 0.5B tokens. Launch follows PMX-K16-NP on the GPU. Programme context: [Template_Programme_Status_and_Plan.md](Template_Programme_Status_and_Plan.md), §5.3; terminology: [README.md](README.md).

**In brief.**
- **The question.** What is the pair force's part at eight layers, in perplexity and in what the templates read? SR2-L8 is SR2-NP-L8 with the pair force $V_\varphi$ back on, and nothing else changed.
- **Why now.** On 2026-11-25 the pair-force twin at eight layers was first left until SR2-NP-L8's path had been read. The author asked the same day to settle the pair force's part sooner, so SR2-L8 follows SR2-NP-L8 without waiting for that reading ([Template_Matchers_and_Depth.md](Template_Matchers_and_Depth.md), §2).
- **Its two-layer partner.** SR2 against SR2-NP, both at 0.5B tokens, read by the same battery on the CPU. Only with both pairs can depth and the pair force be told apart (call PT7).

---

## Contents

1. [The design](#1-the-design)
2. [Configuration](#2-configuration)
3. [The build check](#3-the-build-check)
4. [What is read](#4-what-is-read)
5. [Calls](#5-calls)
6. [Launch and cost](#6-launch-and-cost)

---

## 1. The design

A 2 × 2 of depth against the pair force, all four on the SR2 recipe at 0.5B tokens of OpenWebText:

| | two layers, step 4 | eight layers, step 1 |
| --- | --- | --- |
| with the pair force | SR2 (58.32) | **SR2-L8** (this note) |
| without it | SR2-NP (58.51) | SR2-NP-L8 (49.27) |

Settled perplexity is the mean of the last three evaluations. The ladder runs share their evaluation batches, so the perplexity comparisons are also read paired over the evaluation steps.

**What the pair force is.** A potential between pairs of particles: each particle interacts with its 16 strongest earlier partners (sparse top-k), and the force is the gradient of that potential, so the model stays conservative. It is the only channel that acts directly from one particle on another. Without it, tokens reach one another only through the context channels $\xi$.

**What is known before the run.**
- At two layers, trained with or without it, SR2 settles 0.3% below SR2-NP (58.32 against 58.51): in second order the pair force is worth little.
- In the eight-layer code model L8-CODE, switched off at evaluation layer by layer, it costs 0.019 nats at layer 0 and 0.034 nats summed over layers 1 to 7, redundantly ([Pair_Force_By_Layer_L8_CODE.md](../mean_field/Pair_Force_By_Layer_L8_CODE.md)). Switching off at evaluation measures reliance, not what training without it would cost.
- In the two-by-two of VF0, the exact stiff-mode flow and the pair force stand in for each other ([VF0_F31_Without_Pair_Force.md](../depth_ladder/VF0_F31_Without_Pair_Force.md), §7.2). All four arms here have the exact flow on.

## 2. Configuration

SR2's Cell 0 with the number of layers set to eight. Layer checkpointing stays on (its default), as in SR2-NP-L8's first session and in L8-CODE; it changes the speed and the memory, not the arithmetic.

| setting | default | SR2 | SR2-L8 |
| --- | --- | --- | --- |
| `REVERSE_CHANNEL` | True | False | False |
| `XI_GRAD_PATH` | `'default'` | `'live'` | `'live'` |
| `LOWRANK_DAMPED_FLOW` | False | True | True |
| `VPHI_GRAD_PATH` | `'default'` | `'live'` | `'live'` |
| `VPHI_ANALYTIC_FORCE` | False | True | True |
| `LAYER_CHECKPOINT` | True | False | True |
| `LADDER_L` | 2 | 2 | 8 |
| `PAIR_POTENTIAL` | `'sparse_topk'` | `'sparse_topk'` | `'sparse_topk'` |

**Tag:**

```text
xi5long_topk16_dt32da16_mh4_aniso_dcvt5x8_vtjoint_cgqk_norc_vplive_xilive_sr2_L8probe_ob_untied_wsd_e5c_plgate_rep0.05_fockreg0.005_g0.1_baoab_cfc_lowrank_lr0p0012_noattn
```

SR2-NP-L8's tag with `nophi` replaced by `vplive`. As for SR2-NP-L8, there is no `idt` token at a step of 1.

## 3. The build check

Run 2026-11-28 on the CPU through the notebook's own Cells 0 to 5b (`debug/verify_sr2_nophi_build.py`'s `build`), from fresh weights at seed 0, one forward and backward on two windows of 256 validation tokens:

| arm | layers | step | parameters | train loss | loss and gradients finite |
| --- | ---: | ---: | ---: | ---: | --- |
| SR2 (reference) | 2 | 4 | 76,572,110 | 7.6091 | yes |
| SR2-NP-L8 (as run) | 8 | 1 | 76,594,057 | 7.6099 | yes |
| SR2-L8 | 8 | 1 | 76,731,866 | 7.6099 | yes |

- Cell 0 prints the tag of §2; Cell 5b prints `L=8  dt=1  T=L*dt=8`, 32,500 steps.
- The pair force adds 137,809 parameters at eight layers, as at two (SR2 against SR2-NP).

## 4. What is read

The battery SR2-NP-L8 and GPT-2 were read with ([Depth_and_Architecture_Battery.md](Depth_and_Architecture_Battery.md), §1), unchanged, plus task B ([Task_B_Meaning_Set_by_Context.md](Task_B_Meaning_Set_by_Context.md)):

- **Task A:** the logical form read from the state at "Therefore" alone; the best state's share of valid premises in unseen wordings whose right template ranks first.
- **B-logic control:** which clause the context bound the signal to, read at "Therefore"; the best state's twin reading, averaged over the two word orders.
- **Task B:** a phrase whose meaning the context sets (a pronoun, a word with two senses), read at "Therefore"; scored as in `debug/template_bcontext_calls.py`.
- The verbatim depth premises, test 2, and the well-frame diagnostics ([well_frame_diagnostics.py](../../notebooks/conservative_arch/scaleup/debug/well_frame_diagnostics.py)) are read too, without calls.

The same battery runs on SR2 at 0.5B tokens on the CPU (stem `sr2`), before SR2-L8 lands. SR2-NP's readings exist.

## 5. Calls

Drafted 2026-11-28, before any template reading of SR2-NP-L8 or of SR2 at 0.5B, and confirmed by the author the same day, as written. A call with an interval hits when the point estimate reaches the mark and the interval's lower end is on the same side.

| id | prediction | called |
| --- | --- | ---: |
| PT1 | SR2-L8 settles within 1% of SR2-NP-L8: between 48.78 and 49.76 | 55% |
| PT2 | SR2-L8 settles at or below SR2-NP-L8's 49.27: the pair force does not cost at eight layers | 50% |
| PT3 | SR2-L8 settles at or below the matched GPT-2 W2's 48.37 | 25% |
| PT4 | B-logic control: SR2-L8's best averaged twin reading is at least SR2-NP-L8's plus 0.03 | 35% |
| PT5 | Task A: SR2-L8's best rank is within 0.05 of SR2-NP-L8's, either way | 60% |
| PT6 | Task B: SR2-L8 hits TB2 (both pronoun levels PCa and PCb, twin reading, one state passing both) | 15% |
| PT7 | The pair force's effect on the B-logic control's averaged twin reading is larger at eight layers than at two: SR2-L8 minus SR2-NP-L8 exceeds SR2 minus SR2-NP | 45% |

**Reasoning.**
- **PT1, PT2.** At two layers the pair force is worth 0.3%. At eight layers it acts eight times with a quarter of the step, and in L8-CODE the deep layers lean on it together. Both directions are plausible, so an even call that it does not cost, and a slightly better than even call that the two land within 1%.
- **PT3.** SR2-NP-L8 is 1.9% above GPT-2. Closing that gap needs the pair force to help more than it ever has in second order.
- **PT4, PT7.** The pair force is the one direct channel between particles, and binding is a relation between particles. If it matters for templates anywhere, it is here. But the context channels already carry the binding at two layers (SR2-NP's control twin 0.77), so a gain of 0.03 is called below even.
- **PT5.** The form at "Therefore" is carried by the context channels in every model so far, GPT-2 included. No reason for the pair force to move it.
- **PT6.** Task B's twin readings missed on every model, GPT-2 included: the meaning of a phrase did not reach "Therefore". A pairwise force between the pronoun and its antecedent is the most direct mechanism one could ask for, but nothing so far suggests it carries meaning rather than mention.

## 6. Launch and cost

In Cell 0 of `colab_fock_cfc_baoab_lowrank_depth_ladder_openwebtext_d384.ipynb`, set:

```python
REVERSE_CHANNEL=False, XI_GRAD_PATH='live',
LOWRANK_DAMPED_FLOW=True,
VPHI_GRAD_PATH='live', VPHI_ANALYTIC_FORCE=True,
LADDER_L=8                                # LAYER_CHECKPOINT stays at its default, True
```

Run Cell 0 → 1 → 1b → 1c → 1d → 2 → 3 → 4 → 5 → 5b → 6. Check that Cell 0 prints the tag of §2 and Cell 5 reports 76,731,866 parameters.

**Expected time.** L8-CODE, the same recipe with the pair force at eight layers on code, ran at about 5.6 s per step with checkpointing (peak about 29 GB, timed at step 50). SR2-NP-L8 ran at 3.58 s per step with checkpointing and 2.42 without. Expect about 5 to 5.6 s per step: 45 to 50 hours for 32,500 steps, so two or three Colab sessions with resumes, against SR2-NP-L8's one and a half days. Without checkpointing it would be faster but would probably not fit in 80 GB.

**Resume.** The resume Cell 0 is the launch Cell 0 unchanged. SR2-NP-L8's second session failed once because the resume Cell 0 turned checkpointing off.
