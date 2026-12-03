# Stage 3f: PMX-K16 Trained Without the Pair Force (PMX-K16-NP)

**What this note is.** The pre-registration of PMX-K16-NP: the second-order model with sixteen Poisson-mode wells, PMX-K16, trained without the pair force $V_\varphi$. It is the fourth corner of order × pair force on the line with sixteen wells, and the second-order companion of [FO-b-PMX-K16-NP](Stage3e_FO_b_PMX_K16_Without_Pair_Force.md). The author added it to the plan on 2026-11-22 ([Conservative_Core_Productization_Plan.md](Conservative_Core_Productization_Plan.md), §6). Written 2026-11-24.

**Status.** Trained 2026-11-28 to 29 on an A100 80 GB, from scratch, 32,500 steps; **settled 54.21**, 0.06% below PMX-K16 (§7). **The calls in §4 were confirmed by the author on 2026-11-24 and are binding.** PN1, PN2 and PN4 hit, PN3 misses by 0.03, PN5 misses (§7.2). On the CPU: conservative, and causal; the [causality check](../depth_ladder/Causality_and_Conservativity_Checks.md#n-causality-check) flagged one float step in test 1, traced to a batch-wide fallback of the wells' eigensolver, not to information from later tokens; with the fallback made per matrix it reads CLEAN (§7.4). Published 2026-11-29 in the Gen 3 collection: [model card](https://huggingface.co/dimitarpg13/semsimula-ladder-live-owt-d384-l2-none-norc-nophi-pm16-pmx16-sr2).

---

## Contents

1. [Why this arm](#1-why-this-arm)
2. [The configuration](#2-the-configuration)
3. [The build check](#3-the-build-check)
4. [Calls](#4-calls)
5. [What the result decides](#5-what-the-result-decides)
6. [Launch](#6-launch)
7. [Results](#7-results)
8. [Caveats](#8-caveats)

---

## 1. Why this arm

Three corners of the grid are trained, each on the same 532,480,000 OpenWebText tokens with the same schedule, batches and seed:

| model | order | pair force | settled perplexity |
| --- | --- | --- | ---: |
| PMX-K16 | second | trained with it | 54.24 |
| FO-b-PMX-K16 | first | trained with it | 53.73 |
| FO-b-PMX-K16-NP | first | none | 53.39 |
| **PMX-K16-NP** (this arm) | second | none | |

In first order, training without the pair force made the model 0.63% better. The step probe reads this as the pair force crowding out the wells and the layer-1 landscape: at layer 0 the trained first-order pair force pushes along the rest of the force, and the model leans on it instead of strengthening its landscape ([Pair_Force_in_the_First_Order_Step.md](../depth_ladder/Pair_Force_in_the_First_Order_Step.md)). On SR2, which has no wells, training without the pair force cost the second-order model 0.33%.

Whether the pair force's value depends on the order on this line is open until this arm runs. With PMX-K16 as the base, write $V$ for the value of training a mechanism out, as in [the competing-mechanisms note](../depth_ladder/Velocity_and_Pair_Force_as_Competing_Mechanisms.md), §1. The two first-order corners give

$$V_v = \ln \frac{53.73}{54.24} = -0.0094, \qquad V_{v\varphi} = \ln \frac{53.39}{54.24} = -0.0158 .$$

This arm gives the pair force's value in second order,

$$V_\varphi = \ln \frac{\mathrm{PPL}(\text{PMX-K16-NP})}{54.24},$$

and with it the interaction

$$I_{v\varphi} = V_{v\varphi} - V_v - V_\varphi = -0.0063 - V_\varphi .$$

If the pair force's value were the same in both orders, $V_\varphi = -0.0063$ and the arm would settle at

$$54.24 e^{-0.0063} = 53.90 .$$

## 2. The configuration

PMX-K16's Cell 0 with the pair force switched off, following the rule of SR2-NP and FO-b-PMX-K16-NP. `VPHI_GRAD_PATH` returns to its default, since Cell 5b refuses a live pair-force path when there is no pair force; `VPHI_ANALYTIC_FORCE` returns to its default, since it is inert without a pair force.

| setting | default | PMX-K16 | this arm |
| --- | --- | --- | --- |
| `REVERSE_CHANNEL` | True | False | False |
| `XI_GRAD_PATH` | 'default' | 'live' | 'live' |
| `POISSON_MODES` | 0 | 16 | 16 |
| `LOWRANK_DAMPED_FLOW` | False | True | True |
| `POISSON_WELLS_EXACT` | False | True | True |
| `FIRST_ORDER_OVERDAMPED` | False | False | False |
| `LAYER_CHECKPOINT` | True | False | False (speed switch, same arithmetic) |
| `VPHI_GRAD_PATH` | 'default' | 'live' | 'default' |
| `VPHI_ANALYTIC_FORCE` | False | True | default (inert) |
| `PAIR_POTENTIAL` | 'sparse_topk' | 'sparse_topk' | **'none'** |
| `SEED` | 0 | 0 | 0 |

It differs from FO-b-PMX-K16-NP in `FIRST_ORDER_OVERDAMPED` alone.

**Tag:**

```text
xi5long_topk16_dt32da16_mh4_aniso_dcvt5x8_vtjoint_cgqk_norc_nophi_xilive_pm16_pmx16_sr2_L2probe_ob_untied_wsd_e5c_plgate_rep0.05_fockreg0.005_g0.1_baoab_cfc_lowrank_idt4_lr0p0012_noattn
```

PMX-K16's tag with `vplive` replaced by `nophi`.

## 3. The build check

Run 2026-11-24 on the CPU. Cells 0 to 5b of the notebook were executed through `debug/verify_pm_switch.py`'s `build`, with the Cell 0 replacements derived from each tag by `debug/copy_split.py`'s `tag_repl`, from fresh weights at seed 0:

| | PMX-K16 (rebuilt) | this arm |
| --- | ---: | ---: |
| tag printed by Cell 0 equals the folder tag | yes | yes |
| trainable parameters | 76,578,317 | **76,440,514** |
| pair force present | yes | no |
| first-order flow | no | no |
| loss at initialisation on a random batch of 2 × 64 | 12.7244 | 12.7244 |

The 137,803 parameters removed are the pair force, its score head and its per-layer scale, as for SR2-NP and FO-b-PMX-K16-NP. The count equals FO-b-PMX-K16-NP's, since first order adds no parameters.

## 4. Calls

**Proposed 2026-11-24, before the arm runs; confirmed by the author the same day, as written and at the probabilities below; binding.** "Settled" is the mean of the last three evaluations, as for every ladder model.

| id | prediction | called |
| --- | --- | ---: |
| PN1 | settles within +2% of PMX-K16 (55.32 or less): the second-order model on this line can drop the pair force | 85% |
| PN2 | settles at or above 53.90: training the pair force out helps the second-order model less than it helped the first-order one (the interaction of §1 at or below zero) | 65% |
| PN3 | settles at or above PMX-K16 (54.24): in second order the pair force has zero or positive value, as on SR2 | 45% |
| PN4 | settles above FO-b-PMX-K16-NP (53.39): without the pair force, first order stays ahead, as it is with it (−0.9%) | 75% |
| PN5 | removing the wells costs this arm more than PMX-K16's +155.5% (`mechanism_ablations.py`, same windows): the wells take up the work in second order too | 55% |

**Reasoning.**
- **PN1.** In both precedents training the pair force out cost at most a third of a percent, and here the reliance is only +1.7%.
- **PN2 and PN3.** The step probe found the second-order pair force nearly orthogonal to the rest of the force at layer 0 (cosine 0.16, against 0.63 in first order), so the layer-0 crowding seen in first order should be weaker. But at layer 1 the second-order pair force does align with the rest of the force (0.39), so some crowding there is possible; hence PN3 at a coin toss.
- **PN4.** With wells, first order matched or beat second order at 2, 16 and 64 wells. If the pair force's value is higher in second order (PN2), the gap widens.
- **PN5.** In first order, removing the wells cost 39 points more without the pair force. The second-order model also has the velocity to absorb work, so the rise may be smaller.

## 5. What the result decides

- **PN1 hits.** The second-order PMX line also drops the pair force from its production candidate.
- **PN2 hits.** The pair force's value depends on the order on this line, and the crowding-out reading of the step probe gains its training-side support. The book can state the order dependence as measured.
- **PN2 misses.** Training the pair force out helps both orders about equally; the effect belongs to the wells, not to the order. The step probe's "why first order" reading is withdrawn.
- **PN3 hits.** As on SR2: in second order the pair force is worth a little, in first order it costs.

## 6. Launch

In Cell 0 of `colab_fock_cfc_baoab_lowrank_depth_ladder_openwebtext_d384.ipynb`, set:

```python
REVERSE_CHANNEL=False, XI_GRAD_PATH='live',
POISSON_MODES=16, LOWRANK_DAMPED_FLOW=True, POISSON_WELLS_EXACT=True,   # PMX with 16 wells
LAYER_CHECKPOINT=False,                   # speed switch, same arithmetic
PAIR_POTENTIAL='none'                     # the one change; VPHI_GRAD_PATH and VPHI_ANALYTIC_FORCE stay at their defaults
```

Leave `FIRST_ORDER_OVERDAMPED` off and `SEED` at 0. Then run Cell 0 → 1 → 1b → 1c → 1d → 2 → 3 → 4 → 5 → 5b → 6. Check that Cell 0 prints the tag of §2 and Cell 5 reports 76,440,515 parameters (the 76,440,514 trainable ones of §3 plus one non-trainable parameter the notebook also counts).

**Expected time.** PMX-K16 took 1.39 s per step. Removing the pair force took the first-order model from 1.33 to 0.97 s per step. Expect about 1.0 s per step: about 9 hours of training on an A100, one session, plus about an hour for the diagnostic cells.

**After training,** on the best checkpoint:
- the diagnostic cells PMX-K16 ran: 6b-7 (flow or maps), 6b-9 (the damped $V_\theta$ geodesic step), 6b-13 ($\omega \Delta t$ at the endpoint), 6b-15 (the wells), 7 and 8;
- on the CPU:
  - `mechanism_ablations.py` (PN5, the context swap and the velocity reset);
  - `vtheta_omega_dt.py` (layer stiffness);
  - `pair_force_order_probe.py` (this arm's step readings, against the three other corners);
  - `recall_pathway_probe.py` (recall through the context channels, against PMX-K16);
  - `refinement_flow_confirmation.py` (the [per-layer flow](../depth_ladder/The_Per_Layer_Flow_Test.md#n-per-layer-flow) and the [kick share](../depth_ladder/The_Per_Layer_Flow_Test.md#n-kick-share));
  - the causality and conservativity checks (options `nophi`, `pm16`, `pmx16`, `sr2`).

## 7. Results

Results downloaded 2026-11-29; the copied run outputs are in `results/<tag>/` (the tag of §2 with the `cfc_baoab_owt_` prefix). The four corners share their evaluation batches, so they are also compared paired by step.

### 7.1 The training result

| model | order | pair force | settled | last three evaluations |
| --- | --- | --- | ---: | --- |
| **PMX-K16-NP** (this arm) | second | none | **54.21** | 54.19, 54.31, 54.12 |
| PMX-K16 | second | trained with it | 54.24 | 54.17, 54.37, 54.17 |
| FO-b-PMX-K16-NP | first | none | 53.39 | 53.37, 53.55, 53.26 |
| FO-b-PMX-K16 | first | trained with it | 53.73 | 53.77, 53.81, 53.61 |

The best evaluation, 52.26 at step 31,000, is the easy evaluation batch every ladder run dips on; the settled number is the result.

**Against PMX-K16, the same model trained with the pair force.** Settled −0.06%. Paired by step, the mean ratio is 1.0010 in the stable phase (steps 10,000 to 21,000; range 0.996 to 1.013) and 0.9973 over the 23 evaluations of the decay (range 0.991 to 1.000), and 0.9994 over the last three. In second order, training without the pair force changes nothing measurable.

**The two-by-two of order and pair force.**

| | trained with the pair force | trained without it | without against with |
| --- | ---: | ---: | ---: |
| second order | 54.24 | 54.21 | −0.06% |
| first order | 53.73 | 53.39 | −0.63% |
| first against second | −0.9% | −1.5% | |

- **The pair force costs the first-order model and is neutral in the second-order one.** The interaction is about 0.57 percentage points: training the pair force out helps first order more. This is PN2's prediction.
- **First order stays ahead without the pair force,** and by more: 1.5% (paired over the decay, PMX-K16-NP is 1.016 times FO-b-PMX-K16-NP, range 1.013 to 1.019).
- **As on SR2.** At two layers without wells, SR2 against SR2-NP is 58.32 against 58.51: there too the pair force is worth almost nothing in second order.

### 7.2 The calls

| id | prediction | called | outcome |
| --- | --- | --- | --- |
| PN1 | settles within +2% of PMX-K16 (55.32 or less) | 85% | **HIT** (54.21, −0.06%) |
| PN2 | settles at or above 53.90: training the pair force out helps second order less than first | 65% | **HIT** (54.21) |
| PN3 | settles at or above PMX-K16 (54.24) | 45% | **MISS** (54.21, 0.03 below; paired over the last three evaluations 0.9994) |
| PN4 | settles above FO-b-PMX-K16-NP (53.39) | 75% | **HIT** (54.21, +1.5%) |
| PN5 | removing the wells costs more than PMX-K16's +155.5% | 55% | **MISS** (+150.4%) |

**PN3** misses by 0.03 perplexity, 0.06%, far inside the evaluation and seed scatter: the call drew its line at exactly zero value for the pair force, and the result is zero within the noise, on the wrong side by a hair. Read together with the paired comparison, the pair force has no measurable value in this second-order model, positive or negative.

**What it decides (§5).**
- **PN1 hits:** the second-order PMX line also drops the pair force from its production candidate.
- **PN2 hits:** the pair force's value depends on the order on this line. The crowding-out reading of the step probe, that in first order the pair force competes with the rest of the force at layer 0, gains its training-side support, and the book can state the order dependence as measured.
- **PN3 misses, narrowly:** not "worth a little, as on SR2" but "worth nothing measurable"; SR2's +0.3% is itself within the scatter.
- **PN5 misses:** trained without the pair force, the second-order model leans on the wells no more than PMX-K16 does (§7.4). In first order the wells took up its work (+382.5% against +343.4%); in second order there was no work to take up.

### 7.3 Run health and cost

- 0.95 s per training step (median), 8.6 hours for 32,500 steps, on an A100 80 GB; PMX-K16 took 1.39 s with the pair force, so dropping it saves 32%, as in first order (27%).
- Training peak memory 18.0 GB (25.0 GB with evaluation). No skipped steps. The gradient norm exceeded 1.0 at 33 of 650 logged steps, 6 of them in the warm-up; the largest is 2.44 at step 6,300, and none after step 22,200.
- SCAF leak monitor CLEAN at all seven audits (5k to 30k and 32.5k; future perturbation exactly 0).
- The reverse channel is off, as configured (Cell 7: scale 0, removing the registers changes nothing).

### 7.4 The CPU readings

Run 2026-11-29 on the CPU after the template battery, one job at a time with a watchdog on free memory; the peak was 7.8 GB. Outputs are in the run's results folder.

**Mechanism ablations** (`mechanism_ablations.py`, the windows of PMX-K16's reading: 16 sequences of 512 tokens, batch seed 20261009, best checkpoint). Each row switches one mechanism off at evaluation in the trained model and reports the change in perplexity:

| switched off | PMX-K16 | PMX-K16-NP | FO-b-PMX-K16 | FO-b-PMX-K16-NP |
| --- | ---: | ---: | ---: | ---: |
| perplexity on these windows | 55.20 | 55.24 | 54.76 | 54.39 |
| the wells (`wells_off`) | +155.5% | **+150.4%** | +343.4% | +382.5% |
| the pair force (`vphi_off`) | +1.7% | — | +3.6% | — |
| the context channels' context part (`xi_ctx_swap`) | +333.9% | +347.7% | +337.5% | +349.4% |
| the wells' content (`wells_swap`) | +0.09% | 0.00% | +0.01% | 0.00% |

- **PN5 misses.** Removing the wells costs this model 5 points less than PMX-K16, inside the per-sequence spread of 23 to 24%. Trained without the pair force, the second-order model does not shift work onto the wells; the first-order model does.
- **Reliance and value part in second order too.** Switched off in the trained PMX-K16, the pair force costs 1.7%; trained out, it is worth −0.06% (§7.1). As in first order, a trained model relies on a mechanism that it does not need.
- **The step probe's reading gains a second side.** In first order the pair force crowds out the rest of the force at layer 0 and, trained out, the wells take over its work. In second order neither happens: the pair force is idle, not crowding anything out (`depth_ladder/Pair_Force_in_the_First_Order_Step.md`).

**Conservativity** (`conservativity_test_checkpoint.py`, options `pm16 sr2 nophi pmx16`). Every term is conservative at both layers: asymmetry of the force's Jacobian at most 4.6e-7 and loop integral at most 2.2e-7, against forces of 0.09 to 0.60. There is no pair force to measure.

**Causality** (`causality_check_checkpoint.py`, the same options):
- **Test 2 (batch independence): clean.** Exactly 0.
- **Test 3 (prefix-only scoring): clean.** Maximum logit difference 3.6e-5, leak tax −7.5e-7 nats.
- **Load check:** validation perplexity 53.44 on the local cache.
- **Test 1 (future perturbation): flagged.** Its verdict demands exactly 0, and one of its 15 perturbations, the third draw at the cut after token 31, moved earlier logits by at most 1.5e-5, which is one float32 step, $2^{-16}$, for logits between 128 and 256. Every other ladder model, including FO-b-PMX-K16-NP, gives exactly 0.

**The flag is a batch-wide solver fallback, not information from later tokens.** `debug/causality_svd_fallback_probe.py` replays test 1's draws:
- the model is deterministic: the same input twice gives identical logits;
- on the flagged draw, the logits at 86 of the 96 (sequence, position) pairs up to the cut move, position 0 included, and position 0 sees only its own token;
- the output head is not the cause: given identical rows up to the cut, its product is bit-identical whatever the later rows hold. The state that enters it already differs by one float step;
- the cause is in `cfc_baoab._psd_eig_desc`, which the exact wells (PMX) call. It diagonalises every token's well matrix in one batched SVD and, if any one fails to converge, recomputes the whole batch with `eigh`, which gives the same eigenpairs to rounding. On the flagged draw the SVD fails at batch element 795, sequence 1, position 283, after the cut; on the base window and the other two draws it does not fail.

So a token after the cut decides which solver every token uses, and nothing else about it reaches earlier positions. The effect is one float step, and on scoring the leak tax is −7.5e-7 nats. It can occur in any PMX model, in training as well, wherever one matrix in a batch fails to converge. The same mechanism can couple the sequences of a batch; test 2 did not trigger it. The fallback was made per matrix on 2026-11-29: on a failure the batch is halved until each failing matrix is alone, and only those use `eigh`. Rerun, the [causality check](../depth_ladder/Causality_and_Conservativity_Checks.md#n-causality-check) reads CLEAN on all three tests, future perturbation exactly 0 at every cut and draw ([L8_PMX_K16_NP_Wells_at_Depth.md](../depth_ladder/L8_PMX_K16_NP_Wells_at_Depth.md), §6). Trained runs are unaffected; the change acts only on a failure.

Still to run, as FO-b-PMX-K16-NP had: `vtheta_omega_dt.py`, `pair_force_order_probe.py`, `recall_pathway_probe.py`, `refinement_flow_confirmation.py`, `pm_mode_usage.py` and `pm_static_landscape.py`.

## 8. Caveats

- **One seed.** The pairing removes the evaluation noise, not the training-seed spread, which is unmeasured. The thresholds of PN2 and PN3 lie 0.6% apart, of the order of a seed spread.
- **The hyperparameters were tuned for the second-order models** and are inherited unchanged.
- **L = 2 and 532M tokens.** The balance could change with depth or training length.
- **Wording corrected on 2026-11-25:** §1 and §4 said "the wells' force" where the probe measured the rest of the force (the context potential and the wells together). The calls are unchanged.
