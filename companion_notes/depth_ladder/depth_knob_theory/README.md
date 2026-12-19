# The Theory of the Depth Knob

**Status (2026-12-14).** Ten parts written. Part 7's check has run on SR2-NP-L8-LN0, the plain arm, at its step-22,500 checkpoint (the knob's branch point) and its best checkpoint, with the velocity rebuilt after layer 0, and once at step 22,500 on the walk as the model runs it. Building the check found a fault in the model's walk: the velocity is not re-encoded where the step length changes ([The_Velocity_Across_a_Change_of_Step.md](../The_Velocity_Across_a_Change_of_Step.md)). The theory assumes the rebuilt velocity (part 1, §1.2, property 4). Arm KB trained on the faulty walk and was stopped at about step 27,000. The fix is applied, and arm KB was relaunched on the corrected walk ([The_Depth_Knob_Screen.md](../The_Depth_Knob_Screen.md), §5.3 to §5.5 and §6). Part 9 runs the same check on the relaunched arm's best checkpoint, and part 10 on arm KB-KE's, the relaunch with the fine walk's kinetic energy penalised.

**The question.** The depth-knob screen trains SR2-NP-L8-LN0 so that its step count over a fixed depth becomes a knob: fewer steps should cost a little perplexity and more steps give a little back. Can it be proved that training for a higher perplexity at lower step counts and a lower one at higher counts is optimal, or efficient, in some sense? What follows from the objective alone, and what does not?

**The answer, measured.** Trained so, the model coarsens gracefully, and finer walks gain nothing. Fewer steps cost little at the counts it was trained at: every count from 4 to 28 steps except 7 is within 0.016 nats of the model it branched from. More steps give nothing back: walks finer than the trained one are level with it, invariant under refinement but no better. What the knob buys is a cheap end, at the counts training draws, not a better prediction from more steps (part 9). Transformers trained to drop layers or to exit early buy the same, so the knob is not claimed as an advantage of the conservative design ([The_Depth_Knob_Screen.md](../The_Depth_Knob_Screen.md), §5.5).

## In brief

- **The coarse term is one cross-entropy.** With the screen's weights it trains each coarse walk toward a target that is 77 per cent the fine walk's distribution and 23 per cent the next token (part 2).
- **The gap between two walks is exact.** Token by token, a coarse walk's excess loss over the fine walk is their divergence, never negative, plus a calibration term. The calibration term is minus the slope of the loss along the line between the two walks' logits. It averages to zero when the fine walk is calibrated relative to the coarse one, and then the coarse walk is worse by exactly the divergence the objective trains down (part 3).
- **Across counts, one number decides.** In the asymptotic regime the divergence from the fine walk grows as the square of the distance in the error scale, so training at 4, 5 and 14 steps bounds 7 and 10. On the trained arm that fails at 7 (part 9). Whether the loss keeps falling with the count is decided by the slope of the loss along the discretisation error. No term of the objective makes that slope positive, so above the fine count the knob can at best be flat (part 4).
- **A stylised model fits what was measured, and warns.** If training could steer its discretisation error freely, a model trained at one count would be best at that count, and a variable-step model inside its draw. Both are what the runs showed. The same model puts the knob's best count below the fine count; the knob's ordering then has to come from error that coarse steps make whatever the weights (part 4).
- **Only the excess of the kinetic energy matters.** The kinetic energy splits exactly into an endpoint term, the same at every count, and an excess. Only the excess bounds a coarser walk's distance from the fine walk. Penalising the excess alone is the variant this suggests (part 5).
- **Optimal and efficient, in stated senses.** The knob's gradient is that of a deployment risk, fine : coarse = 1 : 1.3, plus a bias toward the teacher, and minimising such a risk is Pareto optimal. The teacher removes 95 per cent of the coarse gradient's conditional variance. One run gives every count, and at inference two adjacent counts on the lower convex hull of cost against loss serve any budget. Training the coarse walks to be worse is not what any of this asks for; the ordering is a consequence (part 6).
- **Not provable:** that the fine walk beats the trained one (KB2), that the coarse walks stay close (KB3, KB4), anything at 4 and 5 steps that rests on the expansion, and where the optimiser ends up (part 6, §6.5).
- **The walks discretise one system only with the velocity rebuilt.** As the model runs them, the walk's first step reads the velocity times $N / 7$, and the walks do not converge. With the velocity rebuilt they converge, at an order of about 1 or a little below, and on the plain arm the 14-step walk is 0.029 nats from the trained one instead of 0.350 ([The_Velocity_Across_a_Change_of_Step.md](../The_Velocity_Across_a_Change_of_Step.md)).
- **Measured on the plain arm** ([part 7](07_The_Check_on_the_Plain_Arm.md)). Every identity holds to float precision. With the velocity rebuilt, the trained count is the best and the loss rises slowly on both sides, 0.029 nats at 14 steps and 0.055 at 56 at the branch point; Corollary 5a's parabola at second order matches every count within 35 per cent. Against the trained walk the gap is the divergence; against the untrained 14-step walk the walks on the trained count's side have negative calibration terms, yet the best blend of two walks gains at most 0.0013 nats. The walks converge at an order of about 1 that falls to 0.5 to 0.7 at the fine end, for a reason not identified. The endpoint term is about half the kinetic energy at every count.
- **Measured on the trained arm** ([part 9](09_The_Check_on_Arm_KB.md)). The identities hold again. Against the fine walk every gap is its divergence, and training cut the divergences 12 to 21 times at the counts it draws. Corollary 3a's interpolation fails: at 7 steps, between the coarse counts and the fine one, the divergence is 0.019 nats, eight times the prediction and above the divergence at either coarse count. The hole is narrow, at step lengths near one layer; a count the knob is to serve has to be drawn in training.
- **Measured on the arm with the kinetic penalty** ([part 10](10_The_Check_on_Arm_KB-KE.md)). Part 5's mechanism holds: the penalty cut the fine walk's excess by 43%, the coarse walks came closer to the fine one (divergence 15 to 21% lower, most at 7 steps, where Proposition 8 applies exactly), and the walks converge at a higher order in the count. Part 5's warning holds too: the endpoint term fell by a quarter, and the fine walk lost 0.0034 nats, so every count but 7 is worse than arm KB's. The penalty does not sharpen the knob; penalising the excess alone is untested.

## Contents

| part | what it holds |
| --- | --- |
| [1. Definitions and notation](01_Definitions_and_Notation.md) | the walk, the continuous system it discretises, predictions and losses, the two-walk objective, calibration, the kinetic quantities, orders and expansions, deployment risk |
| [2. The coarse term trains toward a mixed target](02_The_Coarse_Term_and_the_Mixed_Target.md) | Proposition 1; what the coarse walk is trained toward; what detaching the teacher does; relation to distillation, in-place distillation, shortcut and consistency models |
| [3. The coarse–fine gap and calibration](03_The_Coarse_Fine_Gap_and_Calibration.md) | Proposition 2 and Lemma 1; Corollaries 2a to 2e; why a walk trained on the text tends to calibration; what the knob and variable-step training each train; how to read a measured calibration term |
| [4. Monotone in the count](04_Monotone_in_the_Count.md) | Propositions 3 to 5; the asymptotic regime; interpolation between trained counts; the slope that decides; the free-error stylised model; outside the asymptotic regime |
| [5. The kinetic penalty](05_The_Kinetic_Penalty.md) | Propositions 6 to 8; the endpoint term and the excess; the excess against the accelerations; the excess bounds the coarse–fine gap; the excess-only variant |
| [6. Optimality and efficiency](06_Optimality_and_Efficiency.md) | Propositions 9 to 12; Pareto optimality; the teacher's bias and the variance it removes; the best deployment mix; what cannot be proved; the answer in brief |
| [7. The check on the plain arm](07_The_Check_on_the_Plain_Arm.md) | the method; the identity checks; the walks across counts against Corollary 5a; the measured decomposition, loss along the line, calibration, orders and kinetic split; the walk as the model runs it; where the screen's calls stand at the branch point |
| [8. References](08_References.md) | the works cited, with where each is used |
| [9. The check on arm KB](09_The_Check_on_Arm_KB.md) | the check of part 7 on the trained relaunch; the gap against the fine walk is the divergence; Corollary 3a fails at 7 steps; where the hole sits; what it means for the theory |
| [10. The check on arm KB-KE](10_The_Check_on_Arm_KB-KE.md) | the check of part 7 on the relaunch with the kinetic penalty, paired with arm KB on the same batches; what the penalty cut, the endpoint term and the excess; the coarse walks closer to the fine one; the fine walk worse; what it means for part 5 |

**Reading order.** Part 1 first, for the notation. Parts 2 and 3 answer the ordering question for two walks; part 4 extends it to all counts; part 5 is about arm KB-KE; part 6 collects the answer. Parts 7, 9 and 10 hold the numbers, before and after training on the walk, without and with the kinetic penalty.

## The results at a glance

| result | statement | part |
| --- | --- | --- |
| Proposition 1 | the coarse term is a cross-entropy against the mixed target, and its gradient at the coarse logits is the difference from it | 2 |
| Proposition 2 | the excess loss of one walk over another is their divergence plus the calibration term, per token | 3 |
| Lemma 1 | the calibration term is minus the slope, and the divergence the integrated curvature, of the loss along the logit line | 3 |
| Corollaries 2a to 2e | joint calibration gives the ordering with the divergence as the gap; equal losses with different predictions mean a blend beats both; the text share lets a coarse walk beat an imperfect teacher | 3 |
| Proposition 3 | asymptotically, the divergence between two counts is half the curvature times the squared difference of their error scales | 4 |
| Proposition 4 | the loss along the counts is a parabola in the error scale; its slope decides monotonicity, and the divergence caps the slope | 4 |
| Proposition 5 | the free-error optimum for any mix of text and divergence terms | 4 |
| Propositions 6 and 7 | the kinetic energy is an endpoint term plus an excess; the excess and the accelerations bound each other | 5 |
| Proposition 8 | the excess bounds the coarse–fine end-state gap, under local consistency and stability | 5 |
| Proposition 9 | minimisers of a positively weighted deployment risk are Pareto optimal | 6 |
| Proposition 10 | the knob's expected gradient is a deployment risk's plus a teacher bias | 6 |
| Proposition 11 | the teacher cuts the coarse gradient's conditional variance by the square of the text share | 6 |
| Proposition 12 | two adjacent counts on the lower convex hull serve any inference budget | 6 |

## Figures

All in `figures/depth_knob_theory/`, made by `figures/_make_depth_knob_theory_figs.py`:

- `kt_walk.png`, the walk at 4, 5, 7 and 14 steps (part 1);
- `kt_stylised.png`, the quadratic and free-error models (part 4);
- `kt_decomposition.png`, `kt_line.png`, `kt_calibration.png`, `kt_order.png` and `kt_kinetic.png`, the measured terms (part 7);
- `kt_velocity.png`, the walk as the model runs it against the walk with the velocity rebuilt (part 7);
- `kt_kb_interpolation.png`, the trained arm against the plain arm, with Corollary 3a's line (part 9);
- `kt_kbke.png`, arm KB-KE against arm KB: the kinetic split, the divergence from the fine walk and the perplexity by count (part 10).

## Code and data

- The check: `notebooks/conservative_arch/scaleup/debug/depth_knob_theory_check.py`.
- Its outputs: `notebooks/conservative_arch/scaleup/results/<SR2-NP-L8-LN0 tag>/depth_knob/`, and for arm KB `results/<arm KB tag>/depth_knob/`.
- The scheme and the arms: [The_Depth_Knob_Screen.md](../The_Depth_Knob_Screen.md). The two kinds of refinement: [Two_Kinds_of_Refinement.md](../Two_Kinds_of_Refinement.md).
