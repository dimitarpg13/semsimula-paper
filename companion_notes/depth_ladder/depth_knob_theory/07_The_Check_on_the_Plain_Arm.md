# 7. The Check on the Plain Arm

**What this part is (2026-12-12).** Parts 2 to 5 make statements that a reading can test: an identity for the knob's coarse term, an exact split of the gap between two walks, an order of convergence across counts, and a split of the kinetic energy. This part reads all of them on SR2-NP-L8-LN0, the plain arm, at two checkpoints, before any training on the knob's walk. The walks are read with the velocity rebuilt where the step length changes (part 1, §1.2, property 4); the walk as the model runs it is read once, at step 22,500, for the comparison of §7.9.

**In brief.**

- **Every identity holds.** The walk at 7 steps is the trained model. Proposition 1 holds on Cell 6's own code, Proposition 2 on every token of every pair, and Propositions 6 and 7 on every token (§7.2).
- **The trained count is the best, and the loss rises slowly on either side.** At step 22,500 the coarse walks cost 0.265 and 0.067 nats at 4 and 5 steps, and the fine walks 0.029 at 14 steps and 0.055 at 56. Corollary 5a's parabola at second order, with one constant, matches every count within 35 per cent. Training on to the best checkpoint makes every other count worse (§7.3).
- **Against the trained walk the gap is the divergence.** The calibration term is near zero. Against the 14-step walk, which the plain arm never trained, every walk on the trained count's side has a negative calibration term: the knob's teacher starts uncalibrated relative to its students (§7.4).
- **Blending two walks gains almost nothing.** Lemma 1 holds on every pair read, but the best blend of two walks' logits beats the better of them by at most 0.0013 nats (§7.5).
- **Every walk is calibrated to about 2 per cent** in top-1 error, the untrained ones included (§7.6).
- **The walks converge, at an order of about 1 that falls to 0.5 to 0.7 at the fine end.** The cause of the low order is not identified. The trained walk sits off the curve of the untrained walks, as a steered error would (§7.7).
- **The endpoint term is about half the kinetic energy at every count, and the excess does not vanish.** The flow's paths are smooth arcs, and half of what a penalty on the whole energy penalises is the endpoint term, which works against the loss (§7.8).
- **As the model runs it, the walks do not converge,** and the fault is the whole of that failure: 3.09 nats at 56 steps against 0.055 with the velocity rebuilt (§7.9).
- **At the branch point the plain arm is already close to a knob.** Two of the screen's calls change sides with the fault: KB4 holds before any training on the faulty walk and KB5 on the rebuilt one (§7.10).

## Contents

- [7.1 The method](#71-the-method)
- [7.2 The checks](#72-the-checks)
- [7.3 The walks across counts](#73-the-walks-across-counts)
- [7.4 The gap and its calibration term](#74-the-gap-and-its-calibration-term)
- [7.5 The loss along the line between two walks](#75-the-loss-along-the-line-between-two-walks)
- [7.6 Calibration](#76-calibration)
- [7.7 Convergence and order](#77-convergence-and-order)
- [7.8 The kinetic split](#78-the-kinetic-split)
- [7.9 The walk as the model runs it](#79-the-walk-as-the-model-runs-it)
- [7.10 What it means for the knob](#710-what-it-means-for-the-knob)
- [7.11 Limits](#711-limits)
- [7.12 Files](#712-files)

## 7.1 The method

**What.** For every count $N$ in 4, 5, 7, 10, 14, 21, 28 and 56, the depth-knob walk (`model.depth_walk = N`, part 1, §1.1) with the velocity rebuilt after layer 0, and per token: the loss, the top-1 confidence and whether the top token is right, the kinetic energy and its split (§1.6), and, against each of three reference walks, the three terms of Proposition 2 and the relative end-state distance $D$ (§1.7). The references are 7 steps, the trained walk; 14, the knob's fine count; and 56, the finest read. A second reading at 4, 7 and 14 steps adds the loss along the line between two walks' logits (Lemma 1).

**From which data.** Cell 6b-7's 12 batches of 4 sequences of 512 OpenWebText validation tokens (seed 20260920), 24,576 tokens: the batches every refinement reading on the ladder uses. Two checkpoints of SR2-NP-L8-LN0: step 22,500 (`_step22500_best.pt`, stored validation perplexity 57.84), the branch point of arms KB and KB-KE, and the best checkpoint (step 31,000).

**How.**

1. Each walk runs under `no_grad` through the model's own `_stack_forward` with `return_trajectory`, which returns the state after layer 0 and after every later step, then `compute_logits`. The plain arm has no pair force, so the force needs no gradient, as in Cell 6's evaluation.
2. **The velocity.** The integrator hands on a shifted position, $h - \delta t v$, and each step decodes the velocity with its own length. A wrapper around the layer step rebuilds the shifted position with the new length whenever the length changes, which in the knob's walk happens once, between layer 0 and the first step of the walk. At 7 steps nothing changes, and the walk is the trained model bit for bit with or without the wrapper.
3. Per token: the loss $\ell_{N}$ from the log-softmax; the confidence and correctness of the top token, sorted into 15 equal-width confidence bins (count, summed confidence, summed accuracy); $E$, $E_{\mathrm{end}}$, $E_{\mathrm{exc}}$ and $S_{2}$ from the trajectory by the formulas of §1.6.
4. Against each reference $r$: the loss difference, $\mathrm{KL}(p_{r} \Vert p_{N})$, the calibration term by subtraction and by its own formula (their agreement is a check), and $D(N, r)$. Each pair is read in both directions where both walks are references.
5. Means are kept per batch. The tables give the mean over tokens and, for the loss difference and the calibration term, the standard error over the 12 batches. The expected calibration error is computed from the bins pooled over all batches.
6. **The line.** For a pair $(N, r)$, the loss $f(\alpha)$ of the blended logits: the log-probabilities of walk $N$ plus $\alpha$ times the difference $\log p_{r} - \log p_{N}$, at $\alpha$ from $-0.5$ to $1.5$ in steps of 0.1. Lemma 1 says its slope at $\alpha = 1$ is minus the calibration term.
7. **The order.** Least squares in $\log D$ of $D = C \lvert \tau^{p} - \tau_{56}^{p} \rvert$ over the counts 7 to 28, with $p$ on a grid of step 0.001 in $[0.05, 5]$ and $C$ fitted in closed form; the same for the square root of the divergence; and the local slopes between successive counts.

**Why.** Each quantity is the measured side of one statement of the theory:

| quantity | statement | part |
| --- | --- | --- |
| the walk at 7 against the trained model | the walk at the trained count is the model | 1, §1.1 |
| the coarse term of Cell 6 against the mixed target | Proposition 1 | 2 |
| loss difference, divergence, calibration term | Proposition 2, Corollaries 2a to 2e | 3 |
| the loss along the line | Lemma 1 | 3 |
| top-1 calibration error | §3.4: a walk trained on the text tends to calibration | 3 |
| the end-state distance and the divergence across counts | Proposition 3, Corollary 3b, §4.6 | 4 |
| endpoint term and excess; the second differences against their bound | Propositions 6 and 7 | 5 |

**Code.** `notebooks/conservative_arch/scaleup/debug/depth_knob_theory_check.py`, run from that folder as

```text
python3 depth_knob_theory_check.py OUT <SR2-NP-L8-LN0 folder> ckpt=<prefix>_step22500_best.pt name=sr2-np-l8-ln0-step22500-reenc reencode=1
python3 depth_knob_theory_check.py OUT <SR2-NP-L8-LN0 folder> name=sr2-np-l8-ln0-best-reenc reencode=1
python3 depth_knob_theory_check.py OUT <SR2-NP-L8-LN0 folder> ckpt=<prefix>_step22500_best.pt name=sr2-np-l8-ln0-step22500-reenc-line reencode=1 counts=4,7,14 refs=7,14 fit=4,7 line=4:7,14:7,4:14,7:14
python3 depth_knob_theory_check.py OUT <SR2-NP-L8-LN0 folder> ckpt=<prefix>_step22500_best.pt name=sr2-np-l8-ln0-step22500 reencode=0
```

The last is the walk as the model ran it before the fix (`reencode=0`; the re-encode is the default since 2026-12-12). The defaults are `counts=4,5,7,10,14,21,28,56 refs=7,14,56 fit=7,10,14,21,28 batches=12`. Each full reading takes about 50 minutes on six CPU threads, with a peak of 10.3 GB.

## 7.2 The checks

On both checkpoints, with the velocity rebuilt, and again on the walk as the model runs it:

1. **The walk at 7 steps is the trained model.** Largest logit difference 0, and the cross-entropy from the logits equals the model's own loss exactly: 4.529796 nats at step 22,500, 4.238111 at the best checkpoint.
2. **Proposition 1 on Cell 6's code.** The knob's coarse term as Cell 6 computes it (`knob_coarse_loss`, 4 steps against 14, 2 × 64 tokens, $w = 0.3$, $\beta = 1$) equals $(w + \beta) \mathrm{CE}(\tilde{q}, p_{\mathrm{c}}) - \beta H(p_{\mathrm{f}})$ to a relative 2.2e-7 and 3.7e-7. Its gradient at the coarse logits equals $(w + \beta)(p_{\mathrm{c}} - \tilde{q})$ per token to a relative 1.2e-5 and 1.0e-5, the float32 floor of a backward pass.
3. **Proposition 2 token by token.** For every token of every pair, the loss difference less the divergence equals the calibration term computed from its own formula, to at most 2.9e-6 and 3.8e-6 nats.
4. **The kinetic quantities.** The kinetic energy from the returned states equals the model's own `depth_walk_kinetic` record to a relative 1e-7 at 4 and 14 steps; the split of Proposition 6 adds up to 2.2e-7; and the first inequality of Proposition 7 holds on every token.

All pass. The numbers that follow are therefore the theory's terms, not approximations of them.

## 7.3 The walks across counts

The perplexity on the 24,576 tokens and the penalty against the trained walk, in nats, with the velocity rebuilt. The penalty's standard error over the 12 batches is 0.002 to 0.005, and 0.016 at 4 steps.

| steps | 4 | 5 | 7 | 10 | 14 | 21 | 28 | 56 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| perplexity, step 22,500 | 76.17 | 62.49 | 58.47 | 59.69 | 60.20 | 60.42 | 61.02 | 61.76 |
| penalty, step 22,500 | 0.265 | 0.067 | 0 | 0.021 | 0.029 | 0.033 | 0.043 | 0.055 |
| parabola, step 22,500 | 0.221 | 0.048 | 0 | 0.014 | 0.029 | 0.041 | 0.046 | 0.050 |
| perplexity, best | 66.70 | 53.42 | 48.58 | 50.27 | 51.02 | 51.40 | 52.35 | 53.74 |
| penalty, best | 0.317 | 0.095 | 0 | 0.034 | 0.049 | 0.056 | 0.075 | 0.101 |
| parabola, best | 0.370 | 0.080 | 0 | 0.023 | 0.049 | 0.069 | 0.076 | 0.084 |

The parabola rows are Corollary 5a's: the loss is a parabola in the error scale with its minimum at the trained count, here at $p = 2$,

$$\ell_{N} - \ell_{7} = \tfrac{1}{2} \kappa \left( u_{N} - u_{7} \right)^{2}, \qquad u_{N} = \tau_{N}^{2},$$

with its one constant $\kappa$ set by the penalty at 14 steps: 0.104 at step 22,500 and 0.174 at the best checkpoint.

- **The trained count is the best, on both checkpoints.** The loss rises on both sides, steeply toward the coarse end and slowly toward the flow.
- **The parabola at $p = 2$ describes the whole curve with one constant,** within 35 per cent at every count on both checkpoints. At $p = 1$ it misses by factors of 1.5 to 4. Its value at the flow is 0.052 nats at step 22,500 and 0.087 at the best checkpoint, against 0.055 and 0.101 read at 56 steps.
- **Training at one count makes the other counts worse.** From step 22,500 to the best checkpoint every penalty grows: at 4 steps from 0.265 to 0.317, at 14 from 0.029 to 0.049, at 56 from 0.055 to 0.101. The flow penalty along training on SR2-NP-L8 grows the same way ([Flow_Retention_Along_Training.md](../Flow_Retention_Along_Training.md)).

## 7.4 The gap and its calibration term

Proposition 2's split of the loss difference against two references, the trained walk and the knob's fine count, in nats. Standard errors of the calibration term over the 12 batches are 0.0005 to 0.004, and 0.008 to 0.010 at 4 steps.

**Against the trained walk at 7 steps:**

| steps | 4 | 5 | 10 | 14 | 21 | 28 | 56 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| loss difference, step 22,500 | 0.265 | 0.067 | 0.021 | 0.029 | 0.033 | 0.043 | 0.055 |
| divergence, step 22,500 | 0.239 | 0.060 | 0.024 | 0.033 | 0.038 | 0.047 | 0.059 |
| calibration term, step 22,500 | 0.026 | 0.006 | −0.003 | −0.004 | −0.005 | −0.005 | −0.004 |
| loss difference, best | 0.317 | 0.095 | 0.034 | 0.049 | 0.056 | 0.075 | 0.101 |
| divergence, best | 0.268 | 0.074 | 0.032 | 0.046 | 0.053 | 0.069 | 0.090 |
| calibration term, best | 0.049 | 0.021 | 0.002 | 0.003 | 0.003 | 0.006 | 0.011 |

**Against the 14-step walk:**

| steps | 4 | 5 | 7 | 10 | 21 | 28 | 56 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| loss difference, step 22,500 | 0.235 | 0.037 | −0.029 | −0.009 | 0.004 | 0.014 | 0.026 |
| divergence, step 22,500 | 0.276 | 0.075 | 0.034 | 0.003 | 0.003 | 0.007 | 0.017 |
| calibration term, step 22,500 | −0.040 | −0.038 | −0.063 | −0.012 | 0.001 | 0.007 | 0.009 |
| loss difference, best | 0.268 | 0.046 | −0.049 | −0.015 | 0.007 | 0.026 | 0.052 |
| divergence, best | 0.315 | 0.092 | 0.047 | 0.005 | 0.005 | 0.012 | 0.032 |
| calibration term, best | −0.047 | −0.046 | −0.096 | −0.020 | 0.003 | 0.014 | 0.020 |

![Four panels: the loss difference, the divergence and the calibration term against the count, for the references 7 and 14 steps, at step 22,500 and at the best checkpoint](../../figures/depth_knob_theory/kt_decomposition.png)

**Figure 7.1.** Proposition 2's terms against the trained walk (left) and the 14-step walk (right), at step 22,500 (top) and the best checkpoint (bottom). Symmetric log scale, linear within 0.05 nats of zero; error bars one standard error over the 12 batches.

Read by part 3, §3.6:

- **Against the trained walk the gap is the divergence.** At step 22,500 the calibration term is within about two standard errors of zero from 5 steps up, as Corollary 2a says of a reference jointly calibrated with the other walk. At the best checkpoint it is small and positive throughout, 0.002 to 0.011 from 10 steps up, and more than two standard errors from zero at 4, 5, 28 and 56 steps: the trained walk stopped short relative to them (Corollary 2b), by 5 to 11 per cent of the gap above 7 steps and by 15 and 22 per cent at 4 and 5.
- **Against the 14-step walk, every walk on the trained count's side carries information the reference lacks.** The calibration terms of 4, 5, 7 and 10 steps are negative, 4 to 37 standard errors from zero. Those of 7 and 10 steps are below minus the divergence, so those walks beat the reference outright; those of 4 and 5 steps are not, so the reference still beats them. This is the signature §3.6 expects of a teacher that was never trained: the plain arm has not been trained at 14 steps.
- **The finer walks lean the other way.** Against the 14-step walk, the calibration terms of 21, 28 and 56 steps are positive, by more than three standard errors except at 21 steps at step 22,500: the 14-step walk stopped short relative to them, toward the trained count.
- **One rule covers all three references.** Against a reference other than the trained walk, the calibration term is negative for every walk on the trained count's side of the reference, coarse or fine, and positive or near zero on the other side; against the 56-step walk every other walk is on that side, and every term is negative, 6 to 36 standard errors from zero. By Lemma 1, from such a reference the loss falls as the logits move toward a walk on the trained count's side. The trained walk is the calibrated centre of the family.
- **The divergence tracks the squared end-state distance.** The ratio of the divergence to the mean squared $D$ lies between 0.54 and 1.01 for every pair on both checkpoints, as Proposition 3 implies for the asymptotic regime, where both are quadratic in the same error.

## 7.5 The loss along the line between two walks

The loss $f(\alpha)$ along the logit line from a walk ($\alpha = 0$) to a reference ($\alpha = 1$), Lemma 1, at step 22,500 with the velocity rebuilt, on the 24,576 tokens. The slope at the reference is the central difference over a step of 0.1 in $\alpha$; the best weight is located on the grid of 0.1.

| walk | reference | loss difference | slope at the reference | minus the calibration term | best weight on the reference | gain of the best blend |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 7 | 0.2645 | −0.0261 | −0.0260 | 1.1 | 0.0003 |
| 14 | 7 | 0.0292 | 0.0040 | 0.0040 | 0.9 | 0.0001 |
| 4 | 14 | 0.2353 | 0.0402 | 0.0403 | 0.9 | 0.0013 |
| 7 | 14 | −0.0292 | 0.0632 | 0.0632 | 0.1 | 0.0001 |

The loss difference is the walk's loss minus the reference's, and the gain is that of the best point on the line over the better of the two walks, in nats.

![Two panels: the loss along the logit line from a walk to the reference, minus the reference's loss, against the weight on the reference; left, the 7-step walk as reference, from 4 and 14 steps; right, the 14-step walk as reference, from 4 and 7 steps](../../figures/depth_knob_theory/kt_line.png)

**Figure 7.2.** The loss along the logit line between two walks. The dots mark the two walks; the dashed segments, the slope at the reference that Lemma 1 gives from the mean calibration term.

- **Lemma 1 holds.** On every pair the slope at the reference equals minus the calibration term to within 1e-4 nats, the accuracy of the central difference.
- **Blending gains almost nothing.** The best point on every line lies within 0.1 of the better walk, and it beats that walk by at most 0.0013 nats. Even the 4-step walk, whose calibration term against the 14-step walk is −0.040, improves it by only 0.0013 at the best blend. The calibration term sets the slope at the reference; the divergence, the line's curvature, sets how soon that gain is spent, and here it is spent within a tenth of the way.
- **From the 14-step walk the loss falls almost all the way to the trained walk.** Along the line from the 7-step walk, the minimum is at a weight of 0.1 on the 14-step walk: the 14-step walk's difference from the trained walk is nearly all loss, and almost none of it is information the trained walk lacks.

## 7.6 Calibration

The top-1 expected calibration error with 15 equal-width bins, pooled over the 24,576 tokens:

| steps | 4 | 5 | 7 | 10 | 14 | 21 | 28 | 56 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| step 22,500 | 0.020 | 0.024 | 0.020 | 0.019 | 0.017 | 0.018 | 0.019 | 0.019 |
| best | 0.016 | 0.017 | 0.010 | 0.012 | 0.016 | 0.017 | 0.017 | 0.015 |

![Left: the top-1 expected calibration error by count for both checkpoints; right: reliability curves at 4, 7 and 14 steps at step 22,500](../../figures/depth_knob_theory/kt_calibration.png)

**Figure 7.3.** Left: calibration by count. Right: accuracy against mean confidence in each bin at step 22,500, with bins of fewer than 50 tokens left out.

- **Every walk is calibrated to about 2 per cent, including the walks never trained.** By part 3, §3.4, training pushes a walk toward calibration only as far as the readout can carry out its recalibration. The untrained walks inherit the trained walk's calibration because their predictions are near it: from 5 steps up their divergences from it are at most 0.06 nats at step 22,500 and 0.09 at the best checkpoint.
- **Training sharpens the trained count most.** At the best checkpoint the trained walk's error is 0.010, the lowest; the others are 0.012 to 0.017. From step 22,500 the trained walk's error halves, and the others fall by 5 to 36 per cent.
- **Top-1 calibration does not decide the gap.** The 14-step walk is as calibrated as the 7-step walk at step 22,500 (0.017 against 0.020), yet as a reference it is strongly uncalibrated relative to the walks on the trained count's side, with calibration terms of −0.04 to −0.06 nats against them (§7.4). Joint calibration is a statement about pairs, and the bins read one walk at a time.

## 7.7 Convergence and order

The end-state distance and the square root of the divergence between successive doublings of the count, with the local order $\log_{2}$ of their ratio:

| doubling | 7 to 14 | 14 to 28 | 28 to 56 |
| --- | ---: | ---: | ---: |
| end-state distance, step 22,500 | 0.209 | 0.098 | 0.062 |
| square root of divergence, step 22,500 | 0.184 | 0.083 | 0.052 |
| end-state distance, best | 0.247 | 0.128 | 0.087 |
| square root of divergence, best | 0.217 | 0.110 | 0.077 |

The local orders, from the end-state distance and from the divergence, are 1.09 and 1.16 between the first two doublings and 0.67 and 0.67 between the last two at step 22,500; 0.95 and 0.99, then 0.55 and 0.52, at the best checkpoint. On the smaller sample of the velocity note, the doubling from 56 to 112 steps gives 0.76 at step 22,500. The fit of Corollary 3b over 7 to 28 steps against the 56-step walk gives $p = 0.52$ at step 22,500 and 0.35 at the best checkpoint, with root-mean-square log residuals of 0.03 and 0.04.

![Left: the end-state distance from the 56-step walk by count, with the fitted curve, for both checkpoints; right: the end-state distance and the square root of the divergence between successive doublings, with guides falling as the first and second power of the step](../../figures/depth_knob_theory/kt_order.png)

**Figure 7.4.** Left: distance from the 56-step walk, with Corollary 3b's fit over 7 to 28 steps. Right: successive doublings, against guides of order 1 and 2.

- **The walks converge.** Every doubling brings the walks closer, and the loss settles (§7.3).
- **The order is about 1 and falls below it at the fine end.** That is lower than the integrator's 2 for a smooth field and lower than the order 1 that switches alone leave (part 4, §4.6). With an order below 1 between steps of half and an eighth of a layer, either the asymptotic regime of part 4 has not begun, or the error has a part that falls more slowly than the step. This reading does not tell which; the cause is not identified.
- **The trained walk does not sit on the family's curve.** Set Proposition 3's one constant by the divergence between 7 and 14 steps. At $p = 2$ it describes the divergence from the trained walk: at step 22,500 it gives 0.251, 0.054, 0.047, 0.052 and 0.057 nats at 4, 5, 21, 28 and 56 steps against 0.239, 0.060, 0.038, 0.047 and 0.059 measured. It makes the divergences among the walks from 14 steps up 3 to 25 times too small: 0.003 against 0.017 between 14 and 56 steps. At $p = 1$, with the constant set the same way, it describes those finer pairs (0.019 against 0.017 between 14 and 56, 0.008 against 0.007 between 14 and 28) and misses the divergences from the trained walk by factors of 1.6 to 3.2. The pattern is the same at the best checkpoint, less cleanly at the finest pair.

One reading fits all of it: the trained walk's error is steered, as Assumption A2 of part 4 supposes, and the untrained walks discretise the flow with an error of about first order. Corollary 5a's parabola then describes the loss against the trained count, and the order of the untrained family says how fast the finer walks approach the flow. The reading is not tested here.

## 7.8 The kinetic split

The kinetic energy per token and coordinate and its split by Proposition 6, with the velocity rebuilt, step 22,500. The last row is the ratio of Proposition 7, $S_{2}$ over $4 \tau_{N} E_{\mathrm{exc}}$, divided by its least possible value $\sin^{2}(\pi / 2N)$; it lies between 1 and $1 / \sin^{2}(\pi / 2N)$.

| steps | 4 | 5 | 7 | 10 | 14 | 21 | 28 | 56 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| kinetic energy | 0.370 | 0.586 | 0.737 | 0.808 | 0.786 | 0.730 | 0.698 | 0.646 |
| endpoint term | 0.198 | 0.304 | 0.342 | 0.393 | 0.392 | 0.371 | 0.363 | 0.345 |
| excess | 0.171 | 0.282 | 0.395 | 0.416 | 0.394 | 0.358 | 0.334 | 0.302 |
| endpoint share | 0.54 | 0.52 | 0.46 | 0.49 | 0.50 | 0.51 | 0.52 | 0.53 |
| second differences against the least value | 1.82 | 1.95 | 2.09 | 2.39 | 2.54 | 2.68 | 2.80 | 2.96 |

At the best checkpoint the energies are 5 to 7 per cent higher, the endpoint shares 0.44 to 0.53, and the last row 1.93 to 3.14.

![Stacked bars of the endpoint term and the excess by count, with the endpoint share above each bar, at step 22,500 and at the best checkpoint](../../figures/depth_knob_theory/kt_kinetic.png)

**Figure 7.5.** The kinetic energy split into the endpoint term and the excess (Proposition 6). The number above each bar is the endpoint share.

- **The endpoint term is about half of the kinetic energy at every count,** 0.44 to 0.54 on both checkpoints. Penalising the whole energy, as arm KB-KE does, therefore penalises a quantity half of which is the endpoint term, and that half shrinks only by pulling end states toward start states, against the language-model loss (part 5, §5.1).
- **The endpoint term is nearly the same from 7 steps up,** 0.34 to 0.39, as Proposition 6 says it is for walks that end in the same place. At 4 and 5 steps it is lower, 0.20 and 0.30: the coarse walks move the token less far, by about a quarter at 4 steps.
- **The excess does not vanish as the count grows.** It falls by a quarter from 7 to 56 steps and is still 0.30 at 56, falling slowly: the flow's own paths are curved, and the excess measures that curvature, not a discretisation error.
- **The excess sits in the slowest mode.** The second differences are within a factor of about three of their least value at every count, the end of Proposition 7's range that a path bending smoothly once over the span reaches. The paths are smooth arcs, not zigzags.

## 7.9 The walk as the model runs it

The same reading at step 22,500 without the rebuilt velocity, the walk arm KB trains on ([The_Velocity_Across_a_Change_of_Step.md](../The_Velocity_Across_a_Change_of_Step.md)). The checks of §7.2 pass on it as well, since none of them compares counts.

| steps | 4 | 5 | 10 | 14 | 21 | 28 | 56 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| penalty as the model runs it, nats | 0.367 | 0.091 | 0.060 | 0.350 | 1.635 | 2.365 | 3.094 |
| penalty with the velocity rebuilt | 0.265 | 0.067 | 0.021 | 0.029 | 0.033 | 0.043 | 0.055 |
| endpoint share as the model runs it | 0.55 | 0.52 | 0.50 | 0.53 | 0.78 | 0.93 | 0.96 |
| endpoint share with the velocity rebuilt | 0.54 | 0.52 | 0.49 | 0.50 | 0.51 | 0.52 | 0.53 |
| calibration error as the model runs it | 0.021 | 0.025 | 0.016 | 0.021 | 0.063 | 0.056 | 0.022 |

![Left: the penalty against the 7-step walk by count, for the walk as the model runs it and with the velocity rebuilt, on a log scale; right: the end-state distance from the 56-step walk by count, for both](../../figures/depth_knob_theory/kt_velocity.png)

**Figure 7.6.** The walk as the model runs it against the walk with the velocity rebuilt, SR2-NP-L8-LN0 at step 22,500.

- **The fault is the whole of the failure to converge.** As the model runs it, the penalty grows with the count, to 3.09 nats at 56 steps, and the end states do not approach the 56-step walk's. Rebuilt, the same weights give 0.055 nats at 56 steps.
- **It acts more on the fine walks than on the coarse ones,** as the factor $N / 7$ says: at 4 and 5 steps, 0.10 and 0.025 nats of the penalty are the fault's; at 14 steps, 0.32 of 0.35.
- **Its signature is a long straight path.** A token leaving layer 0 eight times too fast travels far in the walk's first steps, and the end state is then mostly that move: the endpoint term is 2.76 at 56 steps against 0.34 rebuilt, 96 per cent of the kinetic energy. The kinetic split of §7.8 would have flagged the fault by itself.
- **The calibration term against the trained walk turns positive** as the fault grows: +0.11, +0.14 and +0.17 nats at 21, 28 and 56 steps, six standard errors each. By §3.6, the trained walk stopped short relative to them: extrapolating past it, away from a faulty walk, lowers the loss further.

## 7.10 What it means for the knob

**The plain arm is already close to a knob.** Before any training on the walk, with the velocity rebuilt, the trained count is the best, the coarse walks cost 0.265 and 0.067 nats, and the walks above 7 cost less than 0.06. Corollary 5a's parabola, centred on the trained count, describes the whole curve.

**Where the screen's calls stand at the branch point.** Each call's quantity, read on step 22,500 before any training, both ways. The calls were written for the walk as the model runs it; they are scored on arm KB's best checkpoint, not here.

| call | quantity | as the model runs it | velocity rebuilt | threshold |
| --- | --- | ---: | ---: | --- |
| KB1 | largest rise from one count to the next over 4, 5, 7, 10 and 14, nats | 0.291 | 0.021 | at most 0.005 |
| KB4 | 4 steps against 14 steps, nats | 0.016 | 0.235 | at most 0.10 |
| KB5 | 21 steps against 14 steps, nats | 1.285 | 0.004 | at most 0.05 |

KB2 and KB3 compare arm KB with SR2-NP-L8-LN0 and have no branch-point value. Two of the three readings change sides with the fault. As the model runs it, KB4 holds before any training and KB5 is far out; with the velocity rebuilt, KB5 holds before any training and KB4 is out by 0.135 nats. A relaunch on the rebuilt walk (the velocity note's option 1) therefore needs its calls looked at again. The proposal keeps the thresholds and revises the probabilities ([The_Depth_Knob_Screen.md](../The_Depth_Knob_Screen.md), §6).

**What the theory adds for a relaunch.**

- **The teacher starts almost level.** The 14-step walk is 0.029 nats behind the trained walk, not 0.350. The ramp on the divergence weight (part 2, §2.2) has little to protect against.
- **The coarse gap is mostly divergence, and part of it is already in the teacher's favour.** Against the 14-step walk, the 5-step walk's gap of 0.037 nats is a divergence of 0.075 less a calibration term of 0.038. The knob's divergence term trains the larger of the two.
- **Where training must move the curve.** Corollary 5c says a free error puts the best count below the fine one. The plain arm's best count is at 7, between the coarse and fine counts. The knob succeeds if training moves the minimum to 14 or beyond while flattening the coarse side, which by §4.5 needs the coarse walks' error to be mostly unsteerable.
- **The excess stays near its value at the trained count.** From 7 to 56 steps it falls by a quarter (§7.8). A kinetic penalty on the excess (part 5, §5.4) acts on the curvature of the flow's paths, not on a discretisation error that more steps would remove.

## 7.11 Limits

- **One arm, two checkpoints, no knob training.** Everything here is the plain arm before the knob. Arm KB's checkpoint, as trained and rebuilt, is the reading that tests the theory's statements about the knob's objective.
- **The order below one is not explained** (§7.7). The fits use five counts and one reference; the local orders rest on three doublings.
- **Calibration is top-1.** The expected calibration error reads only the top token's confidence; the joint calibration of Proposition 2 is read through the calibration term, not through the bins.
- **The kinetic quantities are per coordinate and averaged over tokens.** Proposition 7 holds token by token; the table gives means of the per-token ratios.

## 7.12 Files

- The check: `notebooks/conservative_arch/scaleup/debug/depth_knob_theory_check.py`.
- Its outputs, for each reading a JSON file and the printed summary: `notebooks/conservative_arch/scaleup/results/<SR2-NP-L8-LN0 tag>/depth_knob/depth_knob_theory_sr2-np-l8-ln0-<reading>.json` and `..._output.txt`, with the readings `step22500-reenc`, `best-reenc`, `step22500-reenc-line` and `step22500` (the walk as the model runs it).
- The figures: `figures/depth_knob_theory/kt_decomposition.png`, `kt_line.png`, `kt_calibration.png`, `kt_order.png`, `kt_kinetic.png` and `kt_velocity.png`, made by `figures/_make_depth_knob_theory_figs.py`.
- The velocity fault and its own check: [The_Velocity_Across_a_Change_of_Step.md](../The_Velocity_Across_a_Change_of_Step.md).
