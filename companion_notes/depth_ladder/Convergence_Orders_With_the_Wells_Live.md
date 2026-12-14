# Convergence Orders of the Per-Layer Flow, With the Wells Live

**What this note is.** The convergence orders of the trained per-layer flow, first and second order, read again with the wells recomputed at every substep and without a reference solution. The first reading (2026-10-24, [First_vs_Second_Order_Series.md](First_vs_Second_Order_Series.md), §11) held the wells' occupations at a point that moves with the substep, and measured each error against a reference at 128 substeps per layer. The orders with the wells live were read on 2026-12-04 the same way and left undigested; the reference-free reading ran on 2026-12-12, on the CPU. The book states this reading in §27 (`tab:fos-convergence-order`, p. 461 of v6.3) and keeps the first as a record.

---

## Contents

1. [The question](#1-the-question)
2. [Definitions](#2-definitions)
3. [Method](#3-method)
4. [Against the reference: frozen and live](#4-against-the-reference-frozen-and-live)
5. [Without a reference](#5-without-a-reference)
6. [What it means](#6-what-it-means)
7. [Limits](#7-limits)
8. [Files](#8-files)

---

## 1. The question

The second-order models' [per-layer flow](The_Per_Layer_Flow_Test.md#n-per-layer-flow) settles as the substeps get finer; the first-order models' does not, within the substeps tried. The candidate explanation is the integrators' order: the second-order step is a palindromic splitting, accurate to second order, and the first-order step takes one explicit step for everything but the exact relaxation, accurate to first order. Before training the two show their textbook orders, 2 and 1. Trained, the first reading found about 1 against about 0.5.

Two things could bend that reading. The wells' occupations were held from each layer's first force evaluation, half a substep in, a point that moves with the substep and adds a term of order $1/k$ to the equation being refined ([The_Per_Layer_Flow_Test.md](The_Per_Layer_Flow_Test.md), §3.7). And each error was measured against a reference at a finite number of substeps, which biases the orders read near it (§2). This note removes both.

## 2. Definitions

**Substeps.** The models have two layers. The per-layer flow with $k$ substeps per layer runs each trained layer step as $k$ steps of a $k$-th of its length; $N = 2k$ substeps in all. At $k = 1$ it is the trained model.

**The logits.** $y_k$ is the array of output logits on the fixed batch (4 sequences of 256 tokens) with $k$ substeps per layer.

**Wells frozen and live.** Frozen: the model's own path through `substeps_per_layer`, the wells' quadratic and occupations held from the layer's first force evaluation. Live: both recomputed from the current state at every substep, the definition of the per-layer flow since 2026-12-02 (`refinement_flow_confirmation.WellsLiveCtx`).

**Error against a reference.** With a reference at $R = 128$ substeps per layer,

$$
e_k = \frac{\lVert y_k - y_R \rVert}{\lVert y_R - y_1 \rVert} ,
$$

so that $e_1 = 1$. The observed order between $k$ and $2k$ is $\log_2 (e_k / e_{2k})$.

**The finite reference.** Suppose the flow converges with order $p$: $y_k = y_\infty + C k^{-p} u$ for a fixed direction $u$. Then $e_k$ is proportional to $k^{-p} - R^{-p}$, not to $k^{-p}$, and the observed order is

$$
\log_2 \frac{k^{-p} - R^{-p}}{(2k)^{-p} - R^{-p}} .
$$

It exceeds $p$, and the more so the closer $2k$ comes to $R$. At $k = R/4$ it is $\log_2 (2^p + 1)$: 1.58 for a true order of 1, 2.32 for 2. For an error that has stopped falling as a power law ($p$ near 0), it reads 0.42, 0.58 and 1.00 at $k = 8$, 16 and 32. An observed order rising towards the reference is what the reference alone produces.

**Successive differences.** Without a reference,

$$
d_k = \frac{\lVert y_k - y_{2k} \rVert}{\lVert y_R - y_1 \rVert} ,
$$

and the order between $k$ and $2k$ is $\log_2 (d_k / d_{2k})$. Under the same assumption $d_k$ is proportional to $k^{-p}$, and this order is $p$ at every $k$.

## 3. Method

**Models.** The four two-layer OpenWebText models of the first-against-second-order series with wells, at 0.53B tokens, best checkpoints: [PMX-K16](../../EXPERIMENTS.md#pmx-k16) and its first-order twin [FO-b-PMX-K16](../../EXPERIMENTS.md#fo-b-pmx-k16) (16 wells), [PM2-PMX16](../../EXPERIMENTS.md#pm2-pmx16) and [FO-b-PM2-PMX16](../../EXPERIMENTS.md#fo-b-pm2-pmx16) (2 wells).

**Data.** One batch of 4 validation sequences of 256 tokens, drawn by the notebook's `get_batch` with seed 20261009, the same for every $k$ and every model.

**Steps.** For $k = 1, 2, 4, \ldots, 64$ and the reference $k = 128$, one forward pass each, with the substeps detached from one another so that memory does not grow with $k$. Detaching leaves the logits unchanged; the script checks this to 0 at $k = 1$ and 2 before every run.

**Code.** `notebooks/conservative_arch/scaleup/debug/flow_convergence_order.py`, options `wells=live` or `wells=frozen`, `detach`, and `double=1` for float64. It prints both tables, the error against the reference and the successive differences, and writes them with the perplexities to a JSON.

**Runs.**

| date | precision | wells | models | what was read |
| --- | --- | --- | --- | --- |
| 2026-10-24 | float32 | frozen | all four | error against the reference |
| 2026-12-04 | float32 | live | all four | error against the reference |
| 2026-12-12 | float64 | live | all four | both tables |
| 2026-12-12 | float64 | frozen | the 16-well pair | both tables |

**Why float64.** In float32 the untrained second-order flow shows a rounding floor at the finest substeps (the book's table states its untrained value in float64 for that reason); the errors there are about $10^{-3}$ of the first one.

**Why.** Up to v6.2 the book's orders, the class gap it read from them and its remark that both orders rise with $k$ all came from the first reading. Since v6.3 the book states this reading and keeps the first as a record.

## 4. Against the reference: frozen and live

The observed order against the reference at 128 substeps per layer, between $k$ and $2k$, as the first two readings took it (float32):

| model | wells | from 4 to 8 | from 8 to 16 | from 16 to 32 | from 32 to 64 |
| --- | --- | ---: | ---: | ---: | ---: |
| PMX-K16 (second order) | frozen | 0.97 | 0.94 | 1.16 | 1.55 |
| PMX-K16 | live | 3.24 | 1.36 | 1.71 | 1.20 |
| PM2-PMX16 (second order) | frozen | 0.91 | 0.88 | 1.13 | 1.54 |
| PM2-PMX16 | live | 1.99 | 1.58 | 2.11 | 1.16 |
| FO-b-PMX-K16 (first order) | frozen | 0.42 | 0.49 | 0.58 | 0.75 |
| FO-b-PMX-K16 | live | 0.25 | 0.52 | 0.59 | 0.71 |
| FO-b-PM2-PMX16 (first order) | frozen | 0.17 | 0.91 | 0.24 | 0.16 |
| FO-b-PM2-PMX16 | live | 0.22 | 0.94 | 0.24 | 0.00 |

The float64 reruns reproduce these to 0.01 for every model but the two-well first-order one, whose flow differs at the finest substeps (reference perplexity 513 in float64 against 503).

**What the reference does to them.** Every frozen row rises towards the reference, the second-order ones from about 0.9 to 1.55: the pattern §2 predicts for a constant order near 1. Fitting $e_k = C (k^{-p} - 128^{-p})$ to $k = 8$ to 64 gives $p = 0.89$ for PMX-K16 and 0.85 for PM2-PMX16, with the largest misfit under 4% of the error. For the first-order rows no such fit holds. Their orders rise the way §2's pattern for an error that has stopped falling as a power law does (0.42, 0.58 and 1.00 at $k = 8$, 16 and 32), and the reading without a reference (§5) finds no order behind them.

## 5. Without a reference

The order from successive differences (float64; §2):

| model | wells | from 1 to 2 | from 2 to 4 | from 4 to 8 | from 8 to 16 | from 16 to 32 | from 32 to 64 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| PMX-K16 (second order) | live | 0.96 | 3.01 | 3.25 | 1.48 | 1.63 | 1.14 |
| PM2-PMX16 (second order) | live | 1.29 | 2.16 | 1.93 | 1.69 | 2.18 | 1.19 |
| PMX-K16 | frozen | 1.24 | 2.20 | 1.44 | 0.74 | 0.91 | 0.95 |
| FO-b-PMX-K16 (first order) | live | 1.11 | 0.67 | −0.02 | 0.65 | 0.76 | 0.31 |
| FO-b-PM2-PMX16 (first order) | live | 0.47 | 0.48 | 0.16 | 1.20 | 0.18 | −0.28 |
| FO-b-PMX-K16 | frozen | 1.36 | 0.71 | 0.25 | 0.57 | 0.70 | 0.41 |

The last refinement, from 64 to 128 substeps per layer, as a share of the first change of the logits:

| model | wells | change from 64 to 128 | perplexity at 64, at 128 |
| --- | --- | ---: | --- |
| PMX-K16 | live | 0.00056 | 78.80, 78.79 |
| PM2-PMX16 | live | 0.0011 | 120.01, 119.99 |
| PMX-K16 | frozen | 0.0079 | 76.17, 76.06 |
| FO-b-PMX-K16 | live | 0.090 | 209.65, 208.79 |
| FO-b-PM2-PMX16 | live | 0.163 | 520.31, 513.44 |
| FO-b-PMX-K16 | frozen | 0.061 | 225.91, 223.56 |

![Left: the change of the logits from k to 2k substeps per layer against k, log-log, for the six runs, with slopes 1 and 2; right: the observed order from successive differences.](../figures/depth_ladder_orders/convergence_orders.png)

*Figure 1. Left: the change of the logits when the substeps per layer double, as a share of the first change; the second-order flows (blue) fall at slope 2 or more until 16 substeps per layer, the first-order ones (orange) at well under slope 1. Right: the observed order. Filled markers, wells live; open, wells frozen. Script: `figures/_make_convergence_order_figs.py`.*

**Second order, wells live.** With two wells the order is close to 2 from 2 to 32 substeps per layer (1.7 to 2.2). With sixteen, the change falls eightfold from 2 to 4 substeps and tenfold from 4 to 8 (orders 3.0 and 3.3, a pre-asymptotic drop), then converges at 1.5 to 1.6. Both fall to about 1.2 at the last refinement, where the changes are about a thousandth of the first.

**Second order, wells frozen.** From 8 substeps on, the order is 0.74, 0.91 and 0.95: first order. This is the term the frozen occupation adds (§1), and it is the "about 1" of the first reading. The changes it leaves at 64 substeps are 14 times the live flow's.

**First order.** Neither first-order model has an order up to 128 substeps per layer. With sixteen wells the change falls by a factor of 3 from 8 to 64 substeps, at orders between 0.3 and 0.8; with two wells it stops falling from 16 substeps on, and the perplexity still moves by 7 at the finest refinement. Freezing the wells makes no difference of kind.

**The class gap.** At 64 substeps per layer the first-order flow's last change is 160 times the second-order flow's with sixteen wells and 150 times with two; the first reading put the ratio of their errors at 7.7.

## 6. What it means

- **The second-order flow converges at its integrator's order once the wells are live**, about 2 with two wells and about 1.5 with sixteen, down to 16 or 32 substeps per layer. The trained order of about 1 in the first reading was the frozen occupation's term, which belongs to that definition of the flow, not to the integrator.
- **The first-order flow shows no order in the range read.** Its "about 0.4 to 0.5" was the finite reference's reading of an error that is not yet falling as a power law; how far its flow lies from its limit is not determined at 128 substeps per layer.
- **The two classes differ by two orders of magnitude** at 64 substeps per layer, far more than the first reading's 7.7.
- **Both orders rising with $k$ was the reference's doing.** Without it the frozen second-order order is flat at about 0.9 from 8 substeps on, and the first-order orders do not rise.
- **Open: a small first-order term in the second-order flows.** At the finest refinement both second-order flows read about 1.2, in float64, so it is not rounding. The leading candidate is the pair force's partner selection: each token keeps only its highest-scoring partners, a hard selection scored from the current state (`parf/model_parf_multixi.py`, the `score_head` and `_sparse_topk_indices` calls in the pair force), so the force jumps when the selected partners change within a layer, and a jump costs an error of the order of the substep. This is not checked; counting the partner switches between successive substeps, or holding the partners for each layer, would check it.

**For the book.** `tab:fos-convergence-order` (p. 450) and the text after it (pp. 450 to 451) carry this reading: second order about 1.5 to 2 with the wells live, 0.7 to 0.9 with them held, first order no order up to 128 substeps per layer, a gap of 150 to 160 times at 64 substeps, and the order of about 1.2 at the finest refinement left unexplained. The earlier reading, about 1 against about 0.4 to 0.5 with an error ratio from 1.5 to 7.7 and both orders rising with $k$, stays in the book as a withdrawn record.

## 7. Limits

- One batch of 1,024 tokens and one checkpoint per model.
- The successive-difference order equals the true order only if the logits approach their limit along a fixed direction at a fixed power; the second-order rows fit that from 2 or 8 substeps on, the first-order rows do not.
- The second-order orders at the finest refinement rest on changes of about $10^{-3}$ of the first; float64 rules out rounding, not the batch.
- The first-order flows' limits are not determined here: their perplexity still moves at 128 substeps per layer.

## 8. Files

- Script: `notebooks/conservative_arch/scaleup/debug/flow_convergence_order.py`.
- Outputs, in each model's folder under `notebooks/conservative_arch/scaleup/results/`: `flow_convergence_order_trained.txt` (2026-10-24, frozen, float32), `flow_convergence_order_trained_wellslive.txt` (2026-12-04, live, float32), `flow_convergence_order_trained_wellslive_f64.txt` and `.json` (2026-12-12), and for the 16-well pair `flow_convergence_order_trained_wellsfrozen_f64.txt` and `.json` (2026-12-12).
- Figure: `figures/depth_ladder_orders/convergence_orders.png`, from `figures/_make_convergence_order_figs.py`.
