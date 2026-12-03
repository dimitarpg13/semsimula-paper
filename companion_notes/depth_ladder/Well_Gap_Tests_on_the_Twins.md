# The Well-Gap Theory Tested on the First- and Second-Order Twins

**Status 2026-12-01: calls WG1 to WG8 confirmed by the author before any measurement, and scored (§6). Hits: WG1, WG5, WG6, WG7. Misses: WG2, WG3, WG4, WG8.** The theory's corpus channels are not seen in these models; WG1's hit is a difference between the layers, not the per-well relation the gate predicts; every well is far from the harmonic regime; the realized memory and damping, measured directly, are as the second-order step and its dial say (§6.7).

## Contents

- [1. The question](#1-the-question)
- [2. Models and data](#2-models-and-data)
- [3. What is measured](#3-what-is-measured)
- [4. Calls](#4-calls)
- [5. How it is run](#5-how-it-is-run)
- [6. Results](#6-results)

## 1. The question

Book §27 (*When First-Order Dynamics Suffices*, the theory part, §27.1 to §27.6) and its source note [../Corpus_Statistics_and_the_First_vs_Second_Order_Well_Gap.md](../Corpus_Statistics_and_the_First_vs_Second_Order_Well_Gap.md) give a theory of when a first-order model learns the same wells as its second-order twin. Its parts:

- **The harmonic degeneracy.** Where the force is linear over a layer's step, the two orders learn the same potential up to a rescaled mass.
- **The anharmonicity gate.** The first difference that cannot be absorbed comes from the force's nonlinearity over one step. Its size is set by the anharmonicity number of each well,
$$A_{i} = \bar{s} \sqrt{\lambda_{\max}(P_{i})},$$
  the per-layer step $\bar{s}$ measured in units of the well's narrowest width. Where $A_{i} \ll 1$ the gap vanishes whatever the corpus.
- **The master inequality.** It bounds the gap $d_{i}$ between matched wells of the twins by an identifiability factor (the conditioning $\kappa_{i}$ of the context Gram matrix seen by well $i$), an order gap (proportional to $A_{i}$ and to the realized damping to the power $-3$), and a noise floor.
- **The corpus channels.** A corpus with more predictive information forces larger steps (Channel A). A corpus whose correlations decay slowly makes the context channels collinear and $\kappa_{i}$ large (Channel B). Long-range dependence therefore enters twice, with the same sign. Occupancy cancels from the systematic gap.

The note's quantitative reading rested on $\gamma_{\mathrm{geo}}$, which book §28 withdraws as a measurement. The theory itself does not need it, and its predictions can be read from trained checkpoints without training anything. The book now has first- and second-order twins on three corpora. This note tests the theory on them.

**The adaptation to the Gen 3 twins.** The theory was written for the velocity-Verlet step $h_{\ell+1} = \mathrm{LN}(h_{\ell} + \rho \delta_{\ell} + \beta f_{\ell})$, with the first-order twin dropping $\rho \delta_{\ell}$. The twins here use the closed-form CfC/BAOAB step. Their stiff modes are integrated as exact damped oscillators and the rest by an explicit kick. The first-order twin (FO-b) is the same model trained as a gradient flow, with no inherited velocity. The quantities the theory uses carry over unchanged:

- the per-layer step;
- each well's precision $P_{k} = \mathrm{diag}(a_{k}) + B_{k} B_{k}^{\top}$, and with it $A_{k}$;
- responsibilities, occupancy and the context Gram matrix;
- the wells themselves, compared across twins after the rotation and relabelling that leave the dynamics unchanged.

What does not carry over is the explicit form of the memory kernel. So the realized memory is measured directly, by replaying each layer with the inherited velocity set to zero (§3.5).

## 2. Models and data

Nine twin pairs, each a second-order model and its first-order twin trained with everything else the same, $L = 2$, $d = 384$:

| corpus | pairs |
| --- | --- |
| OpenWebText | bare core (SR2 / FO-b-OWT); 64, 16 and 2 Poisson-mode wells (PMX, PMX-K16, PM2-PMX16 and their FO-b twins); 16 wells without the pair force (PMX-K16-NP / FO-b-PMX-K16-NP) |
| TinyStories | bare core (SO-TS / FO-b-TS); 2 wells (PM2-PMX16 on TinyStories and its twin) |
| Python code | bare core (SO-CODE / FO-b-CODE); 2 wells (PM2-CODE / FO-b-PM2-CODE) |

**Four same-order reference pairs** give the scale of the difference between two runs of the same order that differ by something other than the order:

- SR2 / SR2-NP and PMX-K16 / PMX-K16-NP (second order, the pair force removed);
- FO-b-PMX-K16 / FO-b-PMX-K16-NP (first order, the pair force removed);
- FO-TS / FO-b-TS (two first-order variants on TinyStories).

No pair here differs only by the seed, so these are a reference scale, not a seed noise floor.

**Tokens.** Each model reads its own corpus's validation split: 96 windows of 160 tokens from offset 300,000 + 700 i, positions 32 to 159, so 12,288 tokens, as in the template and depth tests. Each model uses its best checkpoint; the code two-well pair has only step-tagged checkpoints, and the latest is used (step 18,000). SO-TS ran 19,250 steps as an extension of a 16,250-step schedule, and its folder holds both runs' best checkpoints; the extension's is used (step 18,000, perplexity 5.13), the run the series reports.

## 3. What is measured

Everything below is taken at the state $h_{t}^{(\ell)}$ that enters layer $\ell$, for each token $t$. The well parameters come from the bank's own components at that layer's context (`bank._components`), as in the template tests.

### 3.1 Step, responsibilities, occupancy

- **The per-layer step** is $s_{t}^{(\ell)} = \lVert p_{t}^{(\ell)} - h_{t}^{(\ell)} \rVert$, with $p$ the state at the end of the layer before its LayerNorm. $\bar{s}$ is its median.
- **The responsibility** of well $k$ is the softmax over wells of $\log w - q/2$, where $w$ is the well's share and
  $$q = (h - \mu)^{\top} P (h - \mu)$$
  is the token's squared distance from the well's centre in units of its precision $P$. This is the well's posterior weight at the token's state.
- **The occupancy** $n_{k}$ is the mean responsibility over tokens.
- **The head wells** of a layer are the four with the highest occupancy. The theory says the gap is visible, if anywhere, in the frequently visited wells.

### 3.2 Anharmonicity

- **Definition:** $A_{k}(t) = s_{t} \sqrt{\lambda_{\max}(P_{k}(t))}$.
- **How $\lambda_{\max}$ is computed:** 400 power iterations on $v \mapsto a_{k} \odot v + B_{k} (B_{k}^{\top} v)$. Checked against `eigvalsh` on all wells of 20 tokens per layer, the largest relative error is below $3 \times 10^{-6}$.
- **Reported:** the responsibility-weighted median over tokens and wells, the responsibility mass with $A \gt 1$, and per well the median over the tokens where it dominates.
- **Why:** this is the theory's gate. Its §15.2 calls it the measurement to make before anything else.

### 3.3 The context Gram matrix

- **The context** $\xi$ that the bank reads has five channels of 384 dimensions, 1,920 in all.
- **What is computed:** its covariance, and for each head well the covariance weighted by the well's responsibility (the theory's $\Sigma_{i}$).
- **Reported:** the participation ratio of the eigenvalues, and $\kappa = \mathrm{tr}/\lambda_{\min}$ on the numerically supported subspace (eigenvalues above $10^{-6}$ of the largest).
- **Why:** this is the identifiability factor of the master inequality, and Channel B predicts it grows with the corpus's long-range dependence.

### 3.4 The twin well gap

For a pair (first model, second model) at layer $\ell$:

1. **Rotation.** The orthogonal Procrustes rotation $R$ maps the second model's centred states onto the first's, on all 12,288 tokens. The relative residual is reported; a large residual means the two state spaces cannot be compared by a rotation.
2. **Carrying the wells across.** The second model's wells are carried into the first's frame: $\mu' = (\mu - m_{2}) R + m_{1}$, and the stiff factors are rotated the same way.
3. **The cost of each well pair** $(i, j)$, on the first 2,048 tokens, is the median over tokens of four terms:
   - the centre offset in the first well's curvature units: with $\delta$ the difference of the two centres, $\delta^{\top} P_{i} \delta$;
   - the stiff-subspace mismatch: one minus the mean squared cosine of the principal angles between the two wells' stiff subspaces (each of rank 4);
   - the curvature mismatch, $(\log \lambda_{\max} P_{i} - \log \lambda_{\max} P_{j})^{2}$;
   - the share mismatch, $((w_{i} - w_{j}) / w_{i})^{2}$.
4. **Matching.** The Hungarian assignment matches the wells one-to-one, and $d_{i}$ is the square root of the matched cost.
5. **The pair's gap** is the mean of $d_{i}$ over the first model's head wells.

This is the theory's descriptor metric (§3.2 of the source note), with its precision term replaced by the stiff-subspace and curvature terms. The diagonal part of the precision does not transform simply under a rotation, so it enters only through the centre term and $\lambda_{\max}$.

### 3.5 The realized memory (layer 1)

- **The replay.** Each second-layer step is replayed with the inherited velocity set to zero ($h_{\mathrm{prev}} = h$), giving $p_{0}$. The replay with the actual inherited velocity reproduces the recorded step exactly, and for the first-order twins zeroing it changes nothing (both checked).
- **The velocity share** is $\lVert p - p_{0} \rVert / \lVert p - h \rVert$: the part of the step the inherited velocity carries.
- **The retention** is $\lVert p - p_{0} \rVert / \lVert h - h_{\mathrm{prev}} \rVert$: what remains of the carried displacement after the layer acts on it.
- **The comparison value.** In free flight, with no force, the BAOAB step leaves $(1 + e^{-\gamma \Delta t})/2$ of it. That is 0.835 at the ladder's $\gamma = 0.1$ and $\Delta t = 4$.
- **What it does and does not capture.** The retention includes the friction and the force's action within the layer: the exact damped rotation of the stiff modes, and the kick. The LayerNorm at the previous layer's end is already inside the carried velocity.
- **Why:** this is the direct measurement the source note asked for in its §15.1, where the withdrawn $\gamma_{\mathrm{geo}}$ had stood in.

### 3.6 The corpus pre-check (no model)

- **The embedding.** The three corpora share the GPT-2 tokenizer. 131,072 validation tokens of each, from offset 300,000, are embedded with GPT-2 small's token matrix, centred, and reduced to 256 principal components.
- **The autocorrelation** is $C(\tau) = \mathbb{E}\langle e_{t}, e_{t+\tau} \rangle / \mathbb{E}\lVert e_{t} \rVert^{2}$, for $\tau = 1$ to 1,024. A power-law exponent $\eta$ is fitted on $8 \le \tau \le 512$.
- **The filter-bank Gram** is the 5 by 5 correlation matrix of five exponential moving averages of the stream, with retentions 0.50, 0.75, 0.95, 0.99 and 0.995 (the context channels' initial decays). Its condition number and participation ratio are reported.
- **Why:** this is the theory's Channel B, computed from the corpus alone (its §15.3).

## 4. Calls

Proposed and confirmed 2026-12-01, before anything was measured. One seed per model. Each call names the part of the theory it tests.

- **WG1 (the anharmonicity gate, per well; theory §6.3).** Pooled over the nine twin pairs, both layers and the four head wells of each (72 wells), the matched gap $d_{i}$ rises with the second-order well's median $A_{i}$: Spearman correlation at least 0.3. P = 0.40.
- **WG2 (Channel A: the step grows with the corpus).** In the bare cores, the median per-layer step is ordered TinyStories < OpenWebText < code at both layers, in both the second-order model and its twin (four orderings, all must hold). P = 0.45.
- **WG3 (Channel B, from the corpus alone).** $C(64)/C(1)$ is ordered TinyStories < OpenWebText < code, and the condition number of the filter-bank Gram is ordered the same way. P = 0.55.
- **WG4 (the gap grows with the corpus; theory prediction 1).** The bare-pair gap, averaged over the two layers, is ordered TinyStories < OpenWebText < code. P = 0.35.
- **WG5 (order changes the wells more than the pair force does).** The bare OpenWebText twin gap (SR2 / FO-b-OWT) exceeds the same-order reference gap SR2 / SR2-NP at both layers. P = 0.55.
- **WG6 (the inherited velocity carries part of the step).** In every second-order model, the median velocity share of the second layer's step is at least 0.20. P = 0.70.
- **WG7 (the realized damping is not much stronger than the dial).** In each bare second-order model (SR2, SO-TS, SO-CODE), the median retention of the carried displacement is at least 0.60, against 0.835 in free flight. The withdrawn reading had put the realized damping well above the dial. P = 0.55.
- **WG8 (Channel B, in the trained models).** In the bare second-order models, the condition number $\kappa$ of the context Gram matrix is ordered TinyStories < OpenWebText < code at both layers. P = 0.40.

**What the outcomes mean.**

- **Support for the gate.** WG1 and WG4 together are the direct test of the master inequality's numerator, so a hit on both supports the theory's anharmonicity gate.
- **The corpus channels.** WG2, WG3 and WG8 test the two corpus channels separately.
- **What a miss on WG1 would mean.** If WG1 misses and the Procrustes residuals are small, the wells' differences do not follow the gate. That would be a failure of the theory's numerator. If the residuals are large, the twins' state spaces are not related by a rotation, and the gap is not well defined at this depth.
- **The book's question.** WG6 and WG7 answer what the book now lacks: a measurement of the realized memory and damping that does not depend on the withdrawn $\gamma_{\mathrm{geo}}$.

## 5. How it is run

On machine A's CPU, one model at a time, six threads, under a memory watchdog.

1. **`debug/well_gap_extract.py OUTDIR FOLDER name=<stem>`**, once per model (20 models). Checks run on every model type before the queue:
   - the replay with the actual inherited velocity reproduces the recorded step (difference 0.0);
   - the power iteration matches `eigvalsh` (relative error below $3 \times 10^{-6}$);
   - zeroing the velocity changes nothing in a first-order model (0.0).

   Peak memory is about 7 GB, and it writes `results/well_gap/wellgap_<stem>.npz`.
2. **`debug/well_gap_analysis.py results/well_gap`** computes §3.1 to §3.5 and the pair gaps.
3. **`debug/well_gap_corpus.py results/well_gap`** computes §3.6.

4. **`debug/well_gap_score.py results/well_gap`** scores the calls as worded in §4, then runs the two checks of §6.2.

The extractions (`wellgap_<stem>.npz`, 13.6 GB in all) are not kept in git; the summaries and scores beside them are. The figures come from `figures/_make_well_gap_figs.py`. FO-TS needed one rule in `copy_split.tag_repl` (the tag token `fo` sets `FIRST_ORDER_MEMORYLESS`).

## 6. Results

Run 2026-12-01 on machine A, one model at a time: 20 extractions at about 4 minutes and 7 GB each, the analysis 3 minutes and 1.8 GB, the corpus pre-check 1 minute and 4.5 GB. On every model the replay and first-order checks of §5 read 0.0; the power iteration's largest relative error is below $1.4 \times 10^{-5}$, except on FO-TS's second layer ($2.3 \times 10^{-4}$). Outputs in `notebooks/conservative_arch/scaleup/results/well_gap/`.

### 6.1 The calls

| call | what it tests | measured | verdict |
| --- | --- | --- | --- |
| WG1 | the gap rises with the anharmonicity number, per well | Spearman 0.69 over 36 head wells | HIT |
| WG2 | Channel A: steps ordered TinyStories, OpenWebText, code | none of the four orderings holds | MISS |
| WG3 | Channel B from the corpus | the Gram condition number is ordered, the autocorrelation ratio is not | MISS |
| WG4 | the bare gap ordered by corpus | TinyStories 3.11, OpenWebText 3.83, code 3.61 | MISS |
| WG5 | order changes the wells more than the pair force | 1.74 against 1.46 at layer 0, 5.93 against 5.41 at layer 1 | HIT |
| WG6 | the velocity carries at least 0.20 of the second step | 0.24 to 1.30 in all ten second-order models | HIT |
| WG7 | retention at least 0.60 in the bare second-order models | 0.82, 0.85, 0.76 | HIT |
| WG8 | Channel B in the trained models | not ordered at either layer | MISS |

WG1 counts 36 of the 72 head wells: the other 36 dominate no token, so they have no median anharmonicity (§6.2).

### 6.2 What the gap measure meets at the second layer

At the second layer the bank's eight wells are not used as eight. The responsibilities put almost every token in one or two wells. In the wells arms one well holds a share of 0.9999 and an occupancy of 1.0; in the bare cores two wells hold occupancies near 0.8 and 0.2. So "the four head wells by occupancy" of §3.4 include wells that no token visits. For those the share term $((w_{i} - w_{j}) / w_{i})^{2}$ divides by a share near zero. In the OpenWebText two-well pair the matched share term averages $6.2 \times 10^{6}$, and that pair's layer-1 gap reads 698. The centre term of an unvisited well is also arbitrary.

Two checks of how the calls are read, made after the scoring (`well_gap_score.py`; the verdicts above stand as worded):

- **WG4 and WG5 over the occupied head wells only** (occupancy at least 0.05). WG4 still misses: TinyStories 2.03, OpenWebText 2.24, code 1.80. WG5 still hits, narrowly: 1.20 against 1.04 at layer 0, 3.28 against 3.03 at layer 1.
- **WG1 within each layer:** below.

### 6.3 The anharmonicity gate (WG1)

![The matched twin gap of each head well against its anharmonicity number, by layer](../figures/well_gap/wg_gate.png)

- **The pooled hit is a difference between the layers.** Within the first layer the Spearman correlation is 0.30 (21 wells, $p = 0.19$); within the second it is $-0.41$ (15 wells, $p = 0.13$). The pooled 0.69 comes from the second layer having both larger anharmonicity numbers (10 to 19, against 3 to 10) and larger gaps (1.7 to 5.2, against 1.1 to 1.9). The per-well relation the gate predicts is not seen within a layer.
- **No well is near the harmonic regime.** In every model and both layers the responsibility mass with $A \gt 1$ is at least 0.999. The responsibility-weighted median of $A$ is 3.0 to 14.3 at the first layer and 11.7 to 29.6 at the second. A step crosses many times the narrowest width of every well, so the regime where the theory says the two orders learn the same potential, $A \ll 1$, does not occur at two layers with a step of 4. The gate is open everywhere, and it cannot be tested from below.
- **A caveat on $A$.** It uses the narrowest width, $\lambda_{\max}(P)$, which a single stiff direction of the low-rank part sets. A step mostly along soft directions meets less curvature than $A$ says.

### 6.4 The corpus channels (WG2, WG3, WG8)

- **WG2, the step.** In the bare second-order cores the median step is 5.18, 6.28 and 5.85 (TinyStories, OpenWebText, code) at the first layer and 18.0, 17.6 and 19.9 at the second; in the first-order twins 8.68, 10.45 and 5.13, and 24.4, 18.8 and 34.4. No ordering holds. TinyStories does not take the smallest steps.
- **WG3, the corpus alone.** The condition number of the filter-bank Gram is ordered as called: 179, 214 and 359. The autocorrelation ratio $C(64)/C(1)$ is not: $-0.21$, 1.62 and 1.41. TinyStories' lag-1 autocorrelation of the embedded stream is negative ($-0.026$), and OpenWebText's is 0.006, smaller than its lag-64 value (0.010). At lag 1 the embedding correlation reads the alternation of word classes, not long-range dependence, so the ratio cannot carry the call. A remark after the scoring, not a rescoring: the fitted decay exponent $\eta$ orders the corpora as the theory expects, TinyStories decaying fastest (0.57), then OpenWebText (0.26), then code (0.14).
- **WG8, the trained context.** The condition number of the context Gram in the bare second-order models is $2.6 \times 10^{7}$, $7.8 \times 10^{6}$ and $2.0 \times 10^{7}$ at the first layer and $6.5 \times 10^{5}$, $4.7 \times 10^{5}$ and $6.2 \times 10^{5}$ at the second (TinyStories, OpenWebText, code). TinyStories is the worst conditioned, not the best. Channel B, which the corpus-only Gram shows, does not reach the trained models' context.

### 6.5 The twin gaps against the references (WG4, WG5)

![The twin gap over the occupied head wells, twin pairs against same-order references, by layer](../figures/well_gap/wg_gaps.png)

The twins' gaps sit inside the range of the same-order references. At the first layer the twins read 1.07 to 1.67, the references 1.03 to 1.84; at the second the twins read 1.77 to 3.28, the references 1.69 to 3.03. Training an arm first-order changes its wells about as much as removing the pair force from a second-order arm, or as the difference between the two first-order variants on TinyStories. WG5 hits by 16% at the first layer and 8% at the second over the occupied wells (19% and 10% as worded), inside the spread of the references.

The Procrustes residuals are 0.16 to 0.36 at the first layer and 0.42 to 0.61 at the second, for twins and references alike: a rotation leaves 16 to 61% of the variance of two separately trained models unexplained. That is a property of separate training, not of the order.

### 6.6 The realized memory (WG6, WG7)

![The second layer's velocity share and retention in every second-order model](../figures/well_gap/wg_memory.png)

- **The bare cores use their velocity.** The inherited velocity carries 24 to 36% of the second layer's step (SO-CODE 0.24, SO-TS 0.27, SR2 0.32, SR2-NP 0.36).
- **The realized damping is the dial's.** The bare cores retain 0.76 to 0.85 of the carried displacement, against 0.835 in free flight under the dial alone ($\gamma = 0.1$, $\Delta t = 4$). The force within the layer removes at most a tenth more. The withdrawn reading, which put the realized damping well above the dial, is contradicted by this direct measurement.
- **In the wells arms the velocity and the rest of the step partly cancel.** The velocity share is 0.58 to 1.30, above 1 in PM2-PMX16 and PMX-K16-NP: setting the velocity to zero moves the end of the step farther than the whole step goes. The retention is 0.65 in PMX (64 wells) and 1.12 to 1.46 in the others, so the layer amplifies the carried displacement. A likely cause, not measured here, is the wells' indefinite curvature: PMX integrates the wells' quadratic exactly, its rank part enters with negative sign, and over a step of 4 a negative-curvature direction grows a displacement instead of turning it.

### 6.7 What it means for book §27

- **Not supported at two layers: the corpus channels** (WG2, WG8 and the ratio of WG3) and **the gate as a per-well relation** (WG1 within each layer). The twins' wells differ at the scale of two same-order runs (WG5, §6.5). The theory's degenerate regime is not reached in any model (§6.3), so these tests do not refute the harmonic degeneracy; they show the models live outside it.
- **Supported, and measured without $\gamma_{\mathrm{geo}}$:** a second-order model uses its inherited velocity for a quarter to a third of its second step, and its realized damping is the dialled one (WG6, WG7).
- **Where the gate can be tested.** At eight layers each layer's step is 1 instead of 4. If the per-layer step shrinks in proportion, the anharmonicity numbers fall to about 1 to 4, near the gate. SR2-NP-L8's per-layer step can be read with this script on its checkpoint; testing the gate from below needs a first-order twin of SR2-NP-L8, which has not been trained.

### 6.8 Caveats

- **One seed per model.** The references are not seed pairs (§2), so the noise floor of the gap is not known.
- **Different training lengths.** The TinyStories and code arms ran 19,250 steps (315M tokens), the OpenWebText arms 32,500 (532.5M). The step and the context statistics may still change with training.
- **The window.** 12,288 tokens per model, positions 32 to 159 of windows of 160, so the long-range context the channels are meant to carry is short here.
