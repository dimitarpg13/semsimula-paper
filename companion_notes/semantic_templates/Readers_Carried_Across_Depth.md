# Readers Carried Across Depth: Test XD on SR2-NP-L8 and GPT-2 W2

**What this note is.** The results of test XD, set out in [Template_Hosts_Time_Flow_and_Energy.md](Template_Hosts_Time_Flow_and_Energy.md) §7.3, with calls XD1 to XD3 confirmed by the author on 2026-12-23 before any extraction or score. The coordinate frame the calls are scored in was agreed with the author before any score (§2.2). Scored 2026-12-23.

## In brief

- **The question.** A reader of the logical form at "Therefore" is fitted at one layer. Does it still read the next layer's states with nothing refitted? The expectation was yes for the conservative model, which applies one law at every step, and no for GPT-2, whose blocks compute maps about as different as unrelated ones.
- **The outcome.** XD1 hit, XD2 missed, XD3 missed. Carried one layer on, the SR2-NP-L8 reader keeps 0.93 of the margin over chance that a reader refitted at that layer has. The GPT-2 W2 reader keeps 0.90. The difference is 0.04, with interval $-0.02$ to $0.09$.
- **What it says.** At "Therefore", the directions that separate a valid form from its twin persist through the stack in both families. Over the same layers (3 to 8) the two means are equal, 0.89 and 0.90. GPT-2's residual stream keeps what earlier blocks wrote. The unrelated kicks of the host note concern the changes from block to block, not the state, which a reader reads. For reading a template at one position, the smooth flow gives the conservative model no advantage that this test can see.
- **Not called, for the record.** With layer $i$'s whitening applied to layer $j$ (scale and shape changes not removed), SR2-NP-L8 keeps 0.86 and GPT-2 0.68, a difference of 0.18 (interval 0.12 to 0.24). In the coordinates the extraction stored, both readers fall below chance, which is why the frame was settled before scoring.

## Contents

- [1. Definitions](#1-definitions)
- [2. Method](#2-method)
- [3. Checks](#3-checks)
- [4. Results](#4-results)
- [5. Readings not called](#5-readings-not-called)
- [6. What the outcome means](#6-what-the-outcome-means)
- [7. Caveats](#7-caveats)
- [8. Files and reproduction](#8-files-and-reproduction)
- [Appendix A. What a reader is and how it reads](#appendix-a-what-a-reader-is-and-how-it-reads)
- [Appendix B. How a twin AUROC is computed: a worked example](#appendix-b-how-a-twin-auroc-is-computed-a-worked-example)

## 1. Definitions

- **Depth premises.** Two clauses joined by a connective, a second sentence, then "Therefore", in six conditional and six disjunctive wordings ("unless" left out), built by `debug/template_depth_test.py`. There are 60 development and 60 test clause triples.
- **Valid form and twin.** MP against AC, MT against DA, DS1 against the affirmed first disjunct, DS2 against the affirmed second disjunct. Each twin differs from its valid form in one factor.
- **State at layer $\ell$.** The state of the token "Therefore" entering layer $\ell$: $h_0$ is the embedding and $h_8$ the state after the last layer. In GPT-2 it is the residual stream at the entry of each block, and after the last block before the final LayerNorm.
- **The reader.** The reader of [Summary_State_Test.md](Summary_State_Test.md), with `debug/template_summary_state.py`:
  - the state reduced to 64 principal components of the development premises;
  - one Gaussian cloud per kind of premise in a discriminant subspace;
  - the subspace's dimension chosen by the five-fold content-wise development score over 6, 10, 15, 20, 25 and 31.

  [Appendix A](#appendix-a-what-a-reader-is-and-how-it-reads) sets out what the reader is, how it is built and how it reads one premise, with a worked example at layer 6 of SR2-NP-L8.
- **Twin AUROC.** On test premises with known wordings, per test clause: the AUROC of the valid template's log odds, valid form against its twin, averaged over the four pairs. $A_{i \to j}$ is its mean over the 60 clauses when the reader is fitted at layer $i$ and reads layer $j$.
- **Transfer ratio.** The share of the margin over chance that the reader refitted at layer $j$ has, kept by the reader carried from layer $i$:

$$
R_{ij} = \frac{A_{i \to j} - 0.5}{A_{j \to j} - 0.5} .
$$

- **Entering layers.** A layer enters when its own $A_{j \to j}$ is at least 0.60, and a pair enters when both of its layers do. The reading of XD1 and XD2 is the mean of $R_{i,i+1}$ over the entering pairs.

## 2. Method

### 2.1 Models and data

- **SR2-NP-L8.** The conservative model at its best checkpoint, step 31,000, 0.53B tokens, the model of [SR2_NP_L8_Template_Battery_Results.md](SR2_NP_L8_Template_Battery_Results.md).
- **GPT-2 W2.** The matched GPT-2 at its best checkpoint, 0.53B tokens, the model of [GPT2_Template_Battery_Results.md](GPT2_Template_Battery_Results.md). It has eight blocks, width 384, and the ladder's schedule and tokens.
- **Extraction.** A fresh run of `debug/template_vectors_extract.py` on each model. It saves every particle's whitened state at every layer for 21,180 premises (the depth premises plus 1,200 ordinary-text windows of the same lengths). It also saves each layer's whitening, which the battery's extraction did not keep.

### 2.2 Coordinates

Each layer's state $h$ is whitened by that layer's ordinary-text statistics: mean $\mu$, eigenvectors $U$ (the columns) and eigenvalues $e$ of the covariance of 12,288 ordinary-text tokens, with $\Lambda = \mathrm{diag}(e + 0.1 \bar{e})$:

$$
z = (h - \mu) U \Lambda^{-1/2}, \qquad \tilde{z} = z U^{\top} .
$$

The extraction stores $z$, which is written in the layer's own eigenvector basis, in its own eigenvalue order and with arbitrary signs. The $z$ of two layers are in unrelated coordinates. The calls are scored on $\tilde{z}$: the same whitening, with the state's own axes kept (the symmetric whitening). The author agreed to this before any score, once the dry run on W2 had shown the problem. A rotation of the input leaves a reader's own score unchanged (§3), so only transfer depends on the frame. Two frames are reported beside it, not called (§5):

- **layer $i$'s whitening:** layer $j$'s state is whitened by layer $i$'s mean and covariance, so changes of scale and shape between layers are not removed;
- **the stored coordinates $z$.**

### 2.3 Scoring

For each layer $i$ the reader is fitted on the development premises' states, and it reads every layer's test states with nothing refitted. Intervals are 95% intervals from 4,000 resamples of the 60 test clause triples. The resamples are drawn once and used for both models and every frame, with the entering layers fixed at their full-sample values. The difference between the models is paired by clause. Code: `debug/template_depth_transfer.py`.

## 3. Checks

| check | SR2-NP-L8 | GPT-2 W2 |
| --- | --- | --- |
| own score, own axes against stored coordinates, largest difference | 0.00006 | 0.00009 |
| own score against the battery's twin reading, largest difference | 0.00008 | 0.0002 |
| whitening inverted and reapplied, largest error | 1e-14 | 1e-14 |

The fresh extractions reproduce the battery's readings, and the reader's own score does not depend on the frame.

**The coordinate frames.** The median cosine between a particle's whitened states at successive layers:

| frame | SR2-NP-L8 | GPT-2 W2 |
| --- | --- | --- |
| own axes kept | 0.92 to 0.99 | 0.03 from the embedding to block 1, then 0.78 to 0.94 |
| stored coordinates | -0.03 to 0.06 | -0.11 to 0.04 |

![The cosine between a particle's states at successive layers, in two coordinate frames](../figures/template_hosts/xd_frames.png)

**Figure 1 (measured).** A particle's whitened state at successive layers, with the state's own axes kept (solid) and in the stored coordinates (dashed). In the stored coordinates the states of two layers are unrelated in both models.

## 4. Results

**Entering layers.** The own twin AUROC by layer:

| layer | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| SR2-NP-L8 | 0.522 | 0.731 | 0.734 | 0.728 | 0.733 | 0.740 | 0.752 | 0.746 | 0.750 |
| GPT-2 W2 | 0.551 | 0.545 | 0.559 | 0.749 | 0.754 | 0.748 | 0.747 | 0.738 | 0.746 |

SR2-NP-L8 enters from layer 1, with seven pairs. GPT-2 enters from block 3, with five pairs, as expected before the extraction.

**The calls**, in the agreed frame (own axes kept):

| call | statement | reading | interval | P | outcome |
| --- | --- | --- | --- | --- | --- |
| XD1 | SR2-NP-L8, mean transfer one layer on, at least 0.7 | 0.934 | 0.908 to 0.959 | 0.60 | hit |
| XD2 | GPT-2 W2, the same mean, at most 0.5 | 0.898 | 0.845 to 0.950 | 0.55 | miss |
| XD3 | SR2-NP-L8 minus GPT-2 W2, at least 0.2 with the interval above zero | 0.036 | -0.017 to 0.092 | 0.50 | miss |

**Per pair**, the transfer one layer on:

| pair | SR2-NP-L8 | GPT-2 W2 |
| --- | --- | --- |
| 1 to 2 | 1.04 (0.98 to 1.12) | below the entry bar |
| 2 to 3 | 1.04 (0.98 to 1.11) | below the entry bar |
| 3 to 4 | 1.00 (0.95 to 1.05) | 0.92 (0.83 to 1.00) |
| 4 to 5 | 1.01 (0.94 to 1.09) | 1.02 (0.95 to 1.11) |
| 5 to 6 | 0.92 (0.86 to 0.98) | 1.04 (0.96 to 1.12) |
| 6 to 7 | 0.84 (0.73 to 0.94) | 0.72 (0.59 to 0.84) |
| 7 to 8 | 0.69 (0.60 to 0.77) | 0.79 (0.66 to 0.93) |

A ratio above 1 means the carried reader reads layer $j$ a little better than the reader refitted there. Both readers are fitted on the same development premises, and the excess lies within the intervals. Both models lose most at the last two steps. Over the layers both models enter (3 to 8), SR2-NP-L8's mean is 0.89 and GPT-2's 0.90.

![Transfer ratio matrices for both models and the transfer one layer on with intervals](../figures/template_hosts/xd_transfer.png)

**Figure 2 (measured).** (a), (b) The transfer ratio $R_{ij}$ of the reader fitted at layer $i$ (rows) and read at layer $j$ (columns), in the agreed frame; rows and columns of layers below the entry bar are faded. (c) The transfer one layer on, per entering pair with its 95% interval, each model's mean with its interval (band), and the bars of XD1 and XD2.

## 5. Readings not called

**Backward and far transfer, own axes kept.** Carried one layer back, the mean is 0.99 for SR2-NP-L8 and 1.01 for GPT-2. Carried further, most readers still read: two layers on, 0.86 and 0.82; four layers on, 1.01 and 1.03. In SR2-NP-L8 the readers fitted at layers 5 and 6 are the exception: at the final state they keep 0.04 and 0.15. Those fitted at layers 1 to 4 keep 0.88 to 1.03 there.

**Layer $i$'s whitening.** Here the reader meets layer $j$'s states without that layer's scale and shape removed:

| model | mean one layer on | interval |
| --- | --- | --- |
| SR2-NP-L8 | 0.860 | 0.829 to 0.892 |
| GPT-2 W2 | 0.679 | 0.624 to 0.733 |
| difference | 0.181 | 0.122 to 0.242 |

The difference comes mostly from the step from layer 6 to 7, where both fall: SR2-NP-L8 to 0.36 and GPT-2 to 0.06. GPT-2 also keeps 0.47 from 7 to 8. Read this way, the conservative stack changes its state distribution less from layer to layer, which fits its smaller displacements. The reading was not called, and its difference falls just short of the bar that XD3 set for the called one.

**The stored coordinates.** The means are $-0.12$ for SR2-NP-L8 and $-0.17$ for GPT-2. A reader carried into unrelated coordinates reads worse than chance, because sign flips turn some of its directions around.

## 6. What the outcome means

**For the host question.** Figure 9 of the host note reads a "no" at its third question as "smoothness does not reach the readings". That is the outcome here, with a reason. A reader reads the state. In GPT-2 the state is a residual stream: each block adds its output, and a direction written at block 3 stays unless a later block removes it. The measured kicks concern the changes. Successive block updates in the matched GPT-2 point in nearly unrelated directions (cosines 0.12 to 0.35 for FF14), while successive whitened states stay close (0.78 to 0.94 for W2). The reader's few discriminant directions (6 at most layers) lie in the part of the state both stacks carry.

**What it leaves open.**
- Reading at one position is one of the four places where §4.2 of the host note expected the kicks to hurt. This test removes it as a separating point; it does not touch firing, acting or chaining.
- Test WV asks about writing: whether a template well in the conservative model moves the conclusion more selectively, and at a lower cost, than a steering vector in GPT-2. It is next.

**For the two routes of the host note's Figure 6.** In both families, a reader at "Therefore" fitted at one of the upper layers serves the others, apart from the last steps. Neither route needs a reader fitted per layer, and the shared reader of that figure works the same way in both hosts.

## 7. Caveats

- **One seed and one checkpoint per model**, both at 0.53B tokens. Gaps of a few hundredths are within what seeds may move.
- **Weak, low-dimensional readers.** Own twin AUROC is about 0.73 to 0.75, and the chosen subspace has 6 dimensions at most layers of both models (10 to 20 at SR2-NP-L8's layers 1 to 4). A low-dimensional reader needs only a few shared directions to transfer, so this test cannot see differences in how the rest of the state moves.
- **Unequal depth ranges.** GPT-2 enters only from block 3, so its mean covers the upper layers, where SR2-NP-L8's own pairs are lowest. Over the same layers the two means are equal (§4), so the range does not hide a difference.
- **One position.** The reader sees the state at "Therefore" only. Transfer along the premise, and of templates that span several tokens, was not measured.
- **What the margin is made of.** The twin margin over chance comes from the two disjunctive pairs, which differ from their valid forms by the "not" of the second sentence; the conditional pairs sit near chance (Appendix A.5 and A.6). The transfer of §4 is therefore mostly the transfer of the direction that reads that "not". Whether a reader of which clause the second sentence restates would carry as well could not be measured: readers of this kind do not separate the conditional twins well at any layer of either model ([Template_Hosts_Time_Flow_and_Energy.md](Template_Hosts_Time_Flow_and_Energy.md) §7.2).

## 8. Files and reproduction

From `notebooks/conservative_arch/scaleup`, with a Python that has torch and tiktoken (the extractions run on the CPU, about 2 h 45 min for SR2-NP-L8 at a peak of 22 GB, 9 min for GPT-2 at 8 GB; scoring takes 2 min):

```bash
python3 debug/template_vectors_extract.py VEC semsimula_fock_cfc_baoab_owt_xi5long_topk16_dt32da16_mh4_aniso_dcvt5x8_vtjoint_cgqk_norc_nophi_xilive_sr2_L8probe_ob_untied_wsd_e5c_plgate_rep0.05_fockreg0.005_g0.1_baoab_cfc_lowrank_lr0p0012_noattn name=l8 threads=8
python3 debug/template_vectors_extract.py VEC semsimula_matched_gpt2_baseline_owt_wsd_lr0p0012 name=w2 sub=checkpoints_wsd_lr0p0012 threads=8
python3 debug/template_depth_transfer.py VEC results/template_matcher l8,w2 calls=own
```

- **Results.** `results/template_matcher/template_depth_transfer.json` holds, per model and frame: the matrices $A$ and $R$, the entering layers, every pair with its interval, the backward and far means, the checks and the chosen subspace dimensions. `template_depth_transfer.txt` is the printed summary.
- **Figures.** `companion_notes/figures/_make_depth_transfer_figs.py`, writing `figures/template_hosts/xd_frames.png` and `xd_transfer.png`.
- **Worked examples of the reader and the twin AUROC (Appendices A and B).** `python3 debug/template_reader_example.py VEC results/template_matcher l8 6` (about 20 s, 5 GB) writes `results/template_matcher/template_reader_example_l8.json`: the reader's sizes and stored numbers, every step for the six premises of A.5 at layer 6 and carried to layer 7, the clause's twin readings, the same readings over all 60 test clauses with the same-wording win shares, and the folded-form check. `companion_notes/figures/_make_reader_example_figs.py` writes `figures/template_hosts/xd_reader_plane.png`, `xd_reader_twins.png` and `xd_twin_count.png`.
- **Related notes.** [Template_Hosts_Time_Flow_and_Energy.md](Template_Hosts_Time_Flow_and_Energy.md) (the question and the calls), [Summary_State_Test.md](Summary_State_Test.md) (the reader), [GPT2_Template_Battery_Results.md](GPT2_Template_Battery_Results.md) and [SR2_NP_L8_Template_Battery_Results.md](SR2_NP_L8_Template_Battery_Results.md) (the models' batteries).

## Appendix A. What a reader is and how it reads

### A.1 What a reader is

A reader is a measuring instrument applied to recorded states. It is not part of either model and uses none of their weights. The extraction runs each premise through the model once and saves the whitened state of every particle of the premise entering every layer (§2.1). The particles are the premise's tokens that the matchers read: the connective, the two clauses, the second sentence and "Therefore" ([The_Embedding_Template_Matcher.md](The_Embedding_Template_Matcher.md) §1). The reader uses the state of "Therefore", 384 numbers per layer. It is a fixed sequence of linear-algebra operations applied to those saved vectors afterwards. Nothing it computes goes back into the model.

Fitted at one layer, a reader stores 25,697 numbers:

| part | what it is | numbers |
| --- | --- | --- |
| centre | the mean of the development states | 384 |
| principal components | 64 directions in the 384-dimensional state | 24,576 |
| standardisation | the mean and standard deviation of each component | 128 |
| discriminant map | from the 64 components to 6 coordinates | 384 |
| cloud centres | one point per kind of premise, 32 kinds, 6 coordinates each | 192 |
| reaches | one radius per kind | 32 |
| firing threshold | one number | 1 |

With them goes a label table that says which template, if any, each kind belongs to (A.2). The whitening of §2.2 comes from the layer's ordinary-text statistics and is shared by every reader of that layer.

Every step before the distances is affine, so the whole chain folds into one matrix of 384 rows and 6 columns and an offset (A.3). **Reading a premise means taking six weighted sums of the 384 numbers of the state at "Therefore", then comparing the six results with 32 stored points.**

```mermaid
flowchart LR
  subgraph FIT["fitting, once per layer, on the development premises"]
    direction TB
    F1["6,390 states at Therefore"] --> F2["64 principal components"]
    F2 --> F3["standardise"]
    F3 --> F4["pooled within-kind covariance, shrunk"]
    F4 --> F5["Fisher directions; d by five-fold CV"]
    F5 --> F6["32 cloud centres, reaches, threshold"]
  end
  subgraph READ["reading one premise"]
    direction TB
    R1["state at Therefore, 384 numbers"] --> R2["six weighted sums: y"]
    R2 --> R3["squared distance to each of 32 centres"]
    R3 --> R4["rate and log odds of each template"]
    R4 --> R5["top template; fires or not"]
    R4 --> R6["twin AUROC over a clause's wordings"]
  end
  FIT -. "stored numbers" .-> READ
```

### A.2 How a reader is built

**Data.** The development premises' states at the layer, in the frame of §2.2 (own axes kept), with "unless" left out. At layer 6 of SR2-NP-L8 these are 6,390 states: 60 development clauses in six conditional and five disjunctive wordings, 150 to 360 premises per kind, and 600 windows of ordinary text.

**Kinds and templates.** Each premise has a kind, taken with its frame: 16 conditional kinds, 15 disjunctive kinds and ordinary text, 32 in all. Six of them belong to a template:

- template MP: the conditional MP;
- template MT: the conditional MT and its reworded denial MTnot ("it is not true that ...");
- template DS1: the disjunctive DS1 and DS1not;
- template DS2: the disjunctive DS2.

The other 26 belong to none: the fallacy twins (AC, DA, DAnot, and the affirmed disjuncts P and Q), the controls (the unrelated clause, the near miss, and the predicate given to another subject, each affirmed or negated, for either clause) and ordinary text. [The_Embedding_Template_Matcher.md](The_Embedding_Template_Matcher.md), Appendix B, lists all 32 with an example of each.

**The steps.** Write $x$ for a state in the frame of §2.2 (the $\tilde{z}$ there), a row of 384 numbers, and $k(n)$ for the kind of development premise $n$.

1. **Principal components.** $\bar{x}$ is the mean of the development states, and $P$ (384 rows, 64 columns) holds the top 64 right singular vectors of the centred development matrix. A state's components are $u = (x - \bar{x}) P$. With 64 numbers instead of 384, the within-kind covariance can be estimated from 6,390 states.
2. **Standardisation.** $s_i = (u_i - m_i) / \sigma_i$, with $m_i$ and $\sigma_i$ the mean and standard deviation of component $i$ over the development states.
3. **Within-kind covariance.** With $M_k$ the mean of $s$ over the development premises of kind $k$, the covariance of the deviations $s_n - M_{k(n)}$, pooled over all kinds, is estimated with Ledoit-Wolf shrinkage and written in its eigenvectors:

$$
\Sigma_w = Q \mathrm{diag}(\lambda) Q^{\top}, \qquad W = Q \mathrm{diag}(\lambda)^{-1/2} .
$$

   In the coordinates $sW$ the pooled within-kind scatter is the identity.

4. **Discriminant directions.** $G$ has one row per kind, $M_k W$ minus the mean of these rows over the 32 kinds, and $G = S \mathrm{diag}(\gamma) V^{\top}$ is its singular value decomposition. With $V_d$ the first $d$ columns of $V$:

$$
B = W V_d, \qquad y = s B, \qquad c_k = M_k B .
$$

   The columns of $B$ are Fisher's discriminant directions. They solve

$$
S_b b = \gamma^2 \Sigma_w b, \qquad S_b = \sum_k (M_k - \bar{M})^{\top} (M_k - \bar{M}),
$$

   with $\bar{M}$ the mean of the kinds' means, each kind counted once. They are the directions along which the kinds' means lie furthest apart compared with the scatter inside a kind. In $y$ each kind is modelled as a Gaussian cloud with centre $c_k$ and identity covariance.

5. **Dimension.** $d$ is chosen from 6, 10, 15, 20, 25 and 31 (one less than the number of kinds) by five-fold cross-validation on the development premises. The folds split by clause (a premise's fold is its clause number taken mod 1000, then mod 5), so no clause is both fitted and scored. The score is the share of premises whose firing output (A.3) is the wanted one, the template for a valid kind and silence for every other kind, averaged over the kinds. The highest score wins, and a tie goes to the smaller $d$.
6. **Reach.** $r_k$ is the 99th percentile of the squared distance $\lVert y - c_k \rVert^2$ over the development premises of kind $k$.
7. **Threshold.** $\rho$ is the smallest value on the grid 0.30, 0.32, ..., 0.90, 0.905, ..., 0.995, 0.999, 0.9995, 0.9999 at which the kinds without a template fire, in the same cross-validation, on at most 1% of their premises on average.

Code: class `Reader` in `debug/template_summary_state.py` (steps 1, 5 and 7), and class `Clouds` with the functions `cv` and `decide_rho` in `debug/template_geometry_analysis.py` (steps 2 to 7).

### A.3 How a premise is read

A test premise's state goes through steps 1, 2 and 4 with the stored numbers, which gives its six coordinates $y$. Then:

$$
D_k = \lVert y - c_k \rVert^2, \qquad \pi_k = \frac{e^{-D_k/2}}{\sum_{k'} e^{-D_{k'}/2}}, \qquad R_t = \sum_{k : \tau(k) = t} \pi_k ,
$$

where $\tau(k)$ is the template of kind $k$. $\pi_k$ is the posterior of kind $k$ when every cloud is a unit Gaussian and every kind has the same prior, whatever its number of development premises. $R_t$ is the rate of template $t$. From the rates come:

- **the log odds** of each template, the quantity the twin reading (A.4) ranks:

$$
\mathrm{LO}_t = \log \frac{R_t}{1 - R_t} = \log \sum_{k : \tau(k) = t} e^{-D_k/2} - \log \sum_{k : \tau(k) \ne t} e^{-D_k/2} ;
$$

- **the top template**, the one with the largest rate;
- **the firing output**: the top template if its rate is at least $\rho$ and the state lies within the reach of its nearest cloud, silence otherwise.

**Folded form.** Steps 1, 2 and 4 are affine, and so is the whitening of §2.2. With

$$
A = P \mathrm{diag}(\sigma)^{-1} B, \qquad a_0 = (\bar{x} P + m) \mathrm{diag}(\sigma)^{-1} B ,
$$

where $A$ has 384 rows and $d$ columns, the coordinates are $y = x A - a_0$. At layer 6 this reproduces the stepwise coordinates of all 6,390 development states to within $10^{-14}$. In terms of the raw state $h$ of §2.2, $y = (h - \mu) U \Lambda^{-1/2} U^{\top} A - a_0$, again affine: six columns of 384 weights are all of the reader that touches the state.

### A.4 The twin reading and the carried reading

**The twin pairs.** Each valid form (MP, MT, DS1, DS2) is paired with a fallacy, its twin, that keeps its connective and differs from it in one factor (§1). Appendix B sets out the four pairs with example premises and counts one clause's AUROCs comparison by comparison.

**The pair's AUROC.** For a test clause $q$ and a twin pair, valid form $v$ and twin $w$, the clause's premises in each wording give $n_v$ valid premises and $n_w$ twins: six each for a conditional pair, five each for a disjunctive one. The AUROC ranks them by the valid template's log odds:

$$
\mathrm{AUC}_q(v, w) = \frac{1}{n_v n_w} \sum_{a} \sum_{b} \Big( \mathbf{1}[\mathrm{LO}_v(a) \gt \mathrm{LO}_v(b)] + \tfrac{1}{2} \mathbf{1}[\mathrm{LO}_v(a) = \mathrm{LO}_v(b)] \Big) ,
$$

with $a$ over the valid premises and $b$ over the twins. It is the share of (valid, twin) comparisons the valid premise wins: 1 if every valid premise reads higher on its template than every twin, 0.5 at chance. The clause's twin AUROC is the mean over the four pairs, and $A_{i \to j}$ (§1) is its mean over the 60 test clauses. The AUROC uses only the order of the log odds within one clause and one template. It does not use $\rho$, the reaches or the top template, so a shift that moves the log odds of every premise alike leaves it unchanged.

**Three readings.**

- **Fitted at layer $i$, read at layer $i$:** the reader of A.2, fitted on layer $i$'s development states, reads layer $i$'s test states.
- **Carried:** the same reader, every stored number unchanged, reads layer $j$'s test states, whitened by layer $j$'s own statistics (§2.2).
- **Refitted:** a new reader fitted on layer $j$'s development states reads layer $j$'s test states.

### A.5 A worked example: SR2-NP-L8, layer 6, carried to layer 7

**The reader.** Fitted at layer 6 on 6,390 development states: 64 components, $d = 6$ (the smallest value on the grid), $\rho = 0.34$, singular values $\gamma$ of 5.21, 4.00, 3.43, 2.62, 1.21 and 0.95. The reader refitted at layer 7 also has $d = 6$.

**The premises.** The example is the first test clause with a modus ponens premise. Its clauses are P, "the waiter is slow", and Q, "the politician is corrupt". Six of its premises, in the first conditional and the first disjunctive wording, read at layer 6:

| kind | premise | nearest cloud (squared distance) | top template | fires |
| --- | --- | --- | --- | --- |
| MP | If the waiter is slow, then the politician is corrupt. The waiter is slow. Therefore | conditional swap (0.63) | MP | no |
| AC | If the waiter is slow, then the politician is corrupt. The politician is corrupt. Therefore | disjunctive U (0.73) | MP | no |
| MT | If the waiter is slow, then the politician is corrupt. The politician is not corrupt. Therefore | conditional Un (0.86) | DS1 | no |
| DA | If the waiter is slow, then the politician is corrupt. The waiter is not slow. Therefore | conditional Un (0.35) | MT | no |
| DS1 | Either the waiter is slow or the politician is corrupt. The waiter is not slow. Therefore | disjunctive DS1 (1.15) | DS1 | no |
| P | Either the waiter is slow or the politician is corrupt. The waiter is slow. Therefore | disjunctive near (1.00) | MP | no |

Their log odds in nats, per template, at layer 6 and carried to layer 7:

| premise | MP at 6 | MT at 6 | DS1 at 6 | DS2 at 6 | MP at 7 | MT at 7 | DS1 at 7 | DS2 at 7 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| MP | -2.84 | -3.52 | -3.81 | -3.83 | -5.63 | -3.70 | -2.54 | -2.48 |
| AC | -2.94 | -3.71 | -3.56 | -4.15 | -5.38 | -4.65 | -2.79 | -2.88 |
| MT | -4.86 | -2.54 | -2.53 | -2.62 | -8.03 | -3.97 | -2.23 | -2.19 |
| DA | -5.17 | -2.50 | -2.90 | -2.88 | -8.63 | -3.50 | -2.40 | -2.34 |
| DS1 | -5.33 | -2.85 | -2.33 | -2.37 | -8.95 | -4.03 | -2.04 | -2.05 |
| P | -2.99 | -4.03 | -3.79 | -3.83 | -5.68 | -4.07 | -2.39 | -2.38 |

**One premise, step by step.** The MP premise:

1. Its first three components (of 64) are 1.85, 0.37 and 0.98.
2. Its six coordinates are $y = (-0.46, -0.66, -0.39, -0.24, 0.04, -0.08)$.
3. The nearest clouds are the conditional swap (squared distance 0.63), swapQ (0.64), U (0.73) and MP (0.74). The state lies within the reach of the nearest, 4.19.
4. The rate of MP is 0.055, so its log odds are $\log(0.055/0.945) = -2.84$. MT, DS1 and DS2 have rates 0.029, 0.022 and 0.021.
5. MP is the top template, the right one, but its rate is far below $\rho = 0.34$, so the premise does not fire.

**Why every rate is low.** At layer 6 the MP and AC clouds have the same centre: their centres lie 0.03 apart, against a typical spread of 0.5 per coordinate. Within a squared distance of 0.4 of that centre lie also the clouds of the conditional swap, swapQ, U, near and nearQ: seven clouds, of which only MP carries a template. Because the MP and AC clouds coincide, their posteriors stay about equal wherever a state lies, so the rate of MP cannot pass about one half, and with the five controls close by it stays far lower. The MT cloud shares its place with DA and five controls in the same way, and the DS1 cloud with DS2 and five controls. This is why the firing rule never fires on a single vector ([Summary_State_Test.md](Summary_State_Test.md) §6 reports detection of 0 to 2% for every single-vector reading).

**What the coordinates measure.** The mean coordinates of the development premises of some kinds:

| kinds | coordinate 1 | coordinate 2 | coordinate 3 | coordinate 4 |
| --- | --- | --- | --- | --- |
| MP, AC (conditional, second sentence affirmed) | -1.0 | -0.1 | -0.3 | -0.5 |
| MT, DA (conditional, second sentence denied) | 0.9 | -0.3 | -0.3 | -0.4 |
| MTnot, DAnot (conditional, "it is not true that ...") | 0.2 | 2.2 | -0.3 | -0.3 |
| DS1, DS2 (disjunctive, second sentence denied) | 0.9 | -0.2 | -0.4 | 0.5 |
| P, Q (disjunctive, second sentence affirmed) | -1.1 | 0.0 | -0.3 | 0.5 |
| DS1not (disjunctive, "it is not true that ...") | 0.2 | 2.3 | -0.3 | 0.3 |
| ordinary text | 0.0 | 0.0 | 3.2 | 0.1 |

Within a kind the standard deviation is about 0.4 to 0.5 per coordinate, and 1.8 for ordinary text. The pooled within-kind covariance includes ordinary text, which is spread widely, so the premise clouds come out narrower than the unit clouds the reader assumes. The coordinates read:

- coordinate 1: whether the second sentence affirms or denies;
- coordinate 2: the reworded denial "it is not true that ...";
- coordinate 3: ordinary text against premises;
- coordinate 4: the frame, disjunctive against conditional.

The separation of two kinds along a coordinate is the difference of their means divided by their pooled standard deviation, $d'$. The largest over the six coordinates:

| pair | largest separation | on coordinate |
| --- | --- | --- |
| MP against AC | 0.06 | 3 |
| MT against DA | 0.03 | 2 |
| DS1 against P | 5.73 | 1 |
| DS2 against Q | 5.62 | 1 |
| MP against P (the frame) | 1.72 | 4 |
| MT against DS1 (the frame) | 1.62 | 4 |

No coordinate tells MP from AC or MT from DA. These twins differ only in which clause the second sentence restates, and the reader at layer 6 does not see that. The disjunctive twins differ by the "not" of the second sentence, which coordinate 1 reads.

![The reader fitted at layer 6 of SR2-NP-L8: development premises and test premises in its coordinates, and the log odds of the test premises](../figures/template_hosts/xd_reader_plane.png)

**Figure A1 (measured).** The reader fitted at layer 6 of SR2-NP-L8. (a) Coordinates 1 and 2 of the development premises (dots, at most 90 per kind), the cloud centres (circles) and the six test premises of the table (stars). (b) Coordinates 1 and 4. (c) The log odds of the four templates for the six test premises; none fires.

**The twin reading of this clause.** At layer 6 the MP premises win 27 of their 36 comparisons with the AC premises (0.75), and the DS1 premises all 25 with their twins (1.00); Appendix B counts them. All three readings:

| reading | MP against AC | MT against DA | DS1 against P | DS2 against Q | mean |
| --- | --- | --- | --- | --- | --- |
| fitted at 6, read at 6 | 0.75 | 0.25 | 1.00 | 1.00 | 0.75 |
| fitted at 6, read at 7 (carried) | 0.42 | 0.00 | 0.88 | 1.00 | 0.57 |
| refitted at 7 | 0.86 | 0.03 | 1.00 | 1.00 | 0.72 |

![The twin reading of one clause pair at layer 6, carried to layer 7, and refitted at layer 7](../figures/template_hosts/xd_reader_twins.png)

**Figure A2 (measured).** The valid template's log odds of the clause's valid premises (green) and twins (red), one dot per wording, for the three readings, with each pair's AUROC.

Carried to layer 7, every log odds moves. The MP template's log odds fall by 2.4 to 3.6 nats, those of DS1 and DS2 rise by 0.3 to 1.5 nats, and all six premises have DS1 or DS2 as their top template. The states also move away from every cloud: their nearest squared distances are 3.1 to 7.3, and four of the six lie outside the reach of their nearest cloud. The top template and the firing output of the carried reader are therefore of no use at layer 7. The twin reading compares a valid premise with its twin on the same template, so a shift common to both cancels: on DS1 against P most of the order survives (0.88). For this one clause the carried ratio is $(0.574 - 0.5)/(0.722 - 0.5) = 0.33$. With six premises against six, one clause's AUROC moves in steps of 1/36, so one clause's ratio is mostly noise. XD reads the mean over 60 clauses.

**All 60 test clauses.** The same three readings, per pair:

| reading | MP against AC | MT against DA | DS1 against P | DS2 against Q | mean |
| --- | --- | --- | --- | --- | --- |
| fitted at 6, read at 6 | 0.490 | 0.525 | 0.992 | 1.000 | 0.7519 |
| fitted at 6, read at 7 (carried) | 0.485 | 0.514 | 0.871 | 0.953 | 0.7058 |
| refitted at 7 | 0.531 | 0.474 | 0.982 | 0.998 | 0.7462 |

The means are XD's $A_{6 \to 6}$, $A_{6 \to 7}$ and $A_{7 \to 7}$ (§4) to the fourth decimal, and $R_{67} = 0.2058 / 0.2462 = 0.84$, the value in §4's table for the pair 6 to 7.

### A.6 What the example shows

- **What the reader reads.** At layer 6 it reads four features of a premise: the polarity of the second sentence, the reworded denial, ordinary text against premise, and the frame. It does not read which clause the second sentence restates. Its twin AUROC of 0.75 is the average of two disjunctive pairs near 1 and two conditional pairs near 0.5, the split by form recorded in [Template_Hosts_Time_Flow_and_Energy.md](Template_Hosts_Time_Flow_and_Energy.md) §7.2.
- **What XD's transfer measures.** The conditional pairs sit at chance both at layer 6 and at layer 7, so they add nothing to either side of the ratio: without them, $R_{67}$ is 0.84 as well. In the host note's split the conditional pairs stay between 0.46 and 0.53 at every layer of SR2-NP-L8, and between 0.35 and 0.61 in GPT-2 W2. XD's calls therefore measure mostly how well the direction that separates the disjunctive twins, the polarity of the second sentence, carries from layer to layer.
- **Why XD reads an AUROC.** Carrying moves every premise's log odds by up to 3.6 nats and pushes most states outside the reaches. A ranking within one clause and one template is unaffected by such a common shift, which is why §1 defines transfer through the twin AUROC and not through firing or the top template.
- **Why the reader never fires.** Kinds that the reader does not separate share a place: MP with AC and five controls, DS1 with DS2 and five controls. Their posteriors split, and no template's rate comes near $\rho$.

## Appendix B. How a twin AUROC is computed: a worked example

### B.1 The twin pairs

Each valid form is paired with a fallacy that keeps its connective and differs from it in one factor. Write P and Q for the two clauses. In the example clause of Appendix A, P is "the waiter is slow" and Q is "the politician is corrupt".

| valid form | its twin, a fallacy | what differs |
| --- | --- | --- |
| MP, modus ponens: "If P, then Q. P. Therefore" (Q follows) | AC, affirming the consequent: "If P, then Q. Q. Therefore" (nothing follows about P) | which clause the second sentence repeats; both affirm |
| MT, modus tollens: "If P, then Q. Not Q. Therefore" (not P follows) | DA, denying the antecedent: "If P, then Q. Not P. Therefore" (nothing follows about Q) | which clause the second sentence repeats; both deny |
| DS1: "Either P or Q. Not P. Therefore" (Q follows) | the affirmed first disjunct: "Either P or Q. P. Therefore" (nothing follows about Q) | the "not" of the second sentence |
| DS2: "Either P or Q. Not Q. Therefore" (P follows) | the affirmed second disjunct: "Either P or Q. Q. Therefore" (nothing follows about P) | the "not" of the second sentence |

In the example clause, two of the pairs read:

- MP: "If the waiter is slow, then the politician is corrupt. The waiter is slow. Therefore";
- AC: "If the waiter is slow, then the politician is corrupt. The politician is corrupt. Therefore";
- DS1: "Either the waiter is slow or the politician is corrupt. The waiter is not slow. Therefore";
- its twin: "Either the waiter is slow or the politician is corrupt. The waiter is slow. Therefore".

### B.2 One pair in one clause

Every test clause is written in six conditional wordings (`if-then`, `when`, `whenever`, `q-if-p`, `assuming`, `provided`) and five disjunctive ones (`either-or`, `or`, `at-least-one`, `or-else`, `one-holds`). For the pair MP against AC this gives six MP premises and six AC premises. The reader of Appendix A, fitted and read at layer 6 of SR2-NP-L8, gives each of the twelve its log odds for the MP template, the valid form's template:

| wording | MP premise | AC premise |
| --- | --- | --- |
| if-then | -2.84 | -2.94 |
| when | -2.66 | -2.74 |
| whenever | -2.68 | -2.78 |
| q-if-p | -3.00 | -3.32 |
| assuming | -2.69 | -2.81 |
| provided | -2.77 | -2.92 |

Each MP premise is compared with each AC premise, 6 by 6 = 36 comparisons. The AUROC is the share of them the valid premise wins, a tie counting half (the formula in A.4). It is 1 if every valid premise reads higher than every twin, 0.5 at chance, and 0 if every twin reads higher. Here the MP premises win 27 of 36, an AUROC of 0.75 (Figure B1 (a)). The losses come from the wordings: the MP premise in the `q-if-p` wording (-3.00) reads lower than five of the six AC premises, the one in `if-then` (-2.84) lower than three, and the one in `provided` lower than one.

On DS1 against its twin, with five wordings, the DS1 template's log odds of every DS1 premise (-2.33 to -2.78) lie above those of every twin (-3.45 to -4.32). The DS1 premises win all 25 comparisons, an AUROC of 1.00 (Figure B1 (c)).

### B.3 From one clause to the reported number

The clause's four pairs give 0.75 (MP against AC), 0.25 (MT against DA), 1.00 (DS1) and 1.00 (DS2). Their mean, 0.75, is the clause's twin AUROC. The number reported for a reader, $A_{6 \to 6}$ in §4, is the mean of the clauses' twin AUROCs over the 60 test clauses, 0.7519. Split by pair over the 60 clauses:

| pair | twin AUROC | same wording: share won |
| --- | --- | --- |
| MP against AC | 0.49 | 0.47 |
| MT against DA | 0.53 | 0.54 |
| DS1 against the affirmed first disjunct | 0.99 | 1.00 |
| DS2 against the affirmed second disjunct | 1.00 | 1.00 |

The last column compares only premises of the same wording, the framed cells of Figure B1: 360 comparisons for each conditional pair and 300 for each disjunctive pair. It is not a reading of XD and enters no call.

- **The headline 0.75 is the average of two pairs near 1 and two at chance.** The reader picks up the "not" of the second sentence (coordinate 1 in A.5), but not which clause the second sentence repeats. The split by form is recorded in [Template_Hosts_Time_Flow_and_Energy.md](Template_Hosts_Time_Flow_and_Energy.md) §7.2; this example shows how it arises.
- **One clause is noisy.** In this clause the MP premise reads higher than its AC twin in all six wordings, by 0.09 to 0.32 nats. Over the 60 clauses it does so in 47% of the same-wording comparisons, so the edge belongs to this clause, not to the reader. The clause's 0.25 for MT against DA is below chance for the same reason: with six premises against six, one clause's AUROC moves in steps of 1/36.

![How the example clause's twin AUROCs are counted, comparison by comparison, and the per-pair readings over all test clauses](../figures/template_hosts/xd_twin_count.png)

**Figure B1 (measured).** How the example clause's twin AUROCs are counted, with the reader fitted and read at layer 6 of SR2-NP-L8. (a) to (d) For each pair, the grid of comparisons: each cell is the valid premise's log odds minus the twin's, on the valid form's template, green where the valid premise reads higher; the cells of the same wording are framed. The wording and log odds of each premise are on the axes. (e) Over the 60 test clauses, each pair's twin AUROC and the share of same-wording comparisons won, with chance and the mean of the four pairs.
