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

## 1. Definitions

- **Depth premises.** Two clauses joined by a connective, a second sentence, then "Therefore", in six conditional and six disjunctive wordings ("unless" left out), built by `debug/template_depth_test.py`. There are 60 development and 60 test clause triples.
- **Valid form and twin.** MP against AC, MT against DA, DS1 against the affirmed first disjunct, DS2 against the affirmed second disjunct. Each twin differs from its valid form in one factor.
- **State at layer $\ell$.** The state of the token "Therefore" entering layer $\ell$: $h_0$ is the embedding and $h_8$ the state after the last layer. In GPT-2 it is the residual stream at the entry of each block, and after the last block before the final LayerNorm.
- **The reader.** The reader of [Summary_State_Test.md](Summary_State_Test.md), with `debug/template_summary_state.py`:
  - the state reduced to 64 principal components of the development premises;
  - one Gaussian cloud per kind of premise in a discriminant subspace;
  - the subspace's dimension chosen by the five-fold content-wise development score over 6, 10, 15, 20, 25 and 31.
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

## 8. Files and reproduction

From `notebooks/conservative_arch/scaleup`, with a Python that has torch and tiktoken (the extractions run on the CPU, about 2 h 45 min for SR2-NP-L8 at a peak of 22 GB, 9 min for GPT-2 at 8 GB; scoring takes 2 min):

```bash
python3 debug/template_vectors_extract.py VEC semsimula_fock_cfc_baoab_owt_xi5long_topk16_dt32da16_mh4_aniso_dcvt5x8_vtjoint_cgqk_norc_nophi_xilive_sr2_L8probe_ob_untied_wsd_e5c_plgate_rep0.05_fockreg0.005_g0.1_baoab_cfc_lowrank_lr0p0012_noattn name=l8 threads=8
python3 debug/template_vectors_extract.py VEC semsimula_matched_gpt2_baseline_owt_wsd_lr0p0012 name=w2 sub=checkpoints_wsd_lr0p0012 threads=8
python3 debug/template_depth_transfer.py VEC results/template_matcher l8,w2 calls=own
```

- **Results.** `results/template_matcher/template_depth_transfer.json` holds, per model and frame: the matrices $A$ and $R$, the entering layers, every pair with its interval, the backward and far means, the checks and the chosen subspace dimensions. `template_depth_transfer.txt` is the printed summary.
- **Figures.** `companion_notes/figures/_make_depth_transfer_figs.py`, writing `figures/template_hosts/xd_frames.png` and `xd_transfer.png`.
- **Related notes.** [Template_Hosts_Time_Flow_and_Energy.md](Template_Hosts_Time_Flow_and_Energy.md) (the question and the calls), [Summary_State_Test.md](Summary_State_Test.md) (the reader), [GPT2_Template_Battery_Results.md](GPT2_Template_Battery_Results.md) and [SR2_NP_L8_Template_Battery_Results.md](SR2_NP_L8_Template_Battery_Results.md) (the models' batteries).
