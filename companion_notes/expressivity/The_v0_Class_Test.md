# The v0-Class Test: Does a Trained Model Read Through a Fixed-Size Summary?

**What this is.** A CPU test of whether the trained SR2-NP-L8 behaves as a v0 simulator, whose ceiling is a finite automaton, or reads its history as attention does. It carries out measurement M1 of the [investigation plan](History_Reads_and_the_v0_Class_Investigation_Plan.md) (§4.2) for the one mechanism SR2-NP-L8 has, in a form that answers the class question directly. It adds a copy test that measures how far back the model retrieves by content.

**Status 2026-12-15: done.** Full runs on SR2-NP-L8 and SR2-NP-L8-2B (16 windows, 16 sequences per $n$), all four checks passing on both. Calls V1, V3, V4 and V6 hit; V2 and V5 miss (§6). **Neither trained model is a v0 simulator in effect** (§7, §8). No read of fixed size up to 256 positions reproduces either model, and both retrieve a copied string by its content from as far back as it lies, up to the 192 positions tested. The cost of a fixed window rises with the history behind the position, but less than the pilot suggested (V2's miss). Whether the read the models need keeps growing past their 512-token context cannot be tested. The architecture's upper bound, and how far the channels can reach as inputs grow (finite, because each channel's decay is below 1), are in [Upper_Bounds_for_History_Reads.md](Upper_Bounds_for_History_Reads.md).

## Contents

- [1. The question, made testable](#1-the-question-made-testable)
- [2. The model's only path between positions](#2-the-models-only-path-between-positions)
- [3. Fixed-size reads: the v0 twin and the windowed reads](#3-fixed-size-reads-the-v0-twin-and-the-windowed-reads)
- [4. The test](#4-the-test)
- [5. The pilot](#5-the-pilot)
- [6. Calls](#6-calls)
- [7. The full runs](#7-the-full-runs)
- [8. What the outcome means](#8-what-the-outcome-means)
- [9. Files](#9-files)

## 1. The question, made testable

Whether the trained conservative models belong to the v0 class, the class of the book's Theorem 61 (§11.3), whose ceiling is a finite automaton, is a question with two parts, and an experiment can settle only one of them.

- **The architecture.** Theorem 61's premise (a) is that the state from which each step is computed has a size fixed at calibration time. SR2-NP-L8's context channels read every earlier position at every layer (§2), so what the model must keep to continue grows with the context. The architecture fails premise (a) by construction. Where it sits instead is the plan's desk work (T1 to T3): a fixed-depth model with soft content-addressed reads is bounded above as soft attention is. No experiment is needed for this part.
- **The trained weights.** One trained network at finite precision, run on inputs of at most 512 tokens, is a finite automaton in the trivial sense: its inputs are finitely many. Formal class membership of a single trained network is therefore empty. Its learned position table has 512 rows, so it cannot even run longer. The question an experiment can answer is operational: **does the trained model compute through a summary of fixed size, or does it need a read whose reach grows with the history it is given?** The first is a v0 simulator in effect; the second reads as attention does.

**Why only this direction needs a test.** Theorem 61 is an upper bound on any model whose steps are computed from a fixed-size state and the current input. A model whose only read of earlier positions is a fixed-size recursion meets that premise by construction. Examples are the original SPLM, whose context is one cumulative mean, and its multi-channel EMA extension, which carries $L K (d + 1)$ numbers from token to token. Such a model is in the v0 class, and in effect as well, since everything its weights compute passes through that state. No experiment is needed for it; one only needs to check the code: no other path between positions, and channels equal to the recursion (check 2 of §4.3 confirms the second for the same channel code). The reverse does not follow. An architecture that fails the premise only loses the theorem's guarantee, and its trained weights could still compute through a fixed-size summary. Whether they do is a fact about learned weights, and must be measured. A test on a model that is v0 by construction would measure something else: the depth at which it fails, the predicted Dyck collapse depth of the v0 class, not its membership.

The test answers the second part by building, from the trained weights, a family of models that are v0 by construction (§3). It then measures how far each one is from the model as trained, as the history grows.

## 2. The model's only path between positions

SR2-NP-L8 has no pair force (`PAIR_POTENTIAL = 'none'`) and no reverse channel (`REVERSE_CHANNEL = False`), so its Fock registers exert no force on the tokens. Its only read of earlier positions is the content-addressed context channels (family E, book §25, `par:cm-family-e`). At each of its 8 layer steps, channel $j$ ($j = 1, \dots, K$, with $K = 5$) of token $t$ is a weighted mean of the layer's states $h_{s}$ at positions $s \le t$:

$$
\xi_{t,j} = \sum_{s \le t} w_{j}(t, s) h_{s},
\qquad
w_{j}(t, s) = \mathrm{softmax}_{s \le t}\Big[ (t - s) \log \alpha_{j} + \frac{q_{j}(h_{t}) \cdot k_{j}(h_{s})}{\sqrt{d_{k}}} \Big].
$$

Here $\alpha_{j} \in (0, 1)$ is the channel's learned decay, $q_{j}$ and $k_{j}$ are learned linear maps of width $d_{k} = 48$, and the first term in the bracket is the **distance term** and the second the **content term**. The code is `MultiChannelXi.forward` in `notebooks/conservative_arch/multixi/model_multixi.py`; the layer step calls it in `_layer_step_langevin` of `parf/model_parf_multixi.py`, from the layer's current states.

The test checks that nothing else carries information between positions (check 4 of §4.3): with every channel restricted to its own position, a changed token changes no other position's logits.

## 3. Fixed-size reads: the v0 twin and the windowed reads

**The v0 twin.** Without the content term, the weights are $\alpha_{j}^{t-s}$ normalised over $s \le t$, a normalised exponential moving average. A recursion of fixed size computes it:

$$
N_{t,j} = \alpha_{j} N_{t-1,j} + h_{t}, \qquad
Z_{t,j} = \alpha_{j} Z_{t-1,j} + 1, \qquad
\xi_{t,j} = N_{t,j} / Z_{t,j}.
$$

The state is $K (d + 1)$ numbers per layer, whatever the length. The same weights with the content term removed are therefore a v0 simulator: the **v0 twin**.

**The windowed reads.** Keep the content term only for the last $W$ positions, $t - s \lt W$, and the distance term everywhere. For the positions further back the weight is $\alpha_{j}^{t-s} = \alpha_{j}^{W} \alpha_{j}^{t-W-s}$, so their sum is $\alpha_{j}^{W} N_{t-W,j}$:

$$
\xi_{t,j} = \frac{\sum_{t-W \lt s \le t} e^{(t-s)\log\alpha_{j} + c_{j}(t,s)} h_{s} + \alpha_{j}^{W} N_{t-W,j}}
{\sum_{t-W \lt s \le t} e^{(t-s)\log\alpha_{j} + c_{j}(t,s)} + \alpha_{j}^{W} Z_{t-W,j}},
$$

with $c_{j}(t,s)$ the content term. The state is the recursion's state plus the last $W$ states and keys of each layer: a fixed size for each fixed $W$. Every windowed read is a v0 simulator too, with an effective context width of order $W$. $W = 0$ is the twin; $W \ge 512$ is the model as trained.

**What decides the question.** If the trained model is reproduced by some fixed window $w$, then from $W = w$ on the windowed model costs nothing at every position, however much history lies further back: the model is v0 in effect, with width $w$. If the window it needs grows with the history, the cost of any fixed window grows with the position, and the trained model is not v0 in effect.

## 4. The test

### 4.1 Reading 1: the window curve

- *Data:* 16 windows of 512 tokens of the OpenWebText validation set (`openwebtext_val_2M.npy`), evenly spaced and offset by a quarter spacing, so not the windows of the other probes.
- *Variants:* the content window $W$ = 0 (the twin), 4, 16, 64, 128 and 256, against the model as trained.
- *Readings:* per token, the change of the loss and the KL divergence from the model as trained; averaged within each position band (1–63, 64–127, 128–255, 256–511), then over windows, with the standard error over windows. Also the share of the twin's loss change that each window recovers.
- *Why the bands:* a position in a later band has more history behind it. A read of bounded width costs the same at every band past that width; a growing read costs more at later bands.

### 4.2 Reading 2: the copy test

- *Sequences:* 512 tokens: ordinary text, then $n$ random tokens drawn uniformly from the 20,000 most frequent tokens of the validation set, then the same $n$ tokens again; $n$ = 32, 64, 128 and 192, 16 sequences each.
- *Reading:* the loss on the second copy (each token predicting the next one of the string), against the first copy, which cannot be predicted.
- *Variants:* the model as trained, the twin, the windows 16, 64 and 256, and the matched GPT-2 on the same sequences (GPT-2 W2 for SR2-NP-L8, GPT-2 G2B for SR2-NP-L8-2B). The sequences are drawn from a fixed seed, so they are the same for every variant and for both models.
- *Why:* to predict the second copy the model has to retrieve the token $n - 1$ positions back by its content. A fixed-size summary cannot hold an arbitrary random string of growing length. If copying fails as soon as the window is shorter than $n$, the model's retrieval reaches as far back as the input puts the copy.

### 4.3 Checks

1. The re-implemented channel with $W = 512$ reproduces the model's forward exactly.
2. The twin's channels equal the streamed recursion of §3 (in double precision), at every layer step.
3. A window $W$ leaves every position before $W$ unchanged.
4. With each channel reading its own position only, changing the token at position 100 changes no other position's logits: the channels are the model's only path between positions.

### 4.4 Code and cost

`notebooks/conservative_arch/scaleup/debug/v0_class_test.py`, on the harness of `copy_split.py` (the ladder notebook's own build). It writes `v0_class_<stem>.txt` and `.json`.

```bash
python3 v0_class_test.py OUT semsimula_fock_cfc_baoab_owt_<tag> name=sr2_np_l8 threads=6 \
    gpt2=semsimula_matched_gpt2_baseline_owt_wsd_lr0p0012
```

The pilot (§5) took 7 minutes on 6 threads, at a peak resident set of 17.3 GB. A model forward of 4 × 512 tokens takes about 13 s. The full runs, about 115 forwards each, took 23 minutes (SR2-NP-L8, peak 18.3 GB) and 31 minutes (SR2-NP-L8-2B, peak 17.4 GB).

## 5. The pilot

A smoke run on SR2-NP-L8's best checkpoint: 4 windows and 4 sequences per $n$, so the standard errors are wide. All four checks pass:

- the re-implemented channel reproduces the model, maximum logit difference 0;
- the twin's channels match the recursion to a relative $5.7 \times 10^{-7}$ (float32 against float64);
- the window 64 leaves positions 0–63 unchanged, maximum logit difference 0;
- with self-only channels, a changed token changes no other position's logits (difference 0; 19.5 at the changed position).

Loss change (nats) against the model as trained, by position band:

| window | 1–63 | 64–127 | 128–255 | 256–511 |
| ---: | ---: | ---: | ---: | ---: |
| 0 (twin) | +1.154 | +1.283 | +1.279 | +1.449 |
| 4 | +0.717 | +0.950 | +1.068 | +1.125 |
| 16 | +0.147 | +0.340 | +0.487 | +0.622 |
| 64 | 0 | −0.004 | +0.087 | +0.293 |
| 128 | 0 | 0 | +0.059 | +0.155 |
| 256 | 0 | 0 | 0 | +0.028 |

Loss (nats) on the second copy of $n$ random tokens; the first copy, unpredictable, is at about 12:

| n | as trained | twin | window 16 | window 64 | window 256 | GPT-2 W2 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 32 | 5.37 | 11.97 | 11.93 | 4.71 | 5.06 | 1.79 |
| 64 | 5.46 | 11.70 | 12.02 | 4.85 | 5.24 | 1.70 |
| 128 | 5.70 | 11.66 | 11.92 | 11.89 | 5.49 | 1.86 |
| 192 | 6.04 | 11.59 | 11.84 | 11.86 | 5.75 | 1.89 |

What the pilot suggests, to be confirmed by the full runs:

- **The trained weights lean on the content term.** The twin is 1.2 to 1.4 nats worse per token. This measures how much the trained weights use the read, not what the read is worth to a model trained without it.
- **No fixed window reproduces the model, and the window needed grows with the history.** A window of 64 costs nothing at 64–127, 0.09 nats at 128–255 and 0.29 at 256–511; a window of 128 costs 0.06 and 0.16 at the same bands. A read of bounded width would cost the same at every band past its width.
- **The model retrieves a copy from as far back as the copy lies.** With the content read cut to 64 positions it copies a string of 32 or 64 tokens, and loses it entirely at 128 and 192; uncut, it copies at every length, its loss rising from 5.4 to 6.0 nats. Chaining short reads across the 8 layers does not substitute for one long read: a window of 16 copies nothing, even at 32.
- **It copies far less well than the matched GPT-2,** 5.4 to 6.0 nats against 1.7 to 1.9. It reads as attention does, but less sharply.
- **A shorter read copies short strings better.** At $n$ = 32 and 64 the window of 64 is 0.6 nats better than the model as trained: the content weight the model puts further back dilutes the copy.

Which of these held on the full runs is in §7.5.

## 6. Calls

**Confirmed by the author on 2026-12-15, before the full runs.** For the full runs: 16 windows, 16 sequences per $n$. The calls on SR2-NP-L8 were set after its pilot, so they test whether the pilot holds on fresh windows and sequences; the calls on SR2-NP-L8-2B are set before any reading of that model. **Scored 2026-12-15** on the full runs of §7: four hits, two misses.

| call | model | prediction | probability | outcome |
| --- | --- | --- | ---: | --- |
| V1 | SR2-NP-L8 | the twin raises the loss by at least 0.5 nats per token in every band | 90% | **hit**: 1.09, 1.38, 1.42 and 1.42 nats |
| V2 | SR2-NP-L8 | the read grows with the history: a window of 128 leaves at least 0.05 nats at positions 256–511, and a window of 64 costs at least twice as much at 256–511 as at 128–255 | 80% | **miss**: the window of 128 leaves 0.082 nats, but the window of 64 costs only 1.46 times as much at 256–511 as at 128–255 (0.166 against 0.114) |
| V3 | SR2-NP-L8 | copying needs the read to reach the copy: at n = 128 and 192 the window of 64 is within 0.5 nats of the twin on the second copy, while the model as trained is at least 4 nats below the twin | 85% | **hit**: the window of 64 is 0.22 and 0.27 nats above the twin; the model as trained is 6.4 and 5.8 nats below it |
| V4 | SR2-NP-L8 | it copies worse than the matched GPT-2: at every n its loss on the second copy is at least 2 nats above GPT-2 W2's | 85% | **hit**: 3.4 to 3.9 nats above |
| V5 | SR2-NP-L8-2B | V1, V2 and V3 hold on the 2B model too | 75% | **miss**: V1 holds (3.9 to 4.4 nats); in V2 the window of 128 leaves 0.098 nats but the ratio is 1.47; in V3 the model is 8.7 and 8.6 nats below the twin, but the window of 64 is 0.58 nats above the twin at both n, so not within 0.5 (it copies even less than the twin) |
| V6 | SR2-NP-L8-2B | it copies better than SR2-NP-L8: at n = 128, its loss on the second copy is at least 0.5 nats lower | 55% | **hit**: 2.55 against 5.19 nats, 2.64 lower |

## 7. The full runs

### 7.1 Checks

Both models pass all four checks of §4.3:

- with the content term everywhere, the re-implemented channel reproduces the model: maximum logit difference 0 on both;
- the twin's channels match the streamed recursion to a relative $4.6 \times 10^{-7}$ (SR2-NP-L8) and $4.9 \times 10^{-7}$ (SR2-NP-L8-2B), float32 against float64, over the 8 layer steps;
- the window 64 leaves positions 0–63 unchanged: maximum logit difference 0 on both;
- with self-only channels, a changed token at position 100 changes no other position's logits: difference 0 on both (22.7 and 37.5 at the changed position).

### 7.2 Reading 1: the window curve

The loss of the model as trained, by band (1–63, 64–127, 128–255, 256–511): SR2-NP-L8 4.142, 3.746, 3.701 and 3.763 nats; SR2-NP-L8-2B 3.974, 3.531, 3.519 and 3.569.

Loss change (nats) against the model as trained, the mean over the 16 windows with its standard error in brackets. A zero is exact: there the window covers the band's whole history.

SR2-NP-L8 (0.53B tokens):

| window | 1–63 | 64–127 | 128–255 | 256–511 |
| ---: | ---: | ---: | ---: | ---: |
| 0 (twin) | +1.085 (0.102) | +1.376 (0.151) | +1.419 (0.097) | +1.415 (0.045) |
| 4 | +0.682 (0.068) | +1.071 (0.105) | +1.113 (0.077) | +1.044 (0.063) |
| 16 | +0.177 (0.024) | +0.432 (0.058) | +0.537 (0.040) | +0.523 (0.040) |
| 64 | 0 | +0.025 (0.007) | +0.114 (0.022) | +0.166 (0.016) |
| 128 | 0 | 0 | +0.029 (0.012) | +0.082 (0.014) |
| 256 | 0 | 0 | 0 | +0.028 (0.009) |

SR2-NP-L8-2B (2.13B tokens):

| window | 1–63 | 64–127 | 128–255 | 256–511 |
| ---: | ---: | ---: | ---: | ---: |
| 0 (twin) | +3.882 (0.228) | +4.333 (0.219) | +4.434 (0.216) | +4.329 (0.093) |
| 4 | +0.527 (0.063) | +0.663 (0.085) | +0.704 (0.075) | +0.655 (0.056) |
| 16 | +0.190 (0.028) | +0.394 (0.062) | +0.432 (0.043) | +0.421 (0.039) |
| 64 | 0 | +0.041 (0.014) | +0.118 (0.024) | +0.174 (0.021) |
| 128 | 0 | 0 | +0.040 (0.013) | +0.098 (0.016) |
| 256 | 0 | 0 | 0 | +0.037 (0.012) |

The KL divergence from the model as trained (in the JSON) is within 20% of the loss change wherever that change exceeds 0.1 nats, so it tells the same story. The share of the twin's cost that a window recovers: a window of 4 recovers 22 to 37% on SR2-NP-L8 and 84 to 86% on SR2-NP-L8-2B; a window of 16, 62 to 84% and 90 to 95%.

### 7.3 Reading 2: the copy test

Loss (nats) on the second copy of $n$ random tokens, the mean over 16 sequences; the standard errors are 0.03 to 0.26. The first copy, which cannot be predicted, costs the models as trained 12.2 to 12.9 nats; uniform guessing among the 20,000 candidates would cost 9.9.

SR2-NP-L8 (0.53B tokens):

| n | as trained | twin | window 16 | window 64 | window 256 | GPT-2 W2 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 32 | 5.61 | 11.82 | 11.96 | 4.90 | 5.30 | 2.07 |
| 64 | 5.47 | 11.70 | 11.84 | 4.58 | 5.17 | 1.80 |
| 128 | 5.19 | 11.61 | 11.82 | 11.83 | 4.97 | 1.76 |
| 192 | 5.81 | 11.65 | 11.90 | 11.92 | 5.52 | 1.96 |

SR2-NP-L8-2B (2.13B tokens):

| n | as trained | twin | window 16 | window 64 | window 256 | GPT-2 G2B |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 32 | 3.24 | 11.46 | 11.85 | 3.30 | 3.09 | 2.10 |
| 64 | 3.01 | 11.29 | 11.85 | 3.63 | 2.96 | 2.16 |
| 128 | 2.55 | 11.27 | 11.81 | 11.85 | 2.58 | 2.74 |
| 192 | 2.64 | 11.27 | 11.84 | 11.85 | 2.61 | 3.32 |

### 7.4 The figure

![Three panels. Left and middle: for SR2-NP-L8 and SR2-NP-L8-2B, the loss change against the model as trained, on a logarithmic axis, against the content window from 0 (the v0 twin) to 256 positions, one line per position band; every line falls as the window grows, from a window of 64 on the later bands lie above the earlier ones, and at a window of 256 the band 256 to 511 still costs about 0.03 nats. Right: the loss on the second copy of n random tokens against n from 32 to 192; the v0 twin stays near 11.5 nats at every n; the content window of 64 copies at n of 32 and 64 and rises to about 11.9 nats at 128 and 192; the models as trained copy at every n, SR2-NP-L8 at 5.2 to 5.8 nats and SR2-NP-L8-2B at 2.6 to 3.2; the matched GPT-2s lie between 1.8 and 3.3 nats](../figures/expressivity/v0_class.png)

**Figure 7.1.** Left and middle: the window curves of §7.2, with error bars of one standard error over the 16 windows; points at exactly zero, where the window covers the band's whole history, are not drawn on the logarithmic axis. Right: the copy test of §7.3; solid lines are SR2-NP-L8 with GPT-2 W2, dashed lines SR2-NP-L8-2B with GPT-2 G2B; the dotted line is the mean loss of the models as trained on the first copy. Script: `figures/_make_v0_class_figs.py`.

### 7.5 Readings

- **Both trained models lean on the content read, the 2B model far more.** The twin costs SR2-NP-L8 1.1 to 1.4 nats per token and SR2-NP-L8-2B 3.9 to 4.4. Most of the difference lies in the last four positions: a window of 4 recovers 85% of the 2B twin's cost but only 22 to 37% of the 0.5B twin's. Further back the two models depend on the read by nearly the same amounts: a window of 16 costs 0.18 to 0.54 nats and 0.19 to 0.43, and a window of 64 costs 0.166 and 0.174 at positions 256–511. As in the pilot, this measures how much the trained weights use the read, not what the read is worth to a model trained without it.
- **No fixed window up to 256 reproduces either model.** At positions 256–511 a window of 256 still costs 0.028 nats (standard error 0.009) and 0.037 (0.012), about three standard errors. Each doubling of the window from 64 on removes a half to two-thirds of what remains: 0.166, 0.082 and 0.028 on SR2-NP-L8, and 0.174, 0.098 and 0.037 on SR2-NP-L8-2B. If the read the models need has a bounded width, that width is above 256 positions, more than half of the 512-token context they were trained on.
- **The cost of a fixed window rises with the history, but less than the pilot suggested.** Over the bands from 64–127 on, a window of 64 costs 0.025, 0.114 and 0.166 nats on SR2-NP-L8, and 0.041, 0.118 and 0.174 on SR2-NP-L8-2B. The rise from 128–255 to 256–511 is 1.46 and 1.47 times, not the 3.4 times of the pilot's four windows; this is V2's miss. A read of width at most 128 would cost a window of 64 the same in those two bands, so the rise says the read reaches past 128 positions. It does not show that the width the models need keeps growing without bound: the learned position table has 512 rows, so no test of these models can look past 512 tokens.
- **Retrieval by content reaches the copy at every distance tested.** Uncut, both models copy at every $n$ up to 192. A window of 64 copies the strings of 32 and 64 tokens and loses those of 128 and 192 entirely, at or above the twin's level; a window of 256 copies at every $n$. Chaining short reads across the 8 layers does not substitute for one long read: a window of 16 copies nothing at any $n$, even 32. The twin and the window of 16 stay within 0.5 nats of their own loss on the first copy.
- **How sharply they copy depends on the scale.** SR2-NP-L8 is at 5.2 to 5.8 nats on the second copy, 3.4 to 3.9 above GPT-2 W2. SR2-NP-L8-2B is at 2.6 to 3.2: worse than GPT-2 G2B at $n$ = 32 and 64 (by 1.14 and 0.85 nats) and better at 128 and 192 (by 0.19, about two standard errors, and 0.68). GPT-2 G2B copies worse than GPT-2 W2 on these sequences, and worse as $n$ grows (2.10 to 3.32 nats); this was not examined further, and no call rests on G2B.
- **At 0.53B tokens, content read further back dilutes the copy; at 2.13B tokens it does not.** On SR2-NP-L8 a window of 256 copies 0.2 to 0.3 nats better than the model as trained at every $n$, and a window of 64 copies 0.7 and 0.9 nats better at $n$ = 32 and 64. On SR2-NP-L8-2B a window of 256 is within 0.15 nats of the model as trained, and a window of 64 is 0.6 nats worse at $n$ = 64.

## 8. What the outcome means

**Neither trained model is a v0 simulator in effect.** Within their 512-token context, no read of fixed size up to 256 positions reproduces them, and they retrieve a token by its content from wherever the input puts it, up to the 192 positions tested, as attention does. Two qualifications:

- *How far the read reaches.* The cost of a fixed window rises with the history, but only by about half from the band 128–255 to the band 256–511 (V2's miss). The runs show that the read the models need reaches past 256 positions, more than half the context they were trained on. They do not show that it keeps growing, and the 512-row position table puts that beyond any test of these models.
- *How sharply they copy.* It depends on the scale. SR2-NP-L8, at 0.53B tokens, copies far less sharply than the matched GPT-2 W2. SR2-NP-L8-2B, at 2.13B tokens, copies about as well as GPT-2 G2B: worse at the short distances, better at 128 and 192.

**What follows.** The architecture fails the v0 premise by construction (§1). The trained weights use the content read heavily, and a read of fixed size does not reproduce them. Which class the architecture belongs to is not settled here: it is the plan's desk work (T1 to T3), and the class that attention itself reaches depends on the precision assumed. The predicted Dyck collapse depth of the v0 class does not apply to the trained models, and a claim that templates lift expressivity is to be measured against the attention-like class, not against the v0 class.

**The outcomes set out before the runs,** against which the calls of §6 were made:

- **If V1 to V3 hold (and V5):** the trained models are not v0 simulators in effect. Within their 512-token window the content read they need reaches as far back as the history allows, and they retrieve a token by its content from wherever the input puts it, as attention does. This is the outcome, with the two qualifications above.
- **If a fixed window reproduces the model** (V2 misses, with the cost of a window flat across bands): the trained models are v0 in effect, with an effective width of about that window (the plan's H-B), and the Dyck predictions would use that width.
- **If the twin reproduces the model** (V1 misses): the trained models are v0 in effect, with the channels' own width.

## 9. Files

- Code: `notebooks/conservative_arch/scaleup/debug/v0_class_test.py`.
- Pilot outputs (smoke run): kept outside the repository; the numbers are in §5.
- Full-run outputs: `notebooks/conservative_arch/scaleup/results/v0_class/v0_class_sr2_np_l8.txt` and `.json`, and `v0_class_sr2_np_l8_2b.txt` and `.json`.
- The figure: `figures/expressivity/v0_class.png`, made by `figures/_make_v0_class_figs.py`.
- Models: SR2-NP-L8, `semsimula_fock_cfc_baoab_owt_…_nophi_xilive_sr2_L8probe_…` (best checkpoint); SR2-NP-L8-2B, `…_sr2_st130000_L8probe_…` (best checkpoint); GPT-2 W2, `semsimula_matched_gpt2_baseline_owt_wsd_lr0p0012` (best checkpoint, step 32,500), the reference for SR2-NP-L8; GPT-2 G2B, `semsimula_matched_gpt2_baseline_owt_2B_tokens` (best checkpoint, step 130,000), the reference for SR2-NP-L8-2B (no call rests on it).
- The plan: [History_Reads_and_the_v0_Class_Investigation_Plan.md](History_Reads_and_the_v0_Class_Investigation_Plan.md); the v0 bound: [../Expressivity_Bounds_For_v0_Simulator.md](../Expressivity_Bounds_For_v0_Simulator.md).
