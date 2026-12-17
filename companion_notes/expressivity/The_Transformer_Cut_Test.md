# The Transformer Cut Test: Does a Transformer Starve When Its Keys and Values Are Detached?

**What this is.** A CPU test of the cut described in §7 of [How_a_Detached_Context_Starves_the_Gen1_SPLM.md](How_a_Detached_Context_Starves_the_Gen1_SPLM.md). The subject is the matched transformer of the Gen 1 Dyck test, trained twice: as built, and with its keys and values computed from detached states. Both versions are trained on two tasks:

- **Dyck-2 to depth 12.** What a later position looks for there, every position needs for itself anyway.
- **Induction.** The standard circuit needs earlier positions to write a feature that only later positions use.

**Status 2026-12-16: Dyck-2 runs done; TX2 hits: the cut costs the transformer 0.016 (§6). Check TX1 passes (§4). The induction runs (TX3, TX4) have not been made: the induction task was revised after the confirmation, to random offsets (§2.3), and the revision awaits the author's confirmation.**

## Contents

- [1. The question](#1-the-question)
- [2. Definitions](#2-definitions)
- [3. Arms and training](#3-arms-and-training)
- [4. Check TX1](#4-check-tx1)
- [5. Calls](#5-calls)
- [6. Results](#6-results)
- [7. What each outcome means](#7-what-each-outcome-means)
- [8. Files](#8-files)

## 1. The question

The Gen 1 SPLM computes its context from detached states. Its training keeps the gradient that teaches a position to *read* its context and drops the one that teaches earlier positions what to *write* (§3 of the detached-context note). A standard transformer has no such cut, but the same cut takes one line: compute the keys and values from detached states.

The question is what that cut costs a transformer, and on which tasks. The detached-context note (§7) argues that the cost should grow with how much later positions need something that no earlier position needs for its own prediction:

- A transformer's reader chooses where to look, and its query, key and value weights still train under the cut. So it can pick out whatever earlier positions hold for their own reasons.
- The SARF-faithful SPLM's reader averages with fixed weights, so it can use only what the writers prepared.

Two tasks put that argument to the test: one where the needed information is already held for its own sake (Dyck-2), and one where it must be written for others (induction).

## 2. Definitions

### 2.1 The cut

In each block of the matched transformer, with $h_{t}$ the residual state at position $t$ entering the block and $\mathrm{LN}$ the block's LayerNorm, attention computes

$$
q_{t} = W_{Q} \mathrm{LN}(h_{t}), \qquad k_{s} = W_{K} \mathrm{LN}(h_{s}), \qquad v_{s} = W_{V} \mathrm{LN}(h_{s}),
$$

and position $t$ takes the softmax-weighted sum of the values $v_{s}$, $s \le t$, with weights from $q_{t} \cdot k_{s}$. The cut replaces the keys and values by

$$
k_{s} = W_{K} \mathrm{LN}(\mathrm{sg}(h_{s})), \qquad v_{s} = W_{V} \mathrm{LN}(\mathrm{sg}(h_{s})),
$$

where $\mathrm{sg}$ (stop-gradient) is the identity in the forward pass and has zero derivative. Then:

- **The forward pass is unchanged,** value for value.
- **The weights $W_{Q}$, $W_{K}$, $W_{V}$ and the LayerNorm still receive their gradient.** The cut acts on the states, not on the weights. That is the reading.
- **The loss at $t$ has zero gradient into $h_{s}$ through attention, for every $s \le t$ and in every block.** That is the writing. A position's state is then shaped only by its own loss, through its own query and its own residual path.

The case $s = t$ is included: a position's own key and value are cut too, as a position's own state is cut from its own context in the Gen 1 SPLM.

In code ([`detached_context/tx_arms.py`](../../notebooks/conservative_arch/detached_context/tx_arms.py)), the block passes both inputs to attention, which applies the same projection to each and takes the query from one and the keys and values from the other:

```python
x = x + self.attn.forward_cut(self.ln1(x), self.ln1(x.detach()))
...
q, _, _ = self.qkv(xq).split(Dm, dim=-1)       # the query: from the live states
_, k, v = self.qkv(xkv).split(Dm, dim=-1)      # keys and values: from the detached states
```

The full projection is applied to both inputs, so the matrix products are the same as in the uncut arm and the forward pass is identical bit for bit (check TX1b).

### 2.2 Dyck-2

The task, the data and the score are those of the Gen 1 Dyck test ([The_Dyck_Test_of_the_Gen1_SPLM.md](The_Dyck_Test_of_the_Gen1_SPLM.md), §2.1, §2.2, §4.1). The score is the top accuracy at memory positions on the deep test (2,000 strings of depth 5 to 12): where the current token is a closing bracket and the stack is not empty, does the model put more weight on the closing bracket that matches the top of the stack than on the other one?

A transformer can solve it by looking back at brackets directly. What a later position looks for is the bracket's type and its depth, and every position needs both for its own prediction anyway. So, by the argument of §1, the cut should cost little here.

### 2.3 Induction

A string is 64 content tokens $c_{0}, \dots, c_{63}$ drawn from 256. One segment of $m$ tokens, with $m$ uniform in 8 to 16, appears twice: at a random start $a$ and again at a random start $b \ge a + m + 1$. The segment's tokens are distinct; every other token is drawn from the remaining $256 - m$, so each token of the segment occurs exactly at its two copies. The input is the beginning-of-string token followed by $c_{0}, \dots, c_{62}$, and the target at each position is the next content token.

**The score** is the accuracy on the second copy after its first token: the targets $c_{b+1}, \dots, c_{b+m-1}$. At each of those positions, the token to predict is the one that followed the current input token in the first copy. Nothing else in the string predicts it, and chance is about $1/255$. The first token of the second copy cannot be predicted and is not scored. The script checks on generated strings that every scored target follows the unique earlier occurrence of the current token.

**Why the offsets are random.** In the first version of the design, the strings were 32 random tokens followed by the same 32 again. There a head that always attends 31 positions back solves the whole task from position alone, with no induction circuit and nothing written for others. With a random segment length and random starts, no fixed offset finds the earlier copy.

**What the standard circuit needs** (Elhage et al. 2021; Olsson et al. 2022). A first-block head writes, at each position, which token came before it. A second-block head at position $t$ then looks for the earlier position whose previous token equals the current token, and copies that position's token. The previous-token feature written at a position serves only later positions' keys, so under the cut no gradient asks for it.

**A route on the reading side alone.** A cut model might still find the earlier copy of the current token in the first block, which needs only the token's identity, held for its own sake. It could then look one position further on in the second block, through the position embeddings. That would need the second block's query and key weights to map a position to the next one, which they can still learn under the cut. Whether training finds this route is part of what the test measures.

## 3. Arms and training

| arm | model | parameters, Dyck | parameters, induction |
| --- | --- | ---: | ---: |
| transformer | `MatchedGPT`: width 64, 2 blocks, 4 heads, tied embeddings | 104,768 | 120,640 |
| transformer, cut | the same, with the cut of §2.1 in both blocks | 104,768 | 120,640 |

Both arms are built by the same constructor in the same order, so a seed gives them identical initial weights (check TX1a).

Training is the Gen 1 Dyck test's:

- batches of 64;
- AdamW with weight decay 0.01;
- 200 warm-up steps, then cosine decay to a tenth of the peak rate;
- gradient clipping at 1.0;
- 4,000 steps on seeds 0, 1 and 2.

The peak rate is 3e-3 for both arms and both tasks: the rate the transformer chose in the Dyck test's selection (§6.1 of that note). Dyck draws its batches from the same 50,000 training strings with the same generator as the Dyck test, so the uncut arm repeats the Dyck test's transformer runs. Induction draws fresh strings for every batch; its validation and test sets are 2,000 strings each, from fixed seeds.

## 4. Check TX1

Run on 2026-12-16 ([`results/checks_tx_output.txt`](../../notebooks/conservative_arch/detached_context/results/checks_tx_output.txt)), with random weights of ordinary size (every matrix drawn with variance one over its input width):

- **TX1a, same weights:** for the same seed, every parameter of the two arms is equal. Pass.
- **TX1b, same forward:** on a Dyck batch and an induction batch in training mode, the largest logit difference is exactly 0. Pass.
- **TX1c, gradient paths,** in float64 on one induction string of 24 positions. As in §5 of the detached-context note, the true dependence of the loss at $t$ on the input at $s$ comes from central differences, and is compared with the gradient training sees:
  - uncut: earlier inputs 3.166 true, 3.166 gradient; same position 3.214 true, 3.214 gradient;
  - cut: earlier inputs 3.166 true, **0** gradient; same position 3.214 true, 2.551 gradient.

  The cut model's losses depend on earlier inputs exactly as the uncut model's do, and training sees none of it. Pass.
- **TX1d, the weights still learn:** in the cut arm's second block, the key weights receive a gradient of norm 0.090 and the value weights 0.287. Pass.

The same-position gradient of the cut arm is 21% short of the true dependence (2.551 against 3.214). A position's own key and value carry part of its own loss's dependence on its input, and they are cut too. The SARF-faithful SPLM loses only 3% there (§5 of the detached-context note), because its own state is one term of a uniform mean.

## 5. Calls

Confirmed by the author on 2026-12-16, before any training run.

| id | call | probability |
| --- | --- | ---: |
| TX1 | the cut arm computes the same function, and its training gradient into earlier positions is exactly zero | check |
| TX2 | on Dyck-2, the cut costs the transformer at most 0.05 in deep-test top accuracy (median over seeds) | 55% |
| TX3 | the uncut transformer reaches at least 0.9 accuracy on the second copy (median over seeds) | 85% |
| TX4 | the cut transformer stays below 0.5 accuracy on the second copy (median over seeds) | 55% |

TX4's probability is modest because of the route on the reading side (§2.3).

## 6. Results

### 6.1 Dyck-2 (done 2026-12-16)

All six runs finished; none failed. The numbers are from `results/tx_summary.txt`, written by `score_tx.py`: top accuracy at memory positions (§2.2 of the Dyck note), median over the three seeds.

| arm | deep test | lowest seed | highest seed | typical test | validation loss |
| --- | ---: | ---: | ---: | ---: | ---: |
| transformer | 1.000 | 1.000 | 1.000 | 1.000 | 0.923 |
| transformer, cut | 0.984 | 0.973 | 0.986 | 0.986 | 0.941 |

The uncut arm repeats the Dyck test's transformer runs exactly: same seeds, same batches, and deep-test accuracies and validation losses equal to six decimals.

By depth and by lag (deep test, median over seeds), the cut arm:

| | depth 1 | depth 2 | depth 3–4 | depth 5–6 | depth 7–9 | depth 10–12 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| transformer, cut | 1.000 | 0.999 | 0.979 | 0.974 | 0.964 | 0.982 |

| | lag 2–3 | lag 4–7 | lag 8–15 | lag 16–31 | lag 32–64 |
| --- | ---: | ---: | ---: | ---: | ---: |
| transformer, cut | 0.991 | 0.991 | 0.980 | 0.973 | 0.963 |

The uncut arm is at 1.000 in every bin, its lowest bin being 0.9997.

**TX2 hits: the cut costs the transformer 0.016** (1.000 against 0.984), within the threshold of 0.05. The cost grows slightly with depth and with lag, at most 0.037 in any bin.

**Set beside the Gen 1 cells.** The as-built Gen 1 cells, whose context carries the same cut, sit 0.09 to 0.26 below the transformer on this test (§6.2 of the Dyck note). The cut transformer loses 0.016. On Dyck-2, then, the cut by itself costs little. Most of the Gen 1 cells' shortfall comes with readers that cannot choose where to look, as §1 argued. The other half of that argument, that the cut costs a transformer much where earlier positions must write for others, is what the induction runs test.

### 6.2 Induction

Not run: the revised task (§2.3) awaits the author's confirmation.

## 7. What each outcome means

- **TX2, TX3 and TX4 all hit.** The cut costs a transformer little where later positions find what they need already held for its own sake, and much where earlier positions must write for others. The cost of the detached context is set by what the task needs written, not by the cut alone. The SARF-faithful SPLM, whose reader cannot choose where to look, needs prepared writing even for Dyck-2.
- **TX2 hits, TX3 hits, TX4 misses.** The cut transformer learns induction anyway, presumably by the route on the reading side. A transformer's learned addressing can make up for writing nobody asked for. Reading its attention patterns would show which route it took.
- **TX2 misses.** Even on Dyck-2 the cut costs a transformer more than 0.05. Positions write something for later ones that they do not need themselves, even on this task, and the argument of §1 is too simple.
- **TX3 misses.** The uncut transformer does not learn induction at this size and budget, and TX4 cannot be read.

## 8. Files

- [`notebooks/conservative_arch/detached_context/tx_arms.py`](../../notebooks/conservative_arch/detached_context/tx_arms.py): the two arms.
- [`notebooks/conservative_arch/detached_context/induction_task.py`](../../notebooks/conservative_arch/detached_context/induction_task.py): the induction strings. Run it to check that every scored target follows the unique earlier copy of the current token.
- [`notebooks/conservative_arch/detached_context/checks_tx.py`](../../notebooks/conservative_arch/detached_context/checks_tx.py): check TX1.
- [`notebooks/conservative_arch/detached_context/train_tx.py`](../../notebooks/conservative_arch/detached_context/train_tx.py): one run.
- [`notebooks/conservative_arch/detached_context/queue_tx.py`](../../notebooks/conservative_arch/detached_context/queue_tx.py): the 12 runs, 4 workers of 2 threads.
- [`notebooks/conservative_arch/detached_context/score_tx.py`](../../notebooks/conservative_arch/detached_context/score_tx.py): scores TX2 to TX4 from the runs that exist; writes `results/tx_summary.txt` and `results/tx_calls.json`.

**References.**

- N. Elhage et al. (2021). A mathematical framework for transformer circuits. *Transformer Circuits Thread*.
- C. Olsson et al. (2022). In-context learning and induction heads. *Transformer Circuits Thread*.
