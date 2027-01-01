# The Budget of a Moving-Average Bank: What Five Summaries Hold, and What a Content-Addressed Channel Returns

**What this note is.** An analysis of the two kinds of context channel as mechanisms, set side by side: how much of the earlier tokens a bank of moving averages can pass to whatever reads it, and how much a content-addressed channel can. Three propositions with their proofs, an exact computation on the decays the models learned, and a small recall test trained on CPU with the models' own channel module. The overview of the series is in [00_Context_Channels_Without_the_Content_Term.md](00_Context_Channels_Without_the_Content_Term.md); the two channels are defined there in §4.

**Status 2026-12-30.** The propositions of §3 are proved in this note. The computation of §4 and the test of §5 have run. The test has no calls: what it should show follows from the propositions (§5.3).

**The result in one paragraph.** A bank of $H$ moving averages is a linear map with $H$ rows, fixed before the text is seen. It holds, of the states of the earlier tokens, a total of $H$ tokens' worth: the shares of the individual tokens that the best linear read recovers add up to exactly $H$, however the decays are set and however long the window is, and for Gaussian states no read of any kind recovers more. With five channels and a window of 512 tokens that is under 1% of a token on average, and in the trained banks half of it lies within the last eight tokens. A content-addressed channel has no such total. Its weights are set by the token that reads, so it can return whichever earlier token that token asks for, nearly whole, at any distance, once the match stands out by a few nats more than the logarithm of the window. In the recall test five moving averages recover 0.006 of the wanted item among 128, where no reader of them could recover more than 0.039; one content-addressed channel, given the same training, recovers 0.998. The price of the content-addressed channel is the one already known: a decoding state that grows with the context. The propositions say that the price cannot be avoided by a cleverer choice of decays, or by more channels short of one per token.

## Contents

- [1. Terms and definitions](#1-terms-and-definitions)
- [2. The problem](#2-the-problem)
- [3. The analysis](#3-the-analysis)
- [4. The budget of the trained banks](#4-the-budget-of-the-trained-banks)
- [5. The recall test](#5-the-recall-test)
- [6. What this says about the models, and what it does not](#6-what-this-says-about-the-models-and-what-it-does-not)
- [7. Files](#7-files)

## 1. Terms and definitions

The terms of [00, §1](00_Context_Channels_Without_the_Content_Term.md#1-terms-and-definitions) are used as defined there: token state, source, context channel, decay and decay length, moving-average channel, content term, content-addressed channel, well bank. This note adds the following.

**Bank.** The $H$ context channels of a model taken together. The models here have $H = 5$.

**Distance.** A source $k$ tokens before the token that reads is at distance $k$. The token itself is at distance 0.

**Weight matrix of a bank.** For a bank of moving averages and a token with $N$ earlier tokens, the matrix $W$ with $H$ rows and $N$ columns whose entry $W_{jk}$ is the weight channel $j$ gives the source at distance $k$.

**Reader.** Whatever uses the summaries. In the models it is the well bank, which reads the token's own state and all $H$ summaries. In the analysis it is any function of those inputs.

**Share recovered.** For an estimate of a state: one minus the mean squared error of the estimate divided by the variance of the state. It is 1 when the state is returned whole and 0 when the estimate is no better than the mean state. Written $\rho_k$ for the source at distance $k$.

**Best linear read.** The linear function of the summaries that recovers the largest share of a given source.

**Budget of a bank.** The sum over the earlier tokens of the shares the best linear read recovers: how many tokens' worth of the window the bank holds.

**Recall by content.** A read in which the source that is wanted is fixed by what it holds, compared with what the reading token asks for, and not by where it stands.

**Window.** The tokens a model sees at once. The ladder trains on windows of 512 tokens, so the last token of a window has 511 earlier tokens.

## 2. The problem

The series has measured what the content term is worth on a trained model. SR2-NC, with moving-average channels, settles at 75.54 against SR2's 58.32, a gap of 0.259 nats ([06](06_SR2_NC_Results.md)). A conservative attention in the pair slot gives the reading by content back at two layers: SR2-NP-NC-XF settles at 58.78 against SR2-NP's 58.51 ([09](09_SR2_NP_NC_XF_Results.md)). The same arm at eight layers settles at 55.13 against 49.27 for SR2-NP-L8, whose channels are content-addressed: 0.112 nats apart ([13](13_SR2_NP_NC_XF_L8_Results.md)).

The overview states the reason for the first gap in words: a moving average "weighs an earlier token by its distance alone, so it cannot pick out one earlier token for what that token holds" ([00, §2](00_Context_Channels_Without_the_Content_Term.md#2-the-problem)). That sentence leaves three things open.

1. **How much can a bank of moving averages hold?** A weighted mean is not nothing: with five different decays a reader could try to take the means apart again.
2. **Does it depend on the decays?** Training moves them. In the eight-layer arm the slowest channel went from a decay length of 200 tokens to 1,494. Could a better set of decays hold more?
3. **What exactly does the content term add,** and is the growing decoding state the necessary price of it?

The questions are about the two mechanisms, not about one trained model, so they can be answered by analysis and checked on a task small enough to train on a laptop.

## 3. The analysis

### 3.1 A bank of moving averages is a linear map with H rows

Write $h$ for the state of the token that reads and $x_k$ for the state of the source at distance $k$, for $k$ from 1 to $N$. By [00, §4.2](00_Context_Channels_Without_the_Content_Term.md#42-the-moving-average-channel), channel $j$ returns

$$\xi^{(j)} = w_j h + \sum_{k=1}^{N} W_{jk} x_k, \qquad W_{jk} = \frac{\alpha_j^{k}}{Z_j}, \qquad Z_j = \sum_{r=0}^{N} \alpha_j^{r}$$

where $w_j = 1/Z_j$ is the weight of the token itself. Three properties of this form carry the whole analysis.

- **The weights are positive and each channel's weights sum to one.** Over the earlier tokens alone, each row of $W$ sums to less than one.
- **The weights do not depend on any state.** The matrix $W$ is the same for every token of every text, up to the normalisation near the start of a sequence. In particular it does not depend on $h$: the bank is computed before the reading token has asked for anything.
- **The map from the earlier states to the summaries is linear, and it has $H$ rows.** Its rank is at most $H$, whatever $N$ is.

The reader knows $h$, so the term $w_j h$ can be taken off each summary. What the reader learns about the earlier tokens is what the $H$ sums over the earlier tokens hold.

### 3.2 The budget identity

**Proposition 1.** Suppose the states of different sources are uncorrelated and have the same covariance matrix. Let

$$P = W^{\top} \left( W W^{\top} \right)^{-1} W$$

be the projector onto the row space of $W$, with the inverse replaced by the pseudo-inverse if two channels have the same decay. Then the best linear read of the source at distance $k$ returns

$$\hat{x}_k = \sum_{m=1}^{N} P_{km} x_m$$

which is the source itself with weight $P_{kk}$, mixed with the other sources. It recovers the share $\rho_k = P_{kk}$, a number between 0 and 1, and the shares add up to the rank of $W$:

$$\sum_{k=1}^{N} \rho_k = \mathrm{rank}(W) \le H$$

If the states are jointly Gaussian, no reader of any kind recovers more.

**Proof.** The summaries are linear in the states, so the best linear read of $x_k$ is its linear regression on the summaries. Write $\Sigma$ for the common covariance. Because the sources are uncorrelated, the covariance between summary $i$ and summary $j$ is $\Sigma$ times the entry in row $i$ and column $j$ of $W W^{\top}$, and the covariance between $x_k$ and summary $j$ is $\Sigma$ times $W_{jk}$. The regression therefore uses the same coefficients for every coordinate of the state: the $k$-th column of $(W W^{\top})^{-1} W$. Applying them to the summaries gives the estimate above.

The error is the source's state minus that estimate. Its mean square is

$$\left[ (1 - P_{kk})^2 + \sum_{m \ne k} P_{km}^2 \right] \mathrm{tr} \Sigma = (1 - P_{kk}) \mathrm{tr} \Sigma$$

because $P$ is a symmetric projector: the squares of the entries of its row $k$ add up to $P_{kk}$. The variance of $x_k$ is $\mathrm{tr} \Sigma$, so the share recovered is $P_{kk}$. The diagonal entries of a projector lie between 0 and 1 and add up to its trace, which is its rank. For jointly Gaussian variables the conditional mean is linear, so the regression is the best estimate of any kind. $\blacksquare$

**What the identity says.**

- **The bank has a budget, and the budget is the number of channels.** Five channels hold five tokens' worth of the earlier states. Averaged over the 511 earlier tokens of a window, the share recovered is 5/511, or 0.98%.
- **The decays decide where the budget lies, not how large it is.** Shortening a decay moves budget toward the nearest tokens; lengthening it spreads the same unit thinner over more tokens. No set of decays holds more, and neither does any other set of weights that depend on the distance alone: the proof uses nothing about the exponential form.
- **A channel buys one unit.** To hold every earlier token whole a bank needs as many channels as there are earlier tokens. Its state then grows with the context, which is the property the content-addressed channel is charged with.
- **The budget counts what is specific to a source.** A part of the state shared by all the sources of a window, such as its topic, is passed by any channel whose weights are spread out. That is what a mean is good for, and the proposition's assumption of uncorrelated sources leaves it out.
- **States drawn from a finite table.** The best linear read recovers $\rho_k$ for any distribution of the states with uncorrelated sources; the simulation of §5.5 confirms it for states drawn from a table of token vectors. A reader that is not linear and knows the table can in principle do better, by searching for the combination of table entries that reproduces the summaries. Proposition 2 says what such a reader is up against.

### 3.3 A bound that needs no assumption on the states

**Proposition 2.** Let

$$m_k = \sum_{j=1}^{H} W_{jk}$$

be the total weight the source at distance $k$ has over the $H$ channels. Replacing the state of that source by any other state moves the summaries by exactly $m_k$ times the size of the change, the movement being measured as the sum over the channels of the lengths of the changes in the summaries. The totals add up to less than $H$ over the earlier tokens, so fewer than half of the $N$ sources have a total above $2H/N$.

**Proof.** If $x_k$ changes by $\delta$, the summary of channel $j$ changes by $W_{jk} \delta$, of length $W_{jk} \lVert \delta \rVert$; adding over the channels gives $m_k \lVert \delta \rVert$. Each row of $W$ sums to less than one, so the totals sum to less than $H$. If half of them or more exceeded $2H/N$, their sum would exceed $H$. $\blacksquare$

For at least half of a window, then, a change in what a source holds reaches the reader divided by at least $N/(2H)$: by 51 for 511 earlier tokens and five channels. This holds for any states, any decays and any reader. A reader that must give different answers for two windows that differ in one such source has to turn a difference of that size back into a difference of order one, and its slope must grow in proportion to the length of the window to do it.

### 3.4 What a content-addressed channel returns

By [00, §4.3](00_Context_Channels_Without_the_Content_Term.md#43-the-content-addressed-channel), the weight a content-addressed channel gives a source is the softmax, over the sources up to the token, of the distance term plus the content term. The row of weights is computed by the reading token, for itself.

**Proposition 3.** Suppose the logit of the wanted source, distance term plus content term, exceeds the logit of each of the $N$ other sources by at least $\gamma$. Write $x_{\ast}$ for the wanted state and $\xi$ for the channel's summary. Then the wanted source has weight

$$w_{\ast} \ge \frac{1}{1 + N e^{-\gamma}}$$

and the summary differs from the wanted state by at most the share $1 - w_{\ast}$ of the largest distance between the wanted state and another state of the window:

$$\lVert \xi - x_{\ast} \rVert \le (1 - w_{\ast}) \max_{m} \lVert x_m - x_{\ast} \rVert$$

No assumption on the states is needed.

**Proof.** The softmax gives the wanted source the weight one over one plus the sum, over the other sources, of the exponentials of their logits minus its own; each term is at most $e^{-\gamma}$. For the second part, the weights sum to one, so the summary minus the wanted state is the sum over the other sources of each one's weight times its state minus the wanted state. Its length is at most the total weight of the other sources, $1 - w_{\ast}$, times the largest of those distances. $\blacksquare$

**What it says.**

- **The margin needed grows with the logarithm of the window.** With $\gamma$ three nats above $\ln N$, the weight is at least 0.953, so the summary is the wanted state to within 4.8% of its largest distance to another state of the window. For 511 other sources that is a margin of 9.2 nats.
- **Distance is paid for inside the margin.** A source $\Delta$ tokens further back than a competitor starts $\Delta/\tau_j$ nats behind it ([00, §4.3](00_Context_Channels_Without_the_Content_Term.md#43-the-content-addressed-channel), point 2). A channel with a long decay length pays little.
- **There is no total shared between the sources.** Each reading token gets its own row of weights. Over tokens that ask for different sources, every source of the window can be returned nearly whole: added over the sources, what is returned can come to nearly $N$ tokens' worth, where the moving averages return $H$.
- **The price.** The row depends on the reading token's query, so it cannot be built by updating the previous token's row, and decoding must keep the state and key of every earlier token ([00, §4.3](00_Context_Channels_Without_the_Content_Term.md#43-the-content-addressed-channel), point 3). By the third remark under Proposition 1 this is not a defect of the design: returning any of $N$ sources whole needs $N$ units, whoever holds them.
- **The moving average is the special case with the content term at zero.** A content-addressed bank can do whatever a moving-average bank does; the converse fails by the factor $N/H$.

### 3.5 Side by side

| property | bank of five moving averages | content-addressed channel |
| --- | --- | --- |
| a source's weight depends on | its distance | its distance, and its key against the reading token's query |
| the weights are fixed | before the text is seen: the same row for every token | by the reading token, for itself |
| share of one source the reader can recover | set by the source's distance, whatever the token asks | up to one for the source the token asks for, whichever it is |
| shares added over a window of 511 earlier tokens | 5 at most | up to nearly 511, over tokens that ask for different sources |
| effect on the summaries of changing what one source holds | the source's total weight times the change: below 2% of it for at least half the window | up to the whole change, for the source asked for |
| what it is good at | the nearest few tokens, and what the window shares | any single source, near or far |
| state to decode the next token | five summaries | the state and key of every earlier token |

## 4. The budget of the trained banks

**Method.**

- **What is computed.** For the last token of a 512-token window, the weight matrix $W$ of the five moving-average channels over the 511 earlier tokens, and from it the shares $\rho_k$ of Proposition 1 and the totals $m_k$ of Proposition 2.
- **From which data.** Only the five trained decays, read from the `xi_alphas` field of the training logs: the common starting values; SR2-NP-NC-XF at its last logged step, 32,450; SR2-NP-NC-XF-L8 at step 8,400, the last step logged when this was computed. No text and no model weights are involved.
- **How.** Each row of $W$ is the softmax of the distance term over the 512 sources, as the channel module builds it, with the token's own column dropped afterwards. The shares are the squared row lengths of the orthonormal factor of a QR factorisation of the transpose of $W$, which is the diagonal of $P$ computed stably.
- **Why.** It shows where each trained bank spends its five units.
- **Code.** [`channel_budget.py`](../../notebooks/conservative_arch/channel_budget/channel_budget.py); numbers in [`budget.json`](../../notebooks/conservative_arch/channel_budget/results/budget.json).

![Share of each earlier token the five summaries hold, and where the budget lies](../figures/pair_force_without_content/channel_budget.png)

**Figure 1.** The moving-average banks of the series, computed from their decays. (a) The share of a source's state that the best linear read of the five summaries recovers, against the source's distance, on logarithmic axes. (b) The same shares added up from distance 1 outward. Script: [`_make_channel_budget_figs.py`](../figures/_make_channel_budget_figs.py).

| bank | decay lengths (tokens) | share at distance 1 | at 2 | at 8 | at 32 | at 128 | budget within 8 tokens | within 32 | beyond 128 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| at the start of training | 1.4, 3.5, 19.5, 99.5, 199.5 | 0.877 | 0.272 | 0.071 | 0.016 | 0.0045 | 2.08 | 3.02 | 1.03 |
| SR2-NP-NC-XF, last step | 0.8, 2.1, 5.9, 23.2, 219 | 0.982 | 0.551 | 0.130 | 0.024 | 0.0050 | 2.67 | 3.75 | 0.55 |
| SR2-NP-NC-XF-L8, step 8,400 | 1.0, 2.7, 9.1, 52.6, 1,494 | 0.950 | 0.385 | 0.111 | 0.022 | 0.0025 | 2.35 | 3.30 | 0.94 |

In every bank the budget is 5.000000 to the precision of the computation.

**Reading.**

1. **The previous token is held nearly whole, the one before it at 0.27 to 0.55, and no token further back at more than 0.34.** Beyond distance 32 no source is held at more than 2.2%. The median share over the window is 0.16% to 0.37%.
2. **About half of the budget lies within the last eight tokens** (2.08 to 2.67 of the five units), and three fifths to three quarters within the last 32.
3. **Training moved the budget without enlarging it.** At the start 1.03 of the five units lie beyond distance 128. The two-layer arm shortened its four faster channels, gained at distances 1 and 2, and ended with 0.55 of a unit beyond distance 128. The eight-layer arm lengthened its slowest channel to 1,494 tokens and at step 8,400 keeps 0.94 of a unit there. That is 0.94 of one token spread over 383 sources: 0.25% each.
4. **By Proposition 2, 93% to 95% of the 511 sources have a total weight below $2H/N$** in the three banks, against the half the proposition guarantees.

For comparison, SR2's content-addressed channels on real text: at positions where the next token had occurred 17 to 256 tokens back, the longest channel of the second layer puts more than 0.1 of its weight on that earlier occurrence in 20% of the cases and more than half in 7.3% ([00, §4.5](00_Context_Channels_Without_the_Content_Term.md#45-what-the-content-term-does-in-a-trained-model)). The five moving averages of the banks above give a source beyond distance 16 a total weight of at most 0.036, all five channels together, and give it to every source at that distance alike.

## 5. The recall test

### 5.1 The task

A window holds $n$ items and then one query.

- **Item.** A token with a key and a value. The key is one of 128, coded one-hot, and no key occurs twice in a window. The value is a vector of 16 independent standard Gaussian numbers.
- **Query.** A token that carries one of the $n$ keys of the window, chosen with equal chances, no value, and a flag that marks it as the query.
- **Answer.** The value stored with the query's key. The wanted item is therefore 1 to $n$ tokens back, with equal chances.
- **State.** A token's state is its key code, its value and the flag, a vector of width 145.

The task is recall by content in its plainest form: which earlier token is wanted is fixed by its key, and its position is of no help. Gaussian values make Proposition 1 exact for every reader (its point 4): the keys tell a reader at best where each item stands, and the values are independent of the keys.

### 5.2 The two models

The two models are one model with one switch.

- **Channels.** Both read the window through `MultiChannelXi`, the context-channel module of the models ([`model_multixi.py`](../../notebooks/conservative_arch/multixi/model_multixi.py)), with five channels started at the ladder's decays 0.50, 0.75, 0.95, 0.99 and 0.995, all trained. The **moving-average arm** has `content_route=False`. The **content-addressed arm** has `content_route=True`: the same softmax with the content term added, key width 48, the query map started at zero and the key map at small random values, as in the models. A third arm has a single content-addressed channel, started at a decay of 0.99.
- **Reader.** Both pass the query's state and the summaries to the same reader, a network with two hidden layers of 512 units, which returns its estimate of the wanted value.
- **Training.** The same seed gives the same windows to every arm. Adam at a rate of 0.001 with a warm-up of 200 steps and a cosine decay, 3,000 steps of 128 windows, squared error. Three seeds for every arm and every $n$ of 2, 4, 8, 16, 32, 64 and 128. Two additions: the largest window again with 6,000 steps, for every arm and seed, and the moving-average arm at 2 and 4 items with 12,000 steps, on one seed.
- **Measure.** The share of the wanted value recovered (§1) on 20,000 fresh windows, the same for every arm and seed, overall and by the distance to the wanted item.
- **Code.** [`recall_test.py`](../../notebooks/conservative_arch/channel_budget/recall_test.py); one file of results per run in [`results/recall/`](../../notebooks/conservative_arch/channel_budget/results/recall/), with the two additions in `results/recall_longer/` and `results/recall_side/`. The test builds only the query's row of the channel weights; each run checks that row against the module's own forward pass.

### 5.3 What the analysis says the test must show

1. **The moving-average arm cannot exceed $\min(5, n)/n$,** at any $n$, with any reader and any amount of training. This is Proposition 1 with the rank of $W$ equal to the smaller of five and $n$.
2. **By distance, it cannot exceed the share $\rho_k$ of its own trained decays.**
3. **A reader that returns the mean of all the values in the window recovers exactly $1/n$.** It is the least a moving-average arm should reach: a single slow channel computes that mean.
4. **Nothing in the analysis keeps the content-addressed arms below one.** Whether training gets them there is the open part of the test.

### 5.4 Results

![Share of the wanted value recovered, against the number of items and against the distance](../figures/pair_force_without_content/recall_test.png)

**Figure 2.** The recall test. (a) The share of the wanted value recovered against the number of items in the window, after 3,000 steps; the last column is the window of 128 items again, trained twice as long. The dotted line $1/n$ lies under the line of the moving-average arm. (b) The same share against the distance to the wanted item, in windows of 128 items after 3,000 steps, with the distances pooled in octaves; the diamonds are the bound at the arm's trained decays, pooled the same way. Markers are means over three seeds; bars in (a) run from the lowest seed to the highest. Script: [`_make_channel_budget_figs.py`](../figures/_make_channel_budget_figs.py).

| items in the window | five moving averages | five content-addressed channels | one content-addressed channel | bound for five moving averages | mean of all the values |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | 0.497 (0.497 to 0.497) | 0.998 (0.998 to 0.998) | 0.991 (0.990 to 0.991) | 1.000 | 0.500 |
| 4 | 0.248 (0.248 to 0.248) | 0.997 (0.996 to 0.997) | 0.993 (0.993 to 0.993) | 1.000 | 0.250 |
| 8 | 0.119 (0.119 to 0.120) | 0.995 (0.995 to 0.995) | 0.994 (0.994 to 0.994) | 0.625 | 0.125 |
| 16 | 0.063 (0.063 to 0.064) | 0.994 (0.994 to 0.994) | 0.994 (0.994 to 0.994) | 0.312 | 0.062 |
| 32 | 0.030 (0.030 to 0.031) | 0.995 (0.995 to 0.995) | 0.993 (0.993 to 0.993) | 0.156 | 0.031 |
| 64 | 0.012 (0.012 to 0.013) | 0.993 (0.992 to 0.993) | 0.990 (0.990 to 0.991) | 0.078 | 0.016 |
| 128 | 0.006 (0.006 to 0.006) | 0.976 (0.974 to 0.978) | 0.954 (0.950 to 0.958) | 0.039 | 0.008 |

Each cell is the mean over the three seeds, with the lowest and the highest seed in brackets. The bound is $\min(5, n)/n$ and the last column is $1/n$.

The largest window again, trained twice as long:

| 128 items | five moving averages | five content-addressed channels | one content-addressed channel |
| --- | ---: | ---: | ---: |
| 3,000 steps | 0.006 (0.006 to 0.006) | 0.976 (0.974 to 0.978) | 0.954 (0.950 to 0.958) |
| 6,000 steps | 0.006 (0.006 to 0.007) | 0.998 (0.998 to 0.998) | 0.998 (0.998 to 0.998) |

**Reading.**

1. **The content-addressed arms recall the wanted item at every size.** From 2 to 64 items the share recovered is between 0.993 and 0.998 with five channels and between 0.990 and 0.994 with one. At 128 items the two reach 0.976 and 0.954 in 3,000 steps and were still improving when training stopped; trained twice as long they reach 0.998 and 0.998. One channel is enough: each query asks for one item. The one-channel model has 433,777 parameters against the 716,821 of the moving-average model, because its reader is handed one summary and not five.
2. **The moving-average arm is at the level of the mean at every size:** 0.497, 0.248, 0.119, 0.063, 0.030, 0.012, 0.006 for 2 to 128 items, against $1/n$ of 0.500, 0.250, 0.125, 0.062, 0.031, 0.016, 0.008. The largest difference is 0.006, at eight items, a little over two sampling errors. Twice the training at 128 items leaves it at 0.006.
3. **From eight items on the bound binds, and the trained arm is below it.** The bound is 0.625 at eight items and 0.039 at 128. A linear reader that is told where the wanted item stands reaches it (§5.5), so the bound is what the five averages hold and the trained arm's shortfall from it is what its reader failed to take out. At 128 items the two together leave the moving averages with under 4% of the wanted value at best, and under 1% as trained.
4. **At two and four items the budget does not bind, and the trained reader still returns the mean.** Five averages of two or four items hold every item, so the bound is 1. The wanted item's position can be read from the summaries themselves: the keys are coded one-hot, so the entry of the wanted key in the key part of summary $j$ is the weight channel $j$ gives the wanted item, and that weight names its distance. A reader would have to read the position there and then solve the averages for the item at that position. The reader trained here did not learn to: 0.497 and 0.248 after 3,000 steps, and 0.497 and 0.248 after 12,000 steps (one seed). At small windows the result is therefore about what a trained reader takes out of averages, and at large windows about what the averages hold. A content-addressed channel asks neither of its reader: the summary it hands over is already the wanted item.
5. **Distance does not matter to the content-addressed arms.** Panel (b) pools the distances in octaves, because a share at a single distance rests on about 156 of the 20,000 windows and carries a sampling error near 0.03. At 128 items and 3,000 steps the five-channel arm recovers between 0.974 and 0.980 over the eight octaves and the one-channel arm between 0.950 and 0.961. The moving-average arm lies between -0.015 and 0.029 (the first two octaves are single distances, where the sampling error is near 0.03), against a bound at its own trained decays of 0.72 at distance 1, 0.24 at distance 2 and 0.024 in the farthest octave: it does not use even the nearest item, which its fastest channels hold.
6. **What training did to the decays.** The single content-addressed channel started at a decay length of 99.5 tokens and ended at 121, 145, 182, 237, 318, 422, 520 tokens for 2 to 128 items: it flattened its distance term, which this task has no use for, and left the choice to the content term. The moving-average arm at 128 items lengthened its two slowest channels to 256 and 510 tokens, toward the plain mean of the window.
7. **Seeds and sampling.** No two seeds differ by more than 0.008 in any cell of the first table. The 20,000 evaluation windows are the same for every arm and seed; the sampling error of a share on them is 0.0025.

### 5.5 Checks

- **The identity against fitted readers.** On windows of 64 sources with the starting decays, linear readers fitted by least squares on 4,000 simulated windows and scored on 4,000 others recover shares that add up to 4.98 for Gaussian states and 5.01 for states drawn from a table of 4,096 random token vectors, against the budget of 5. The largest difference from $\rho_k$ at any one distance is 0.004.
- **The bound is reached.** A linear reader that is told where the wanted item stands, fitted the same way, recovers on average 1.000, 1.000, 0.624, 0.313, 0.156, 0.078 and 0.039 for 2, 4, 8, 16, 32, 64 and 128 sources: the bound $\min(5, n)/n$ to the third decimal. The bound of §5.3 is therefore not loose: it is what a reader could get if it had the wanted item's position and the right coefficients for that position.
- **The module.** In every run the query's row of weights built by the test reproduces the summaries of the module's own forward pass, to within 1.2e-6.

## 6. What this says about the models, and what it does not

**What it explains.** The analysis gives the kind of the gap of SR2-NC to SR2, though not its size. The wells of SR2-NC are handed a read that holds five tokens' worth, placed almost entirely on the nearest tokens and on what the window shares, and by Proposition 2 a change in a far token reaches them divided by fifty or more. The recall the content term carried in SR2, of tokens 17 to 256 back, is outside what any setting of five decays holds. The conservative attention of SR2-NP-NC-XF is a read of the kind of Proposition 3, which is why it gives the recall back.

**What it says about the eight-layer arm.** In SR2-NP-NC-XF the reading by content is done by the exchange field, and the field writes into the token's state. The well bank still reads the past through five moving averages. By Propositions 1 and 2, what the wells are handed at each layer is the token's own state, about five tokens' worth of the nearest context, and means; that is the same whatever the token is, and a change in a far source reaches them divided by fifty or more. What the field has fetched reaches the wells only as part of the token's own state, one layer later ([00, §6](00_Context_Channels_Without_the_Content_Term.md#6-discussion), "Where the content goes"). In SR2-NP-L8 the wells of every layer are handed five summaries chosen by the token. The analysis makes that difference exact. It does not show that the difference is the cause of the gap at eight layers: the gap is measured on one seed, and the two arms differ in more than where the content lands.

**The slowest channel.** A channel with a decay length far beyond the window computes the mean of the window. By the identity, lengthening it does not add budget: it moves the channel's one unit from the last few hundred tokens to all of them alike. The eight-layer arm's slowest channel did that during training (§4, point 3): its horizon peaked at about 1,600 tokens near step 10,000 and ended at about 700 ([13, §7](13_SR2_NP_NC_XF_L8_Results.md#7-the-channels)). The analysis says what the move can buy, the window's shared part, and what it cannot, any single far token.

**What would test the cause.**

- The diagnostic cells on the finished eight-layer arm, which read how stiff the wells have become and how much of each layer's step is the field's. They are read in [13, §4](13_SR2_NP_NC_XF_L8_Results.md#4-the-eight-layers): the wells stay soft at every layer, and the field acts at every layer without taking one over.
- The twin SR2-NP-NC, which measures the content term's value with no other read of the past by content.
- An arm that hands the field's read to the wells as a sixth summary instead of adding it to the token's state. It would change only where the content lands.

The plan for these, with two further eight-layer arms, is in [12](12_Testing_the_Cause_of_the_Eight_Layer_Gap.md).

**Limits of the analysis.**

- Proposition 1 assumes uncorrelated sources. Real token states share a mean and neighbours resemble each other, which a moving average passes well. The proposition counts the part of a state that is specific to its token.
- For states from a finite table a reader that is not linear can in principle exceed the linear budget. Proposition 2 bounds what it has to work with, and the test uses Gaussian values, for which the budget binds every reader.
- The test's reader is a plain network, not the well bank, and the test has one layer.

## 7. Files

| what | where |
| --- | --- |
| the budget computation and the fitted-reader checks | [`notebooks/conservative_arch/channel_budget/channel_budget.py`](../../notebooks/conservative_arch/channel_budget/channel_budget.py) |
| the recall test | [`notebooks/conservative_arch/channel_budget/recall_test.py`](../../notebooks/conservative_arch/channel_budget/recall_test.py) |
| numbers | [`notebooks/conservative_arch/channel_budget/results/`](../../notebooks/conservative_arch/channel_budget/results/) |
| figures | [`_make_channel_budget_figs.py`](../figures/_make_channel_budget_figs.py) |
