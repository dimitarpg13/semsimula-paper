# 1. The Question and the Construction

Part of [the analytic-tables readings](README.md).

## Contents

1. [Definitions](#11-definitions)
2. [What the tables cost](#12-what-the-tables-cost)
3. [What a replacement must respect](#13-what-a-replacement-must-respect)
4. [What the models already take from counts](#14-what-the-models-already-take-from-counts)
5. [The bigram model as a zero-layer model](#15-the-bigram-model-as-a-zero-layer-model)
6. [The spectral tables](#16-the-spectral-tables)
7. [What an arm would train](#17-what-an-arm-would-train)

---

## 1.1 Definitions

- **Token type, vocabulary.** The GPT-2 tokenizer has $V$ = 50,257 token types. A token type is an entry of the vocabulary; a token is one occurrence of a type in the text.
- **Width.** Every Gen 3 model here has width $d$ = 384: a token's state is a vector of 384 numbers.
- **Input table.** A matrix $E$ with one row $E_x$ of $d$ numbers per type. A token of type $x$ at position $t$ starts at the state $h_0 = E_x + P_t$, with $P_t$ the position's own row.
- **Output head.** A matrix $W$ with one row $W_y$ per type, and an output bias $b$ with one number per type. After the last layer the **logit** of type $y$ is $h_L \cdot W_y + b_y$, and the next-token probabilities are the softmax of the logits.
- **The tables.** The input table and the output head together.
- **Loss, perplexity.** The loss is the mean over the targets of the negative log-probability the model gives the target, in nats. The perplexity is its exponential.
- **Unigram prior.** $p(y)$, the share of the training tokens that are of type $y$, from counts with one added to each. A model that knows only $p$ scores the unigram prior's loss.
- **Zero-layer model.** A model that scores the next token from the current token alone, with no layer: the logit of $y$ after a token of type $x$ is $\beta_y + e_x \cdot w_y$, for an input row $e_x$, an output row $w_y$ and a bias $\beta_y$.
- **Gain.** The unigram prior's loss minus a model's loss, on the same targets.
- **Frequency fifth, frequency band.** The vocabulary ranked by training frequency and cut into five groups of equal size, from the rarest to the most frequent fifth; and the finer cut used in [Embedding_Head_Alignment_Test.md](../Embedding_Head_Alignment_Test.md): the 100 most frequent types, ranks 100 to 1,000, ranks 1,000 to 10,051, and the rest.

## 1.2 What the tables cost

**Parameters.** Each table has $50{,}257 \times 384 = 19{,}298{,}688$ numbers. Together they hold 38,597,376 of SR2-NP-L8's 76,594,057 parameters, 50.4%. Everything else (the context channels, the well bank, the registers, the positions) is 37,996,681.

**Time.** The tables are not where the training step goes. Of an estimated 879 ms per training micro-batch on an A100, the head's forward and backward pass takes 12 ms (1.4%), and the loss, the embedding lookup, the O-step and the LayerNorm together 14 ms; the well bank takes 78% ([eigensolves_optimization/02_Where_the_Training_Step_Goes.md](../eigensolves_optimization/02_Where_the_Training_Step_Goes.md)). The optimizer's update of the tables was never timed apart from the rest.

**Data.** What is slow about the tables is how they are trained. An input row $E_x$ receives a gradient only on steps whose batch contains a token of type $x$, while weight decay acts on every step ([Embedding_Head_Alignment_Test.md](../Embedding_Head_Alignment_Test.md), §7). The four rarer fifths of the vocabulary, 40,206 types, make up 10.8% of the tokens.

So replacing the tables could save parameters, and possibly training tokens. It could not shorten the step by more than about 3%.

## 1.3 What a replacement must respect

Two results of the tied-embedding arms constrain any closed form.

- **One shared table costs perplexity.** Tying the head to the input table cost SR2-NP 1.44% (59.35 against 58.51, [Stage3b_SR2_NP_Tied_Embeddings.md](../Stage3b_SR2_NP_Tied_Embeddings.md)). With the pair force it cost 5.1% and moved the model to another operating regime ([Stage3d_SR2_Tied_With_Pair_Force.md](../Stage3d_SR2_Tied_With_Pair_Force.md)).
- **The two roles want different rows.** In the untied SR2-NP a type's input row and output row have cosine 0.02 to 0.05. After the best linear map shared by all types the median cosine is 0.28 for the rarest fifth and 0.56 for the most frequent ([Embedding_Head_Alignment_Test.md](../Embedding_Head_Alignment_Test.md)).

A read-out by distance, in which the logit of $y$ falls with the squared distance of $h_L$ from the type's own point $E_y$, is a tied head with a bias that depends on the row's length: $-\tfrac{1}{2}\lVert h_L - E_y \rVert^{2} = h_L \cdot E_y - \tfrac{1}{2}\lVert E_y \rVert^{2} - \tfrac{1}{2}\lVert h_L \rVert^{2}$, and the last term is the same for every $y$. So it falls under the first result. A closed form has to supply two sets of vectors, one per role.

## 1.4 What the models already take from counts

Two quantities of every Gen 3 model come from the unigram counts of the training pool, in closed form:

- **The mass.** A token's mass is a fixed function of its type's training surprisal $-\log p(x)$, with two trained scalars (`compute_mass` in [`parf/model_parf.py`](../../../notebooks/conservative_arch/parf/model_parf.py), `mass_mode = 'logfreq'`).
- **The output bias at initialisation.** $b_y$ starts at $\log p(y)$ and is trained from there (`init_output_bias_from_logfreq`, same file).

Both are the unigram order of the corpus statistics. The construction below is the next order: the counts of pairs.

## 1.5 The bigram model as a zero-layer model

**Counts.** Let $n_{xy}$ be the number of positions of the training pool at which a token of type $x$ is followed by a token of type $y$. Let $n_x = \sum_y n_{xy}$, and let $T_x$ be the number of distinct types seen after $x$.

**Data.** The counts are taken over the first 990,000,000 tokens of a file of 1,000,000,000 OpenWebText training tokens, 989,999,999 pairs. They hold 42,745,778 distinct pairs, of which 22,717,046 occur once. The last 10,000,000 tokens of the file are held out for the choices of §2.2 of [part 2](02_Expectations.md).

**The file and the runs' pool.** The Gen 3 arms draw their training windows from a pool that is the first 2,000,000,000 tokens of one stream of OpenWebText documents, and are validated on the 2,000,000 tokens after it ([`debug/rebuild_owt_pool.py`](../../../notebooks/conservative_arch/scaleup/debug/rebuild_owt_pool.py)). The file counted here was written earlier by the same procedure with a smaller target, so it should be the first half of that pool; this was not checked token for token. No validation token is counted either way: a pair of the validation set is absent from the counts as often as a pair of the held-out slice (2.88% against 2.85%). Only counts enter this note and its files, no text. Code: `stage_count` in [`debug/analytic_tables.py`](../../../notebooks/conservative_arch/scaleup/debug/analytic_tables.py).

**The smoothed bigram model.** Raw relative frequencies give probability zero to every unseen pair. The model used here mixes them with the unigram prior:

$$p(y \mid x) = \frac{n_{xy} + \kappa_x p(y)}{n_x + \kappa_x}.$$

The weight $\kappa_x$ of the prior is taken proportional to $T_x$: a type followed by many distinct types is likely to be followed by yet another one. With $\kappa_x = T_x$ this is Witten–Bell smoothing, which has no fitted number. The factor of proportionality and a constant $\kappa$ were compared on the held-out tokens ([part 3](03_The_Zero_Layer_Model.md), §3.1).

**The identity.** Define, on the seen pairs,

$$S_{xy} = \log\left(1 + \frac{n_{xy}}{\kappa_x p(y)}\right),$$

and $S_{xy} = 0$ on the unseen ones. Then

$$p(y \mid x) = \frac{\kappa_x}{n_x + \kappa_x} p(y) e^{S_{xy}},$$

and the first factor does not depend on $y$. A factor common to every $y$ cancels in a softmax, so

$$p(y \mid x) = \mathrm{softmax}_y\left(\log p(y) + S_{xy}\right)$$

exactly. The smoothed bigram model is therefore a zero-layer model whose bias is the log unigram prior, the bias the Gen 3 models already start from, and whose logit matrix is $S$. The matrix is sparse (42.7 million non-zero entries of 2.5 billion) and non-negative. For a pair seen many times, $S_{xy}$ is the pointwise mutual information $\log\left(n_{xy} / (n_x p(y))\right)$ plus $\log(n_x / \kappa_x)$, a number that depends on $x$ alone and cancels: $S$ is a smoothed mutual-information matrix with an exact meaning as logits. The script checks the identity on three rows to $10^{-12}$ (`stage_svd`).

## 1.6 The spectral tables

A model of width $r$ cannot hold $S$, whose rank is up to $V$. It can hold a factorisation.

**The problem.** Find input rows $e_x$ and output rows $w_y$ of $r$ numbers each, with offsets $c_x$ and $g_y$, that minimise

$$\sum_{x, y} a_x q_y \left( S_{xy} - c_x - g_y - e_x \cdot w_y \right)^{2}$$

for positive weights $a_x$ and $q_y$, each summing to one. The offset $c_x$ is common to every $y$ and cancels in the softmax. The offset $g_y$ joins the bias. The zero-layer model is then

$$\text{logit of } y \text{ after } x = \log p(y) + g_y + e_x \cdot w_y.$$

**The solution.** For weights of this product form the minimiser is known in closed form.

1. Take the weighted means: $r_x = \sum_y q_y S_{xy}$, $g_y = \sum_x a_x S_{xy}$ and $m = \sum_x a_x r_x$.
2. Centre both ways: $\tilde{S}\_{xy} = S_{xy} - r_x - g_y + m$.
3. Take the singular value decomposition of the weighted centred matrix, $D_a^{1/2} \tilde{S} D_q^{1/2} = U \Sigma V^{\top}$, with $D_a$ and $D_q$ the diagonal matrices of the weights.
4. Keep the $r$ largest singular values and undo the weighting: $e_x = a_x^{-1/2} U_x \Sigma_r^{1/2}$ and $w_y = q_y^{-1/2} V_y \Sigma_r^{1/2}$.

Step 3 is the best approximation of rank $r$ in the weighted sum of squares (Eckart–Young). The rows $e_x$ are the **spectral input rows**, the rows $w_y$ the **spectral output rows**, and together they are the **spectral tables**. They differ from each other by construction, since $S$ is not symmetric: the input row of a type summarises what follows it, the output row what precedes it.

**The weights.** They decide which pairs the factorisation fits well. Three are computed, $a_x = p_{\mathrm{in}}(x)^{\alpha}$ and $q_y = p(y)^{\alpha}$ after normalisation, with $p_{\mathrm{in}}(x)$ the share of the counted pairs whose first token is $x$:

- $\alpha = 0$, **uniform weights**: every pair of types counts the same, the customary choice for mutual-information matrices. Most pairs involve rare types, whose entries are the noisiest.
- $\alpha = 1$, **frequency weights**: the choice the loss suggests. Changing the logits of row $x$ by $\varepsilon_{xy}$ raises the expected loss, to second order, by $\tfrac{1}{2} \sum_x p_{\mathrm{in}}(x) \mathrm{Var}\_{y}\left(\varepsilon_{xy}\right)$, with the variance taken over $y$ drawn from $p(y \mid x)$. Replacing that conditional by the unigram prior gives exactly the weighted sum of squares above with $a = p_{\mathrm{in}}$ and $q = p$.
- $\alpha = 1/2$, in between.

**How it is computed.** The matrix of step 3 is a sparse matrix plus three rank-one terms, so its products with a block of vectors cost one sparse product each. The leading 832 singular triplets come from randomised subspace iteration with four power iterations (Halko, Martinsson and Tropp, 2011), with a fixed seed. The script reports, for singular vectors 1, 48, 192, 384 and 768, the residual $\lVert M v_i - \sigma_i u_i \rVert / \sigma_i$. Code: `stage_svd`, `spectral`.

**What is closed form and what is not.** Counting, smoothing, centring and the decomposition involve no gradient step and no fitted number except the choice of weighting. The factorisation is the best one for a weighted sum of squares on the logits, not for the loss itself: a zero-layer model of the same width trained on the loss would do at least as well. That model was not trained here, so how far the closed form is from the best zero-layer model of width 384 is not known.

## 1.7 What an arm would train

Any invertible $r \times r$ matrix $A$ gives the same zero-layer model from $e_x A$ and $w_y A^{-\top}$, so the spectral tables are defined up to such a map, and a model built on them would have to be free to choose it. An arm with frozen spectral tables would therefore set

$$E = E^{(0)} A, \qquad W = W^{(0)} B,$$

with $E^{(0)}$ and $W^{(0)}$ the frozen spectral tables and $A$, $B$ trained: $2 \times 384^{2} = 294{,}912$ numbers in place of 38,597,376. A vector added to every row of a table would add nothing. On the input side the model already adds one, the trained position vector. On the output side it shifts all the logits of a position by the same amount, which the softmax removes. The tables would still be stored, as fixed buffers; the saving is in trained parameters, not in the size of a checkpoint. No such arm has been trained. The readings in the next parts ask what can be learned about it from the models that exist.
