# 5. Route 2: Dominant Wells

**What this file is.** The second physics route: a token sits in the basin of only a few wells, and the Gaussian weights of the others are exponentially small, so their curvature can be left to the explicit kick and only the strongest wells' block needs a decomposition. The idea, the algorithm, what the CPU reading measured, and the verdict. Status 2026-12-04: **works from layer 1 on**; layer 0 does not localise and keeps the full solve. With that, the 4 strongest wells reproduce the trained model (perplexity −0.001%, logits within $4 \times 10^{-3}$).

## 5.1 The idea

Well $k$'s weight at the token state $h$ is Gaussian in the distance,

$$
g_k = w_k \exp\left(-\tfrac{1}{2} q_k\right),
$$

with $q_k$ the squared distance of $h$ from the well's centre in the well's own precision ([file 3, §3.2](03_The_Mode_Solve_in_the_Layer_Step.md)). In 384 dimensions these distances are large and spread out, so a token is weighed mostly by the few wells whose basin holds it. The Gram matrix inherits the structure. In blocks of the factor's columns,

$$
M = G^{\top} G, \qquad M_{jk} = \sqrt{g_j g_k} B_j^{\top} B_k \in \mathbb{R}^{r \times r},
$$

every block that involves a weak well, on the diagonal or off it, is scaled by that well's small $\sqrt{g}$. The eigenvalues of $M$, the stiffnesses, are then those of the strong wells' block up to corrections of the size of the weak wells' weights, and the weak wells' modes are soft. Solving only the strong block and leaving the rest to the explicit kick is exact in the limit and stable as long as the rest stays under the kick's wall, $\omega \Delta t = 2$.

## 5.2 The algorithm

For each token, at each layer from layer 1 on:

1. Rank the wells by their share of the curvature, the sum of the squared entries of their columns of $G$, which is $g_k$ times the squared Frobenius norm of $B_k$ (one reduction over $G$, then `torch.argsort`, or `torch.topk`).
2. Gather the columns of the $m$ strongest wells into $G_S$, of $4m$ columns.
3. Decompose the $4m \times 4m$ Gram matrix of $G_S$ exactly as now (`_gram_eigh`), and pad the modes with zero columns to the usual width, so that the shapes are fixed.
4. The modes go into the exact flow; the kick subtracts their projection of the low-rank force, as it does now for the 16 retained modes, so the weak wells' force stays in the kick.

Layer 0 keeps the full solve. In the reading this is `domNx0` (the exact solve at the first layer, the $N$ strongest wells after it); `domN` applies the route at every layer.

**What it saves.** A Jacobi decomposition costs about the cube of the matrix side, so the block costs $(4m / 32)^{3}$ of the full one: an eighth with 4 wells, 5% with 3. It keeps the rest of the solve's machinery: the float64 cast and product (on fewer columns), the host synchronisations, the oscillator series. In the budget of [file 2](02_Where_the_Training_Step_Goes.md) that is about 100 to 130 ms per micro-batch of the SVD's 80 to 240 ms, a step about **1.1 to 1.15 times** faster in the estimate.

## 5.3 What was measured

Full tables in [file 7, §7.3](07_The_CPU_Reading.md) (reading 2). In short:

- **Weight.** The strongest well holds a median 46% of the curvature at layer 0, 53 to 63% at layers 1 to 6 and 83% at layer 7; the two strongest hold 59%, 80 to 90% and 98%.
- **What the rest leaves to the kick.** From layer 1 on, after the 3 strongest wells the largest remaining $\omega \Delta t$ is at most 1.09 at the 99th percentile and never above the wall; after 4 wells it is at most 0.07. At layer 0 the curvature is spread: after 4 wells, 10.8% of the tokens still leave more than 2 to the kick.
- **The strong block's own stiffnesses.** From layer 1 on, the 4 strongest wells' eigenvalues match the exact 16 largest to within 0.002 of the largest at the 99th percentile; the 3 strongest' match the exact 12 largest to within 0.25 (median at most 0.023). At layer 0, even 4 wells miss by 0.42.

**End to end**, against the trained solve on the 16 windows (perplexity 50.20):

| variant | perplexity change | largest change of one window | largest logit difference, relative |
| --- | ---: | ---: | ---: |
| dom1, all layers | +39.6% | 41.6% | 0.81 |
| dom2, all layers | +21.1% | 24.0% | 0.65 |
| dom3, all layers | +12.5% | 15.1% | 0.52 |
| dom4, all layers | +6.72% | 10.1% | 0.33 |
| dom1x0, layer 0 exact | +0.593% | 1.49% | 0.40 |
| dom2x0, layer 0 exact | +0.063% | 0.47% | 0.14 |
| dom3x0, layer 0 exact | +0.020% | 0.19% | 0.13 |
| dom4x0, layer 0 exact | −0.001% | 0.006% | 0.004 |
| k8, the exact 8 stiffest modes, for comparison | +0.004% | 0.19% | 0.023 |
| k4, the exact 4 stiffest modes | +0.173% | 0.50% | 0.10 |

![The strongest wells' share of the curvature, and the stiffness they leave to the kick](../../figures/eigensolves_optimization/eo_dominant_wells.png)

## 5.4 Reading

- **The bank is local from layer 1 on.** At most four of the eight wells carry curvature for any token after the first layer: with the 4 strongest solved, what remains is negligible, and the block's stiffnesses are the exact ones. The 16 modes the solve keeps now are, in effect, the 4 strongest wells' 16 modes, which is why `dom4x0` reproduces the trained model to $4 \times 10^{-3}$ in the logits.
- **Layer 0 is not local**, and it is the stiffest layer (median largest $\omega \Delta t$ 3.15, two modes per token above the wall). The token arrives from the embedding where several wells overlap with comparable weight. Applied there, the route hands modes above the wall to the explicit kick, and the `domN` rows show the result. Keeping the exact solve at layer 0 removes the whole failure.
- **Three wells are nearly enough, one is not.** `dom3x0` changes the perplexity by 0.02%, within the noise of any training run, though single tokens move (logits by up to 0.13 of their largest value); `dom1x0` costs 0.6%.
- **Route 2 is the conservative option.** It keeps the scheme, the 16-mode split and the friction, and changes the model least (`dom4x0` is the trained model to the precision that matters). It also saves least, since it keeps the float64 work, the synchronisations and the oscillator series that route 3 removes.

**A lead beyond the solve.** The well generator, the largest item of the step (30%, [file 2](02_Where_the_Training_Step_Goes.md)), computes all 8 wells' centres, precisions and factors for every token at every layer, and from layer 1 on at most 4 of them matter for the curvature. Whether they matter as little for the force and the logits, and whether the strong wells can be picked before their parameters are generated (the weights $w_k$ come from a map to 8 numbers, but $g_k$ also needs the distance), is not measured here.

**Verdict.** Works, with the exact solve at layer 0 and the 4 (or 3) strongest wells after it. A new arm in the strict sense (its tag would have to say so), but the closest to the trained models; route 3 saves more.
