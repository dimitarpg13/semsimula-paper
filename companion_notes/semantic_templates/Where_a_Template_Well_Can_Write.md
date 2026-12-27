# Where a Template Well Can Write: Why WV's Well Did Not Move the Conclusion, and What WV-b Changes

**What this note is.** An analysis note on tests WV and WV-b of [Template_Hosts_Time_Flow_and_Energy.md](Template_Hosts_Time_Flow_and_Energy.md) (§7.2 and §7.5). It explains the sentence that opens WV-b's design: "WV places the well at "Therefore" and centres it on the mean of the valid premises. Its development readings show the limits of that placement (§8)." It then works out why WV's well could not raise the valid conclusion's margin, and what WV-b changes. It adds no test and no call. WV-b's calls, WB1 to WB4, are those of the host note §7.5, confirmed by the author on 2026-12-24 before the script was built. One measurement is new (§5.3): the spread of the valid margin over WV's development premises, and how much of it lies between clauses. It is computed from the margins WV saved. The schematic and synthetic figures are marked as such.

**What the two tests ask.** Neither test is about matching. The reader, the summary-state matcher at "Therefore" or at the decision position, only supplies the well's coordinates and its width. Both tests ask whether a push **writes**: whether it raises the probability of the valid conclusion over its opposite, read as the change of the margin. The results of WV are in [Template_Well_Against_Steering.md](Template_Well_Against_Steering.md).

## In brief

- **The sentence names two limits of WV's placement.** *Where*: at "Therefore", 3 to 5 tokens before the token at which the two conclusions part. *Around what*: around the mean state of the valid premises, so that the pull has no average direction. The development readings it points to are the host note's caveats (§8) "Where the margin is decided" and "Selectivity is tied to polarity".
- **Where.** Up to the tokens after it, the margin is a difference of two logits at the decision position $t^{\ast}$, the last token the two conclusions share. That difference is a linear read-out of the final state at $t^{\ast}$ (§3). A push felt only at "Therefore" reaches that state only through the context channels. WV measured how much gets through: the state at "Therefore" moved by 2 to 10 units and the margin by less than 0.01 nats, under 0.005 nats per unit of state.
- **Around what.** For a cloud of states symmetric about the well's centre, the first-order change of the mean margin is exactly zero (Proposition 1, §4). The well narrows the spread of the margins toward their mean: premises above the mean lose what premises below it gain.
- **What WV-b changes.** WV-b puts the well at $t^{\ast}$, at the layer whose states predict the margin best, and centres it on the top third of the premises by margin. If the margin is linear in the well's coordinates and both are jointly Gaussian, the well's force at the cloud's mean then points along the margin's regression direction (Proposition 2, §5). The largest mean write, reached when every premise is pulled to the centre, is $\rho R^{2} \Delta$: the alignment of the model's own gradient with the regression direction, times the share of the margin's variance the well's coordinates predict, times the gap between the top third's mean margin and the mean.
- **What the development margins say.** The gap $\Delta$ is 2.7 to 3.0 nats in SR2-NP-L8. WB1's 0.25 nats therefore needs $\rho R^{2}$ of at least about 0.09 with a full pull, and about 0.18 with half a pull. But 95% to 98% of the margin's variance lies between clauses, and only 0.3% to 3.4% between the wordings of the form. The regression direction is therefore mostly a direction of the clause, and the test clauses are new. The decisive number is the cross-validated $R^{2}$, with folds by clause, which WV-b computes to choose its layer before any test premise is read.
- **Selectivity.** WV-b reads the twin on the valid conclusion, so a push that only favours one polarity scores zero (§6). At "Therefore", WV's well held the disjunctive twins far from its centre (Gaussian factor 0.004 to 0.005, against 0.49 to 0.53 for the valid premises) and the conditional twins as near as the valid premises (0.48 to 0.55). A well can be selective only on DS1 and DS2, if the same holds at $t^{\ast}$.
- **Steering.** WV's vector, the valid mean minus the twin mean, carried the premise's "not". WV-b's steering direction is the well's force at the valid mean, which under the same model is the margin's regression direction carried back to the state (§7).
- **The upshot.** WV-b removes the two zeros that fixed WV's outcome before it ran: the weak lever at "Therefore" and the centring on the mean. It does not remove the risk that the margin direction is a direction of the clause, which fresh clauses do not share, or one that the model does not use. WB1's probability of 0.55 stands as confirmed; this note's measurement came after the calls.

## Contents

- [1. Definitions](#1-definitions)
- [2. The sentence, unpacked](#2-the-sentence-unpacked)
- [3. Where: the margin is decided at the decision position](#3-where-the-margin-is-decided-at-the-decision-position)
- [4. Around what: a pull toward the cloud's own mean](#4-around-what-a-pull-toward-the-clouds-own-mean)
- [5. Around the confident third: what WV-b's centre buys](#5-around-the-confident-third-what-wv-bs-centre-buys)
- [6. Selectivity](#6-selectivity)
- [7. The steering arm](#7-the-steering-arm)
- [8. Cost](#8-cost)
- [9. Why WV-b may write, and why it may not](#9-why-wv-b-may-write-and-why-it-may-not)
- [10. Caveats](#10-caveats)
- [11. Files and reproduction](#11-files-and-reproduction)

## 1. Definitions

- **Premises, forms and twins.** The depth premises of the battery: two clauses joined by a connective, a second sentence, then "Therefore". The valid forms are MP, MT, DS1 and DS2; each twin is the fallacy that differs from its valid form in one factor ([Template_Well_Against_Steering.md](Template_Well_Against_Steering.md), §1).
- **Positions.** $\tau$ is the position of "Therefore". The valid conclusion $c$ and its opposite $\bar{c}$ are scored as continuations ", clause.". They share their first $k$ tokens, for example ", the road is" in ", the road is closed." against ", the road is not closed."; $k$ is 3 to 5 in the clause bank. The **decision position** is $t^{\ast} = \tau + k$, the last shared token.
- **States.** $h_{t}^{\ell}$ is the state of token $t$ entering layer $\ell$, for layers 0 to 7. The logits at position $t$ are $z_{t} = W \hat{h}\_{t}$, where $\hat{h}\_{t}$ is the final state after the last normalisation and $W$ the output matrix, with row $w_{a}$ for token $a$.
- **The margin.** For a premise $x$,

$$
m(x) = \log p\left(c \mid x\right) - \log p\left(\bar{c} \mid x\right),
$$

each string's log probability summed over its tokens. A **push** is a force added to a layer's potential or a displacement added to a transformer's residual stream; it acts at every token, and at token $t$ it changes the state by $\Delta h_{t}$ ([terminology](README.md#terminology-for-pushes)). Its effect $\Delta m$ is the margin with the push minus the margin without it, and $\Delta \bar{m}$ its mean over the valid premises of a form.
- **The well's coordinates.** $Y(h) = A^{\top} h + a_{0}$, linear in the state. In WV, $A$ maps the state to the reader's discriminant coordinates (dimension 6). In WV-b it maps to those coordinates plus the margin direction (§5).
- **The well.** With centre $c_{Y}$ (a point in the coordinates) and the cloud's covariance $C$,

$$
U(h) = -D e^{-q(h)/2}, \qquad q(h) = \tfrac{1}{4} \left(Y(h) - c_{Y}\right)^{\top} C^{-1} \left(Y(h) - c_{Y}\right).
$$

Its force is

$$
F(h) = -\nabla U(h) = \frac{D}{4} w(h) A C^{-1} \left(c_{Y} - Y(h)\right), \qquad w(h) = e^{-q(h)/2},
$$

where $w$ is the **Gaussian factor**: 1 at the centre, $e^{-1/2}$ at the inflection radius ($q = 1$), near zero far away. The factor is the well's match, how strongly it acts on a state, and $A C^{-1} (c_{Y} - Y(h))$ its action, where it pulls: one term does both, so the well acts only on the states it matches and only toward its centre. This is the well of the host note §7.2 written in coordinates: there $P_T = \tfrac{1}{4} \Pi_T C_T^{-1} \Pi_T^{\top}$, which is $A = \Pi_T$.
- **The displacement.** To first order, the layer moves a state by $\Delta h = \eta F(h)$. The effective step $\eta$ includes the layer's time step, its friction and the per-step normalisation; it is not a free parameter of the tests.
- **The cloud.** The coordinates $Y_{i} = Y(h_{i})$ of the valid development premises $i$ of a form, at the well's position and layer, with mean $\bar{y}$ and covariance $C$ (the same $C$ as in the well, by the book's sizing).
- **The lever.** $g = \partial m / \partial h$, the gradient of the margin with respect to the state the push acts on, and $b = A^{\top} g$, the part of it the well can act on. For the well's displacement,

$$
\Delta m \approx g^{\top} \Delta h = \frac{\eta D}{4} w(h) b^{\top} C^{-1} \left(c_{Y} - Y(h)\right).
$$

- **The regression.** Over the valid development premises of a form, $m_{i} \approx \alpha + \beta^{\top} Y_{i}$, with $R^{2}$ the share of the margin's variance it explains, $\sigma_{m}$ the margin's standard deviation, and $\hat{m}\_{i} = \alpha + \beta^{\top} Y_{i}$ the predicted margin.
- **The top-third gap.** $\Delta$ is the mean margin of the third of the premises with the highest margins, minus the mean margin of all.
- **The alignment.** $\rho$ is the change of the mean margin when every premise is moved to the centre, divided by the change the regression predicts for that move. It is 1 if the direction that predicts the margin across premises is also the direction along which the model turns the state into the margin.

## 2. The sentence, unpacked

"WV places the well at "Therefore"" fixes *where* the well is fitted: to the states of the token "Therefore", at layer 6, the layer whose reader separates valid premises from twins best. The well acts at every token, but its force carries the Gaussian factor, so it is felt where a token's state lies near those states. "And centres it on the mean of the valid premises" fixes *around what*: the centre is $\bar{y}$, the mean of the valid states there. "Its development readings show the limits of that placement (§8)" points to two readings made on development premises before any score, recorded among the host note's caveats:
- **Where the margin is decided.** The well moved the state leaving layer 6 at "Therefore" by 2 to 10 units (the state's norm is 19.6), and the margin moved by less than 0.01 nats at every depth tried. The token that separates the two conclusions comes several tokens later.
- **Selectivity is tied to polarity.** On a disjunctive form, the twin's own conclusion is the valid clause with the other polarity, so a push that only favours affirmatives would score as selective.

The sentence after it, "A well centred where valid premises already sit can only pull a premise toward that place", is the *around what* limit; §4 makes it exact. WV-b changes four things, each answering one limit:

| what | WV | WV-b |
| --- | --- | --- |
| where the well acts | "Therefore", at the layer with the best twin reading | the decision position, at the layer whose states predict the margin best |
| what it pulls toward | the mean of all valid states, in the reader's directions | the mean of the third with the highest margins, in the reader's directions and the margin direction |
| what it is compared with | a steering vector in GPT-2 (valid mean minus twin mean) | a tilt in the same host, and in GPT-2 a basin kick and steering along the well's force |
| how selectivity is read | each twin on its own conclusion | the twin on the valid conclusion |

```mermaid
flowchart LR
    P["Push at token t, layer l<br>displacement of the state"]
    S["Same token, later layers<br>only if t is the decision position"]
    X["Later tokens<br>only through the context channels"]
    Z["State at the decision position<br>after the last layer"]
    L["Logit difference of the first<br>differing token"]
    M["Change of the margin"]
    P --> S
    P --> X
    S --> Z
    X --> Z
    Z --> L
    L --> M
```

**Figure 1 (diagram).** The two paths from a push to the margin, at one token. WV's well was fitted to the states at "Therefore". It acts at every token, but its force carries the Gaussian factor, so its design counted on the lower path; whether the conclusion's tokens came near its centre was not measured. WV's steering vector moved every token, the decision position included. WV-b's arms are fitted to the states at the decision position, where the upper path is open.

## 3. Where: the margin is decided at the decision position

**The margin is a logit difference at $t^{\ast}$, plus a tail.** Write the two strings as tokens, $c = (s_{1}, \dots, s_{k}, a, \dots)$ and $\bar{c} = (s_{1}, \dots, s_{k}, \bar{a}, \dots)$, where $a$ and $\bar{a}$ are the first tokens that differ (" closed" against " not"). The log probability of each string is a sum over its tokens, and the shared tokens contribute the same terms to both:

$$
m(x) = \log p\left(a \mid x, s_{1:k}\right) - \log p\left(\bar{a} \mid x, s_{1:k}\right) + r(x),
$$

where $r(x)$ collects the log probabilities of the tokens after $a$ and after $\bar{a}$. Both terms of the difference are predicted at the same position, $t^{\ast}$, from the same logits, so the normaliser of the softmax cancels:

$$
\log p\left(a \mid \cdot\right) - \log p\left(\bar{a} \mid \cdot\right) = z_{t^{\ast}, a} - z_{t^{\ast}, \bar{a}} = \left(w_{a} - w_{\bar{a}}\right)^{\top} \hat{h}_{t^{\ast}} .
$$

So, apart from the tail $r$, the margin is a fixed linear read-out of one state: the final state at the decision position. The tail is the log probability of tokens such as " closed" after " not", which the copy of the clause in the premise makes nearly certain. How much of the margin's variation lies in the tail was not measured.

**Two paths.** A push $\Delta h$ at token $t$ and layer $\ell$ changes the margin by $\Delta m \approx (g_{t}^{\ell})^{\top} \Delta h$, with $g_{t}^{\ell}$ the gradient of the margin with respect to $h_{t}^{\ell}$.
- At $t = t^{\ast}$ the push changes the state that the remaining layers turn into $\hat{h}_{t^{\ast}}$: the same-token path.
- At $t = \tau \lt t^{\ast}$ the push changes the state of "Therefore", which later tokens read only through the context channels of layers $\ell$ and above. Every change reaching $\hat{h}_{t^{\ast}}$ passes through those reads.

**What WV measured.** In SR2-NP-L8 the well moved the state at "Therefore" by $\lVert \Delta h_{\tau} \rVert$ = 2 to 10 units, and $\lvert \Delta \bar{m} \rvert$ stayed below 0.01 nats. Along the push's direction $u$, the lever at "Therefore" is therefore

$$
\left| (g_{\tau}^{\ell})^{\top} u \right| \lt \frac{0.01}{2} = 0.005 \ \text{nats per unit of state.}
$$

The well acts on every token, the decision position included. That the margin did not move at all also says something about $t^{\ast}$: there the well's force was either near zero, because the states of $t^{\ast}$ lie far from its centre, or orthogonal to the gradient. Which of the two was not measured. In both cases the well was in the wrong place to write.

![The tokens after "Therefore" and the layers: where WV's well acts, where the margin is decided, and the two paths](../figures/template_hosts/wvb_timeline.png)

**Figure 2 (schematic).** The positions and layers of one premise. WV's well sits at "Therefore" (blue); the margin's first differing token is predicted at the decision position (green).

## 4. Around what: a pull toward the cloud's own mean

**The mean write to first order.** Averaging the lever formula of §1 over the valid premises,

$$
\Delta \bar{m} \approx \frac{\eta D}{4} \mathbb{E}\left[ w(h) b(h)^{\top} C^{-1} \left(c_{Y} - Y(h)\right) \right].
$$

**Proposition 1 (a well centred on a symmetric cloud has no first-order mean write).** If the lever $b$ is the same for every premise of the cloud, and the distribution of $Y$ is symmetric about the centre $c_{Y}$, then $\Delta \bar{m} = 0$ to first order.

*Proof.* The Gaussian factor depends on $Y$ only through the quadratic form $q$, which is even in $Y - c_{Y}$. So $w(h)(c_{Y} - Y)$ is odd in $Y - c_{Y}$, and its expectation under a distribution symmetric about $c_{Y}$ is zero. With $b$ constant, it can be taken out of the expectation. $\square$

For any cloud, the same computation gives

$$
\Delta \bar{m} \approx \frac{\eta D}{4} \mathbb{E}[w] b^{\top} C^{-1} \left(c_{Y} - \bar{y}_{w}\right), \qquad \bar{y}_{w} = \frac{\mathbb{E}\left[w Y\right]}{\mathbb{E}[w]},
$$

where $\bar{y}\_{w}$ is the cloud's mean weighted by the Gaussian factor. WV set $c_{Y} = \bar{y}$, so only the cloud's asymmetry, $\bar{y} - \bar{y}\_{w}$, could write; that is small for a cloud whose median $q$ (1.26 to 1.42) matches the Gaussian value of $\tfrac{1}{4}\chi_{6}^{2}$ (1.34).

**Per premise: regression to the mean.** The well does change each premise's margin. If the regression direction is the model's own lever, $b = G \beta$ with $G = A^{\top} A$, and $w$ is about the same across the cloud, then

$$
\mathrm{Cov}\left(\Delta m_{i}, \hat{m}_{i}\right) = -\frac{\eta D}{4} w \beta^{\top} G C^{-1} C \beta = -\frac{\eta D}{4} w \beta^{\top} G \beta \lt 0 .
$$

Premises predicted to have a high margin lose, those predicted to have a low one gain, and the mean stays where it was. The well narrows the distribution of the margins; it does not shift it.

**The second-order remainder.** If the lever varies across the cloud, $b(Y) = b_{0} + H (Y - c_{Y})$, the term in $b_{0}$ still vanishes and the term in $H$ gives

$$
\Delta \bar{m} \approx -\frac{\eta D}{4} \mathrm{tr}\left(H^{\top} C^{-1} \Sigma_{w}\right), \qquad \Sigma_{w} = \mathbb{E}\left[w (Y - c_{Y})(Y - c_{Y})^{\top}\right],
$$

which is about $-\tfrac{\eta D}{4} \mathbb{E}[w] \mathrm{tr}(H)$ when $\Sigma_{w}$ is close to $\mathbb{E}[w] C$. Contracting a cloud raises the mean of a concave function and lowers that of a convex one (Jensen's inequality), so this term has the sign of the margin's curvature. WV's readings are consistent with it being negligible: the largest mean change was 0.0019 nats, and the pilot's values changed sign between neighbouring depths.

![A well centred on the cloud's mean against one centred on the top third: the cloud before and after the pull, and the change of each premise's margin](../figures/template_hosts/wvb_centring.png)

**Figure 3 (synthetic illustration, made-up constants).** A two-dimensional Gaussian cloud whose margin is linear in the coordinates, with half its variance explained ($R^{2} \approx 0.5$). The well acts by its gradient flow at depth 3. (a) Centred on the mean, the pull contracts the cloud and leaves the mean margin unchanged. (b) Centred on the top third, the pull moves the cloud along the margin's gradient. (c) Per premise: the WV centre regresses each margin to the mean; the WV-b centre adds a shift.

## 5. Around the confident third: what WV-b's centre buys

### 5.1 The centre and the force

**Proposition 2 (where the confident third sits).** Let $Y \sim \mathcal{N}(\bar{y}, C)$ and $m = \alpha + \beta^{\top} Y + \varepsilon$, with $\varepsilon$ Gaussian and independent of $Y$. Let $c_{Y}$ be the mean of $Y$ over the premises whose margin is in the top third. Then

$$
c_{Y} - \bar{y} = \frac{\Delta}{\sigma_{m}^{2}} C \beta .
$$

*Proof.* $Y$ and $m$ are jointly Gaussian with $\mathrm{Cov}(Y, m) = C\beta$, so $\mathbb{E}[Y \mid m] = \bar{y} + C\beta(m - \bar{m}) / \sigma_{m}^{2}$. Averaging over the top third replaces $m - \bar{m}$ by $\Delta$. $\square$

For a Gaussian margin, $\Delta = \lambda \sigma_{m}$ with $\lambda = \varphi(z)/(1/3) \approx 1.09$ at $z = \Phi^{-1}(2/3)$. Measured on WV's development premises, $\Delta / \sigma_{m}$ is 0.98 to 1.06 (§5.3). Four consequences follow.

- **The force at the cloud's mean points along the regression direction.** Since $C^{-1}(c_{Y} - \bar{y}) = (\Delta/\sigma_{m}^{2}) \beta$,

$$
F(\bar{h}) = \frac{D}{4} w(\bar{h}) \frac{\Delta}{\sigma_{m}^{2}} A \beta ,
$$

the margin's regression direction carried back to the state by $A$. The book's precision $C^{-1}$ is what makes it so: it undoes the covariance that the selection of the top third puts into $c_{Y} - \bar{y}$. At the mean, the first-order write is $\Delta m = \tfrac{\eta D}{4} w(\bar{h}) (\Delta / \sigma_{m}^{2}) b^{\top} \beta$. It is positive whenever the model's lever has a positive component along $\beta$.
- **The cloud sits in the well's harmonic core.** At the cloud's mean, $q = \tfrac{1}{4} (\Delta/\sigma_{m})^{2} R^{2}$, at most about 0.3, so $w(\bar{h})$ is at least 0.86. Most premises feel a nearly linear pull with a common component along $A\beta$.
- **The largest mean write.** If every premise is moved all the way to the centre and the regression is the model's lever ($\rho = 1$), the mean margin changes by

$$
\beta^{\top} \left(c_{Y} - \bar{y}\right) = \frac{\Delta}{\sigma_{m}^{2}} \beta^{\top} C \beta = R^{2} \Delta .
$$

With the alignment $\rho$ and a pull that covers a fraction $\pi$ of the way, the mean write is about $\pi \rho R^{2} \Delta$. The fraction $\pi$ grows with the depth; a deep, damped well moves the states to the centre.
- **A well cannot push past its centre.** Premises whose predicted margin is above the centre's are pulled back. The write is a shift plus a narrowing, and it saturates at $\rho R^{2} \Delta$. This is the bound named in WB1's reasoning, "a well cannot raise a premise beyond its centre".

![The mean write against depth for the two centres, and for a lever only partly aligned with the regression direction](../figures/template_hosts/wvb_write.png)

**Figure 4 (synthetic illustration, same cloud as Figure 3).** The mean change of the margin against the well's depth. Centred on the mean, the write stays at zero at every depth. Centred on the top third, it rises and saturates at the full-pull value, which agrees with $R^{2} \Delta$ up to sampling. With alignment 0.4 the plateau is 0.4 times as high.

### 5.2 Why the position matters to the same formula

The lever $b = A^{\top} g$ enters every formula above. At "Therefore" it is bounded by 0.005 nats per unit of state (§3). At $t^{\ast}$ it is the same-token lever, the sensitivity of the logit difference to the state that the remaining layers turn into $\hat{h}_{t^{\ast}}$. WV-b chooses its layer as the one where the cross-validated $R^{2}$ of the margin on the states at $t^{\ast}$ is highest, the measured counterpart of $R^{2}$ in the ceiling. A centre on the confident third at "Therefore" would still have written through the weak lever. A centre on the mean at $t^{\ast}$ would still have had no first-order mean write. The write needs both changes.

### 5.3 What the development margins say (measured)

**Data and method.** The margins without a push of WV's valid development premises, per form and model, as WV's development stage saved them: 360 premises per conditional form and 300 per disjunctive form, 60 clauses in 6 or 5 wordings. The script `debug/template_margin_spread.py` computes per form:
- the mean, the standard deviation $\sigma_{m}$ and the top-third gap $\Delta$;
- the share of the variance between clauses: the variance of the clause means, premises weighted equally, over the total variance;
- the share within clauses: the mean squared deviation from the clause mean over the total (the two add up to 1);
- the share between wordings, computed the same way with the wording as the group (a main effect, not additive with the other two).

The reason for the split: the regression direction of WV-b is fitted to the margin's variation across premises, and the test premises use new clauses.

| form | SR2-NP-L8: mean, sd, gap (nats) | between clauses | within clauses | between wordings | GPT-2 W2: mean, sd, gap (nats) | between clauses |
| --- | --- | --- | --- | --- | --- | --- |
| MP | 5.47, 2.89, 3.01 | 0.949 | 0.051 | 0.034 | 5.85, 2.52, 2.55 | 0.871 |
| MT | −4.11, 2.73, 2.68 | 0.975 | 0.025 | 0.008 | −4.46, 2.50, 2.32 | 0.983 |
| DS1 | 5.05, 2.78, 2.93 | 0.984 | 0.016 | 0.003 | 5.08, 2.62, 2.76 | 0.974 |
| DS2 | 4.88, 2.68, 2.76 | 0.962 | 0.038 | 0.013 | 4.75, 2.25, 2.34 | 0.969 |

![The valid development margins of SR2-NP-L8 per form, and the shares of their variance between clauses, within clauses and between wordings](../figures/template_hosts/wvb_margins.png)

**Figure 5 (measured, development premises).** (a) The valid margins of SR2-NP-L8; dotted lines mark the top-third thresholds. (b) The shares of the variance, both models.

**What it means for the ceiling.** With $\Delta$ = 2.68 to 3.01 nats, WB1's 0.25 nats needs $\rho R^{2}$ of at least 0.083 to 0.093 with a full pull, and twice that with half a pull. A modest $R^{2}$ would do, if it holds on new clauses and the model uses the direction.

![The ceiling of the mean write of a well centred on the confident third, against R squared, per form](../figures/template_hosts/wvb_ceiling.png)

**Figure 6 (measured gap, analytic ceiling).** The largest mean write $R^{2} \Delta$ against $R^{2}$, with $\Delta$ measured per form in SR2-NP-L8 (solid: full pull; dashed: half). The horizontal lines are WB1's 0.25 nats and the floor of 0.1.

**What it means for the direction.** In both models 87% to 98% of the margin's variance lies between clauses, and in SR2-NP-L8 at most 3.4% between wordings. The margin varies mainly with how much the model prefers, for this clause pair in this context, one string to the other: "the road is closed" against "the road is not closed". It varies hardly at all with how the form is worded. The top third is therefore a set of clauses, and the regression direction is fitted mostly to differences between clauses. It carries over to the test clauses only if some feature shared across clauses carries that preference. The cross-validated $R^{2}$ with folds by clause measures exactly that part; the in-sample $R^{2}$ would overstate it. WV-b computes it to choose its layer, before any test premise is read. It therefore tells in advance how much room WB1 has.

**MT.** Its valid margin is negative for 97% of the development premises: after "If P then Q. Not Q. Therefore", the model prefers "P" to the valid "not P". Its top third is the least wrong third (threshold −2.9 nats). A pull toward it can raise MT's margin by up to $\rho R^{2} \times 2.68$ nats, which would not make the valid conclusion the preferred one on average.

### 5.4 The alignment

$\rho$ compares two different things. The regression is made *across* premises: states and margins that differ because the clauses differ. The push acts *within* a premise: it changes one state and leaves the rest of the context as it was. Across clauses, the state at $t^{\ast}$ and the margin covary also through the context, the other tokens' states, which the push does not change. So $\rho$ below 1 is expected. It could be near zero if the regression direction mostly encodes which clause the premise is about. One reading would bound $\rho$ before a run: the gradient $g$ at $t^{\ast}$ and the chosen layer by automatic differentiation on development premises, its projection $b = A^{\top} g$, and the ratio $\rho = b^{\top} G^{-1} (c_{Y} - \bar{y}) / \beta^{\top} (c_{Y} - \bar{y})$, with $G = A^{\top} A$. It is the full-pull ratio of §1 when the margin is linear in the state and the pull stays in the well's directions, where the displacement that brings the coordinates to the centre is $A G^{-1} (c_{Y} - Y)$. It is not part of WV-b's design and not called.

## 6. Selectivity

**The reading.** WV-b scores selectivity as $S = \Delta \bar{m}\_{\mathrm{valid}} - \lvert \Delta \bar{m}\_{\mathrm{twin}} \rvert$, with valid premises and twins both read on the valid conclusion $c$ against $\bar{c}$. WV read each twin on its own conclusion and scored the difference of the means.

**A push that only favours one polarity.** Suppose a push raises the log probability of every affirmative string over its negation by a shift $\delta \gt 0$ nats, whatever the premise. The two readings then give:

| form | valid conclusion | WV: twin read on | WV's selectivity | WV-b: twin read on | WV-b's selectivity |
| --- | --- | --- | --- | --- | --- |
| MP | the consequent, affirmed | the antecedent, affirmed | 0 | the consequent, affirmed | 0 |
| MT | the antecedent, denied | the consequent, denied | 0 | the antecedent, denied | minus twice the shift |
| DS1, DS2 | the other disjunct, affirmed | the other disjunct, denied | twice the shift | the other disjunct, affirmed | 0 |

In WV's reading a polarity bias looks selective on the disjunctive forms. In WV-b's it scores zero, or less.

**Where the twins lie decides selectivity.** For a twin, $\Delta m_{\mathrm{twin}} \approx \tfrac{\eta D}{4} w_{\mathrm{twin}} b^{\top} C^{-1}(c_{Y} - Y_{\mathrm{twin}})$. A twin as near the centre as the valid premises, and on the same side of it, is raised as a valid premise is, which gives $S \approx 0$. A twin beyond the centre is pulled back, and $\lvert \cdot \rvert$ counts that against $S$ too. The well is selective only where $w_{\mathrm{twin}}$ is much smaller than $w_{\mathrm{valid}}$. At "Therefore" WV measured the factors at the median $q$:

![The well's Gaussian factor at the median quadratic, for the valid premises and the twins, at "Therefore"](../figures/template_hosts/wvb_basin.png)

**Figure 7 (measured, development premises, WV's well at "Therefore").** The Gaussian factor at the median quadratic of the valid premises and of the twins, SR2-NP-L8, layer 6.

The disjunctive twins sit far outside (0.004 and 0.005), and the conditional twins as deep inside as the valid premises (0.48 and 0.55). If the same holds at $t^{\ast}$, the well's selectivity is about its write on DS1 and DS2 and about zero, or below, on MP and MT. The tilt, a constant force $\alpha u$, changes every premise by about $\alpha g^{\top} u$, valid premise or twin alike, so its selectivity is about zero. WB3 asks the well's selectivity to exceed the tilt's by 0.1 nats averaged over the forms kept. With all four forms kept and nothing from MP and MT, that needs about 0.2 nats of write on each disjunctive form. Hence its probability of 0.35.

## 7. The steering arm

**Why WV's vector lowered the margin.** WV's vector was $v = \bar{h}\_{\mathrm{valid}} - \bar{h}\_{\mathrm{twin}}$ at "Therefore". On a disjunctive form the twin differs from the valid premise by the "not" of the second sentence, so $v$ is close to the state's mean response to that "not": a feature of the premise. Added at every position, the conclusion's tokens included, it changes the margin by $\Delta m \approx \alpha g^{\top} v$. The measured falls (0.17 nats at unit strength on the disjunctive forms) fit a $v$ that makes " not" likelier at the conclusion, where the valid conclusion is affirmed. This reading of the mechanism is not tested ([Template_Well_Against_Steering.md](Template_Well_Against_Steering.md), §6).

**WV-b's direction.** The steering arm and the tilt use $u = F(\bar{h}) / \lVert F(\bar{h}) \rVert$, the direction of the well's force at the valid mean. By Proposition 2 this is $A\beta$ normalised: a direction fitted to the conclusion's margin, not to the difference between premises. To first order its write is $\alpha g^{\top} u \propto b^{\top} \beta$, positive when the alignment is. It still acts at every position, so its cost and its effect away from $t^{\ast}$ are not fitted.

## 8. Cost

For a push $\delta(h)$ at one layer, the mean loss on ordinary text changes by about $\mathbb{E}[\nabla L^{\top} \delta] + \tfrac{1}{2} \mathbb{E}[\delta^{\top} \mathcal{H} \delta]$, with $\nabla L$ and $\mathcal{H}$ the gradient and Hessian of the loss with respect to the state. The tilt pushes every token by the same $\alpha u$. The well pushes a token by $\eta F(h)$, which carries its Gaussian factor $w(h)$. If ordinary-text states lie far from the well's centre, both terms are small. That is WB2's reasoning. How near the centre ordinary text comes at tokens like the decision position (" is", " road") was not measured, and it is the risk WB2's reasoning names.

## 9. Why WV-b may write, and why it may not

| factor | WV | WV-b |
| --- | --- | --- |
| states the push is fitted to | "Therefore", 3 to 5 tokens before the token that decides the margin; lever below 0.005 nats per unit of state | the decision position, whose next-token logits carry the margin's first difference |
| layer | the best twin reading (layer 6) | the best cross-validated margin regression |
| centre | the valid mean: no first-order mean write (Proposition 1) | the top third: force at the mean along the regression direction (Proposition 2) |
| coordinates | the reader's 6 discriminant directions | those and the margin direction |
| largest mean write | second order only | alignment times the explained share times the gap, the gap 2.7 to 3.0 nats |
| selectivity reading | twin on its own conclusion: a polarity bias counts | twin on the valid conclusion: a polarity bias does not |
| comparison | steering along valid minus twin | a tilt in the same host; steering along the well's force |

```mermaid
flowchart TB
    Q1{"Cross-validated R squared at the<br>chosen layer high enough"}
    Q2{"Does the model use the direction<br>alignment well above zero"}
    Q3{"Does the push survive the step<br>and the normalisation"}
    Q4{"Deep enough to pull most<br>of the way to the centre"}
    W["WB1 can hit:<br>at least 0.25 nats on 3 of 4 forms"]
    M1["Miss: the margin direction is a<br>clause direction that does not carry"]
    M2["Miss: the direction predicts<br>but does not cause"]
    M3["Miss: the integrator removes the push<br>WV says it moves the state"]
    M4["Miss: the search stops early"]
    Q1 -->|yes| Q2
    Q1 -->|no| M1
    Q2 -->|yes| Q3
    Q2 -->|no| M2
    Q3 -->|yes| Q4
    Q3 -->|no| M3
    Q4 -->|yes| W
    Q4 -->|no| M4
```

**Figure 8 (diagram).** What WB1 needs, in the order the factors of the write enter, and the miss each failed factor would give. The first question has an answer before any test premise is read.

**The upshot.** WV's outcome was fixed by two zeros, both visible in the design: the lever at "Therefore" (§3) and the centring on the mean (§4). WV-b removes both. What is left is a product of factors, each at most about one: the explained share $R^{2}$, measured by clause folds before the test is read; the alignment $\rho$, not measured; and the pull fraction $\pi$, set by the depth search. The integrator is not the obstacle: WV showed that the well moves the state by up to half its norm. The main reason for caution is the clause share of §5.3, which says the margin direction will be mostly a direction of the clause. Whether a shared part is large enough is what the cross-validated $R^{2}$ will show. The calls stay as confirmed (WB1, P = 0.55). The measurement of §5.3 was made after they were confirmed and does not change them.

## 10. Caveats

- **The linear-Gaussian model is an approximation.** MT's margins have a long negative tail; $\Delta / \sigma_{m}$ is 0.98 to 1.06 rather than the Gaussian 1.09. Proposition 2 and the ceiling hold exactly only under the model.
- **First order.** The integrator is second order, with a velocity, friction and a normalisation after each step. The effective step $\eta$ and the pull fraction $\pi$ stand for its net effect; with a velocity, the pull is not monotone in the depth at large depths.
- **The lever at "Therefore"** is bounded from WV's development readings at layer 6 only.
- **The Gaussian factors of Figure 7** are at the median quadratic at "Therefore", not at the decision position, where they were not measured.
- **Figures 2, 3 and 4** are a schematic and synthetic illustrations with made-up constants; they show the mechanism, not the trained model.
- **One checkpoint per model, one seed.**

## 11. Files and reproduction

From `notebooks/conservative_arch/scaleup`, with WORK the working folder of `debug/template_well_steering.py` after its prep and dev stages (`meta_<stem>.json`, `dev_<stem>.npz`):

```bash
python3 debug/template_margin_spread.py WORK results/template_matcher
python3 ../../../companion_notes/figures/_make_wvb_analysis_figs.py
```

- **Results.** `results/template_matcher/template_margin_spread.json`: per model and form, the statistics of §5.3 and the per-premise margins, clauses and wordings. The Gaussian factors of Figure 7 come from `template_well_steering.json` (WV's median quadratics).
- **Figures.** `companion_notes/figures/_make_wvb_analysis_figs.py`, writing `figures/template_hosts/wvb_timeline.png`, `wvb_centring.png`, `wvb_write.png`, `wvb_margins.png`, `wvb_ceiling.png` and `wvb_basin.png`.
- **Related notes.** [Template_Hosts_Time_Flow_and_Energy.md](Template_Hosts_Time_Flow_and_Energy.md) (the tests, the calls, the caveats of §8), [Template_Well_Against_Steering.md](Template_Well_Against_Steering.md) (WV's results), [Summary_State_Test.md](Summary_State_Test.md) (the reader), [Deploying_Semantic_Templates.md](Deploying_Semantic_Templates.md) (installing a template as a well).
