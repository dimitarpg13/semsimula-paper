# 3. The Design: Match, Carry, Act

**What this part is.** A template that answers the problem of part 2, §2.6, written out: the codes it reads from the host (§3.2), the match of order 2 (§3.3), the carrier (§3.4), the action of order 1 (§3.5), and how the same template would look as terms of a conservative host (§3.6). §3.7 lists what the design requires of the host. None of it has been built, fitted or run; every statement about its behaviour is a property of the construction or a first-order estimate, marked as such.

## Contents

- [3.1 The template at a glance](#31-the-template-at-a-glance)
- [3.2 The codes read from the host](#32-the-codes-read-from-the-host)
- [3.3 The match, of order 2](#33-the-match-of-order-2)
- [3.4 The carrier](#34-the-carrier)
- [3.5 The action, of order 1](#35-the-action-of-order-1)
- [3.6 The same template in a conservative host](#36-the-same-template-in-a-conservative-host)
- [3.7 What the design requires](#37-what-the-design-requires)

## 3.1 The template at a glance

```mermaid
flowchart LR
    C1["State at the end of the slot-1 clause<br>content code z1"]
    C2["State at the end of the slot-2 clause<br>content code z2"]
    C0["State at the end of the second sentence<br>content code z0, polarity score p"]
    M["Match, order 2<br>M = overlap with slot 1 minus overlap with slot 2<br>gate g and target polarity"]
    K["Carrier<br>from Therefore to the decision position"]
    A["Action, order 1<br>push the polarity at the decision position<br>size g, sign from the target"]
    C1 --> M
    C2 --> M
    C0 --> M
    M --> K
    K --> A
```

**Figure 3.1 (diagram).** The three parts. The codes are read from single states of the frozen host; the match combines three of them into a term of order 2; the carrier moves its result; the action is one push at one token.

As one map, with $\ell_{m}$ the layer the codes are read at and $\ell_{a}$ the layer the action acts at:

$$
x \mapsto \left( z_{1}, z_{2}, z_{0}, p \right) \mapsto \left( g, \hat{\pi} \right) \mapsto \delta_{t^{\ast}} = \alpha g \hat{\pi} u \text{ at layer } \ell_{a}.
$$

## 3.2 The codes read from the host

All three are read from states of the frozen host at one layer $\ell_{m}$, each from one state, and all are fitted on development premises only.

**The content code.** For a clause occurrence ending at token $t$:

$$
z(h) = \frac{B^{\top} (h - \bar{h})}{\lVert B^{\top} (h - \bar{h}) \rVert}, \qquad h = h_t^{\ell_{m}},
$$

with $\bar{h}$ the mean state over ordinary-text tokens at that layer and $B \in \mathbb{R}^{d \times k}$ a projection.
- **What $B$ is fitted to.** Every occurrence of every development clause, in slot 1, in slot 2 and in the second sentence, affirmed and denied, over all wordings. Each clause is one class, and both polarities of a clause are in the same class.
- **How.** $B$ holds the $k$ leading eigenvectors of $\Sigma_{w}^{-1} \Sigma_{b}$, where $\Sigma_{b}$ is the scatter of the class means and $\Sigma_{w}$ the scatter within the classes (a linear discriminant with clauses as classes, after the reduction to 64 principal components the reader uses).
- **Why.** It makes occurrences of one clause close and different clauses far, relative to the spread within a clause, which is what $\varepsilon$ of Proposition 2 asks. Putting both polarities in one class makes the code ignore the polarity, so "not $Q$" in the second sentence matches $Q$ in slot 2. Because the test clauses are fresh, $B$ has to learn a subspace that tells clauses apart in general, not the 60 development clauses; that is checked on test clauses (§3.7, R1).
- **Which token.** The clause's last token. The mean over the clause's tokens is the alternative if the last token carries too little of the clause.

**The polarity score.** $p(h) = \langle w_{\sigma}, h_{t_0}^{\ell_{m}} \rangle + b_{\sigma}$ at the end of the second sentence, fitted by logistic regression of the second sentence's polarity on development premises. It is of order 1; the readers separate the disjunctive pairs, which differ only in this polarity, at 0.90 to 1.00 (part 2, §2.5).

**The slots and the frame.** Which first-sentence clause is in slot 1, and whether the frame is conditional, are read in a first version from the generator, which knows each token's role (`debug/template_depth_test.py`). This is an oracle on segmentation and is declared as one (§3.7, R2). A deployed template would read them from the connective's state, a one-body read-out.

## 3.3 The match, of order 2

**The match score.** As in Proposition 2,

$$
M(x) = \langle z_{0}, z_{1} \rangle - \langle z_{0}, z_{2} \rangle ,
$$

positive when the second sentence repeats slot 1, negative when it repeats slot 2.

**The gate and the target polarity.** With the logistic function $\mathrm{lg}(u) = 1/(1 + e^{-u})$ and two fitted sharpness constants $\beta_{c}$, $\beta_{d}$:

$$
g(x) = \begin{cases} \mathrm{lg}\left( \beta_{c} M(x) p(x) \right) & \text{conditional,} \cr \mathrm{lg}\left( -\beta_{d} p(x) \right) & \text{disjunctive,} \end{cases} \qquad \hat{\pi}(x) = \begin{cases} \mathrm{sign}(p(x)) & \text{conditional,} \cr +1 & \text{disjunctive.} \end{cases}
$$

In the conditional frame the gate opens when the sign of $M$ and the sign of $p$ agree: slot 1 affirmed (MP) or slot 2 denied (MT). It stays shut on AC (slot 2 affirmed) and DA (slot 1 denied). In the disjunctive frame it opens on a denied second sentence. With exact codes this is $v(x)$ and $\pi(x)$ of §1.2.

**The match as a pooling over earlier tokens.** The same score can be written without spans, as a pool over the clause-final tokens $s$ before $t_0$:

$$
M(x) \approx \sum_{s \lt t_0} a(t_0, s) r_s, \qquad a(t_0, s) = \mathrm{softmax}_{s} \left( \beta \langle z(h_{t_0}), z(h_s) \rangle \right),
$$

with the value $r_s = +1$ at a slot-1 clause and $-1$ at a slot-2 clause. The weight $a$ falls on the earlier clause whose code matches the second sentence's, and the score reads that clause's slot. This is a content-addressed pooling: the weight depends on what both tokens contain. It has the shape of the content logit of the context channels (part 1, §1.4; [Context_Mixing_Mechanisms_in_the_Conservative_Framework.md](../../Context_Mixing_Mechanisms_in_the_Conservative_Framework.md#n-cm-content-xi), §8.3), with the slot read-out as its value. In GPT-2 an attention head could compute it. In SR2-NP-L8 a context channel has the same form, with the pooled states as its values, so the slot would have to be in the state of the clause the channel picks. Neither host has a head or channel trained to this score.

**Where the match fires.** At "Therefore", $\tau$, the first token after the premise. Its inputs are at $t_1$, $t_2$ and $t_0$, all before $\tau$, so the match is causal.

## 3.4 The carrier

The action needs $g$ and $\hat{\pi}$ at $t^{\ast}$, $\Delta$ = 3 to 5 tokens after $\tau$. Four carriers, in order of how much they ask of the host:

1. **An external register.** The template keeps $(g, \hat{\pi})$ outside the model and hands them to the action at $t^{\ast}$. It is exact and needs nothing of the host. It isolates the match and the action, which is why a first test would use it.
2. **A context channel, by distance.** The template adds a vector $g \hat{\pi} v$ to the state pooled at $\tau$. At $t^{\ast}$ channel $j$ holds it with the weight $w_j(t^{\ast}, \tau)$. With the distance logit alone and over a long context this is $(1 - \alpha_j) \alpha_j^{\Delta}$, and over all decays at most

$$
\max_{\alpha} (1 - \alpha) \alpha^{\Delta} = \frac{1}{\Delta + 1} \left( \frac{\Delta}{\Delta + 1} \right)^{\Delta} ,
$$

   reached at $\alpha = \Delta / (\Delta + 1)$. For $\Delta$ = 3, 4 and 5 that is 0.11, 0.08 and 0.07: the carried vector arrives as under a tenth of the channel, among everything else the channel holds.
3. **A context channel, by content.** The content logit lifts that weight. If the carrying token's content logit exceeds every other token's by $b$, a weight $p$ set by distance becomes $e^{b} p / (e^{b} p + 1 - p)$: from $p = 0.11$, an advantage of 2.1 gives one half and 4.3 gives 0.9. SR2-NP-L8's channels have the content logit. Whether a trained query at $t^{\ast}$ singles out the token that holds the carried vector is a property of the trained maps, read from the channels' weights (part 4, reading A4); a template trained into the host could train the maps to do it.
4. **The particle store.** The match creates a particle at $\tau$ that holds $(g, \hat{\pi})$, and the action reads it at $t^{\ast}$. This is job 3 of [Deploying_Semantic_Templates.md](../Deploying_Semantic_Templates.md) (§0.1), creating state, and the host note's reading of a conditional miss ("a template that fires at "Therefore" and leaves something that $t^{\ast}$ can read, which is the particle store's job", [Template_Hosts_Time_Flow_and_Energy.md](../Template_Hosts_Time_Flow_and_Energy.md), §7.5).

![The weight a context channel puts on a token delta positions back, by distance alone and with a content-logit advantage](../../figures/match_carry_act/mca_carrier.png)

**Figure 3.2 (analytic).** The weight $(1 - \alpha)\alpha^{\Delta}$ of a token $\Delta$ positions back in a normalised exponential average over a long context, which is a channel with the distance logit alone, for SR2-NP-L8's five trained decays, and its largest value over all decays (black). The band marks the premises' distance from "Therefore" to the decision position. Dashed: that largest value when the content logit gives the token an advantage of 2 or 4 over every other token.

## 3.5 The action, of order 1

**The direction.** At the decision position and layer $\ell_{a}$, the gradient of the polarity logit difference (§1.6), averaged over the valid development premises and normalised:

$$
u = \frac{\bar{\gamma}}{\lVert \bar{\gamma} \rVert}, \qquad \bar{\gamma} = \frac{1}{N} \sum_{x} \nabla_{h} y(x), \qquad h = h_{t^{\ast}}^{\ell_{a}} .
$$

- **Data.** The valid development premises of all four forms, each with its own $a$ and $\bar{a}$; the gradient is taken through the frozen layers above $\ell_{a}$.
- **Why the gradient.** It is the direction that changes $y$ fastest per unit of state, fitted to the effect of a push, not to how the margin varies between clauses. WV-b's margin direction was fitted to that variation and turned out to encode which clause is being concluded ([decision_well_analysis/02](../decision_well_analysis/02_The_Margin_Direction_Is_a_Clause_Direction.md)).
- **Why one direction for all clauses.** $\bar{a}$ is " not" or " does" for every clause, while $a$ is the clause's own predicate. A direction shared by all clauses mostly moves the negation's logit. How shared it is is measured by $\kappa_u$, the mean cosine between the per-premise gradients and $u$ (§3.7, R4).

**The push.** A displacement of the state at $t^{\ast}$ entering layer $\ell_{a}$, applied at that token only:

$$
h_{t^{\ast}}^{\ell_{a}} \leftarrow h_{t^{\ast}}^{\ell_{a}} + \alpha g(x) \hat{\pi}(x) u ,
$$

with the strength $\alpha$ the one scalar fitted on development premises. It is a uniform push in direction (the same $u$ for every premise) and gated in size: it has the form of WV-b's tilt, multiplied by the gate.

**First-order effect (an estimate, not a measurement).** With the lever $\lambda(x) = \langle \nabla_{h} y(x), u \rangle$ and $m \approx \pi y$,

$$
\Delta m(x) \approx \alpha g(x) \hat{\pi}(x) \pi(x) \lambda(x).
$$

On a valid premise where the gate fires and $\hat{\pi} = \pi$, the effect is $\alpha \lambda(x) \gt 0$. On a twin where it stays shut, it is zero. On a twin where it fires by mistake it is about $+\alpha \lambda$ too. The twin is read on its valid form's conclusion, and $\hat{\pi}$ read from the twin's own second sentence has that conclusion's polarity: AC states $Q$ affirmed and is read on "$Q$"; DA states "not $P$" and is read on "not $P$". So, with $\bar{\lambda}$ the mean lever,

$$
W_F \approx \alpha \bar{\lambda} \mathrm{TPR}, \qquad S_F \approx \alpha \bar{\lambda} \left( \mathrm{TPR} - \mathrm{FPR} \right) = \alpha \bar{\lambda} J .
$$

Selectivity is the gate's $J$ times the effect of one firing, which is why Figure 2.3 measures gates by $J$.

**Cost (an estimate).** On ordinary text the action fires only where the gate does. If the cost adds up over the tokens pushed, the gated push costs about the false-fire rate $f$ times what the same push at every token would cost. WV-b's tilt, applied at every token, cost 11.2% at its operating strength on MT; at $f = 1\%$ the estimate is about 0.1%. Whether the cost adds up that way is part of what a test would read.

## 3.6 The same template in a conservative host

The design above works on a frozen host from outside: the match is the template's own computation, the carrier a register, the action a displacement. In a conservative host each part would have a native form. None is built.

- **Action as a term of the potential.** A gated tilt in layer $\ell_{a}$'s potential, $U_t(h) = -\alpha c_t \langle u, h \rangle$, where $c_t$ is the carried value $g \hat{\pi}$ at $t^{\ast}$ and zero elsewhere. Its force $\alpha c_t u$ enters the layer's equations of motion like any force of that layer. A one-dimensional well along $u$ would also do, with depth $D g_t$ and centre $y_{0} \hat{\pi}_{t}$ along $u$. Its depth and centre would then be functions of the carried context, as the trained bank's wells' centres and weights are functions of the context channels.
- **Carrier as a channel or a particle.** A context channel whose query at $t^{\ast}$ picks the token that holds the carried value (§3.4, item 3), or a particle in the store (item 4).
- **Match as a two-body term.** The content-addressed pooling of §3.3, with the slot read-out as its value, or a pair force whose kernel couples clause codes. In both the weight that a pair of tokens gets depends on what both contain. SR2-NP-L8's channels have that form, with the states as values; the SR2 and SR2-mix arms add a pair force.

These are the parts a template trained into a conservative host would need. They also say which arms could host it natively: any with an order-2 term over tokens, which every arm with content-addressed channels has, SR2-NP-L8 among them.

## 3.7 What the design requires

Each requirement names the reading that would check it; part 4, §4.5 lists the readings. None is called.

- **R1. A content code that matches fresh clauses.** On test clauses, the overlap of two occurrences of one clause (any slots, any polarity) exceeds that of two different clauses, by enough that $M$ has the right sign: the twin AUROC of $M$ on MP against AC and on MT against DA, read with the codes of the frozen host.
- **R2. The slots.** Known from the generator in a first version (declared oracle); a read-out from the connective's state in a deployed one, including the wording "Q if P", where slot 2 comes first.
- **R3. A polarity score at the second sentence.** Its AUROC, affirmed against denied, on test premises.
- **R4. A lever at the decision position.** The mean lever $\bar{\lambda} \gt 0$ with a shared direction ($\kappa_u$ well above zero) in some layer $\ell_{a}$, so that one $u$ moves $y$ for fresh clauses.
- **R5. A carrier.** Exact for the external register; for a context channel, under a tenth of the channel by distance alone, more as far as the trained content logit singles out the carrying token (§3.4).
- **R6. A low false-fire rate on ordinary text.** The match's inputs exist only where a first sentence with two clauses and a second sentence are present; the false-fire rate is read on the ordinary-text windows with the segmentation applied to them.
