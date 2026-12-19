# Fisher Information, the Fisher–Rao Line Element, and Identifiability in the Single-Particle Hilbert Space

**Supplementary material for §1.2 of the single-particle note, prepared for merging**

Companion to [The Single-Particle Hilbert Space in the Semantic Simulation Framework](Single_Particle_Hilbert_Space_in_Semantic_Simulation.md) and to [Overlap Distance in the Semantic Simulation Framework](Overlap_Distance_in_Semantic_Simulation.md). Notation follows those notes: semantic space $\Sigma = (\mathbb{R}^L, d_\Sigma)$, the Gaussian well with shape parameter $\kappa$ and inflection radius $x^{\ast} = 1/(\kappa\sqrt2)$, and the modes $\phi_v = \sqrt{p_v}$ with $p_v = \mathcal{N}(\mu_v, \sigma^2 I)$ and $\sigma = x^{\ast}/2 = 1/(2\sqrt2\kappa)$.

Equation numbers such as (1.2b) refer to the single-particle note. Numbers prefixed OD, such as (OD 6.3), refer to the overlap-distance note. New equations are numbered (F.1), (F.2), and so on.

**Symbols used here, chosen to avoid clashes with the main note.** A generic parameter vector is $\vartheta$, so that $\theta_{ab}$ keeps its meaning as the angle of (1.2c). The Fisher information matrix is $\mathcal{I}$ and the identity matrix is $\mathbf{1}\_L$. A generic covariance matrix is $C$, so that $\Sigma$ keeps its meaning as semantic space; the overlap-distance note writes $\Sigma_v$ for the covariance of type $v$, which is $C_v$ here.

---

## Contents

0. [Purpose and merge map](#0-purpose-and-merge-map)
1. [Proposed edits to Section 1.2](#1-proposed-edits-to-section-12)
2. [Foundations: definitions](#2-foundations-definitions)
3. [Structural properties](#3-structural-properties)
4. [Foundational theorems](#4-foundational-theorems)
5. [Reference values](#5-reference-values)
6. [Curvature and radius](#6-curvature-and-radius)
7. [Identifiability and the rank of the Fisher matrix](#7-identifiability-and-the-rank-of-the-fisher-matrix)
8. [Fisher information of the Gaussian modes](#8-fisher-information-of-the-gaussian-modes)
9. [Scope: the mode family is not the language model](#9-scope-the-mode-family-is-not-the-language-model)
10. [Additions to the Section 8 dictionary](#10-additions-to-the-section-8-dictionary)
11. [Numerical checks](#11-numerical-checks)
12. [References](#12-references)

---

## 0. Purpose and merge map

Section 1.2 of the single-particle note uses the Fisher–Rao line element in its third bullet and in (1.2b), and calls the induced distance canonical. This supplement collects everything needed to state those claims precisely: the definition and foundational theorems of Fisher information, the identifiability question behind a nonsingular Fisher matrix, and the Fisher geometry of the framework's Gaussian modes, with worked numbers on the toy vocabulary of §2.

Several results here already appear in the overlap-distance note (§6.2–§6.4 and §7.2–§7.4). Where they do, this supplement cites them and adds only the Fisher-information reading.

| Part of this supplement | Suggested destination in the single-particle note |
|---|---|
| §1.1, explicit line element (F.1)–(F.2) | §1.2, directly after (1.2b) |
| §1.2, three lengths and the replacement sentence | §1.2, the paragraph after (1.2c) |
| §1.3, notation clashes | global edit |
| §2–§6, foundations, theorems, curvature | new appendix, "Fisher information" |
| §7, identifiability | same appendix, or a subsection of §2.3 |
| §8.2–§8.4, modes and toy example | §1.2 and §2.3 (the conditioning paragraph) |
| §8.5–§8.8, free widths, anisotropy, banks | §1.3, after "In the trained models" |
| §8.9, Poisson occupations | §7.2 |
| §8.10, least informative location family | §1.3, after (1.4b) |
| §8.11, two kinds of linear independence | §2.3, "Dimension and conditioning" |
| §9, scope | §1.3, closing paragraph |
| §10, dictionary rows | §8 |

---

## 1. Proposed edits to Section 1.2

### 1.1 Make the line element explicit

The third bullet of §1.2 refers to "the Fisher–Rao line element", and (1.2b) uses it implicitly, but the note never displays it. For a smooth family $p_\vartheta$ the line element is

$$
ds_{\mathrm{FR}}^2 = d\vartheta^\top \mathcal{I}(\vartheta) d\vartheta, \qquad \mathcal{I}_{ij}(\vartheta) = \mathbb{E}_{\vartheta}\big[\partial_i \log p_\vartheta \partial_j \log p_\vartheta\big], \qquad (F.1)
$$

so (1.2b) is the statement $\lVert d\phi\rVert^2 = \tfrac14 ds_{\mathrm{FR}}^2$. For the modes of (1.3) the parameter is the centroid, $\vartheta = \mu \in \mathbb{R}^L$, and the Fisher information is the constant matrix $\sigma^{-2}\mathbf{1}\_L$, so

$$
ds_{\mathrm{FR}}^2 = \frac{\lVert d\mu\rVert^2}{\sigma^2} = 8\kappa^2\lVert d\mu\rVert^2 = \frac{4\lVert d\mu\rVert^2}{(x^{\ast})^2}. \qquad (F.2)
$$

One unit of Fisher–Rao length is one width $\sigma$, half an inflection radius. A quarter of (F.2) is the overlap pullback metric $\delta_{ij}/(x^{\ast})^2$ of (OD 6.3), which is how the overlap-distance note reaches the same result.

Suggested insertion after (1.2b): "Written out, the Fisher–Rao line element is (F.1); for the modes of (1.3) it is the flat metric (F.2), and (1.2b) says $\lVert d\phi\rVert^2 = \tfrac14 ds_{\mathrm{FR}}^2$."

### 1.2 Three lengths and two meanings of "arc"

Between two modes $\phi_a$ and $\phi_b$ there are three natural lengths, and the two companion notes use the word "arc" for different ones.

1. **The chord** in $L^2(\Sigma)$, the overlap distance of (1.2a): $d_{\mathrm{ov}} = \lVert\phi_a - \phi_b\rVert = 2\sin(\theta_{ab}/2)$.
2. **The great-circle angle** $\theta_{ab}$ of (1.2c), the shortest path on the unit sphere of $L^2(\Sigma)$. The single-particle note calls this the arc.
3. **The path length within the mode family**, the length of the curve $t \mapsto \phi_{\mu(t)}$ along the straight segment of centroids: $\ell_{\mathrm{ov}} = d_\Sigma/x^{\ast}$ by (OD 6.4). The overlap-distance note calls this the arc (§6.3 there).

Because the chord is the shortest path in $L^2$ and the great circle the shortest path on the sphere,

$$
d_{\mathrm{ov}} \le \theta_{ab} \le \ell_{\mathrm{ov}}. \qquad (F.3)
$$

The Fisher–Rao metric is four times the round metric on root densities, so its lengths are twice the round ones. There are therefore two Fisher–Rao distances:

- the **ambient** Fisher–Rao distance $2\theta_{ab} = 2\arccos \mathrm{BC}(p_a, p_b)$, the geodesic distance on the space of all densities, bounded by $\pi$;
- the **intrinsic** Fisher–Rao distance $2\ell_{\mathrm{ov}} = d_\Sigma/\sigma = 2\sqrt2\kappa d_\Sigma$, obtained by integrating (F.2) along a path of modes, unbounded.

The statement in (1.2c) that "the Fisher–Rao distance is the arc, exactly $2\theta_{ab}$" is correct for the first. A reader who integrates the line element (1.2b) obtains the second. The two agree to leading order, since $\arccos(e^{-\kappa^2 d^2}) = \sqrt2\kappa d + O(d^3)$, and separate as the modes move apart. The ambient geodesic leaves the Gaussian family: it is the great-circle interpolation

$$
\phi_t = \frac{\sin((1-t)\theta_{ab})\phi_a + \sin(t\theta_{ab})\phi_b}{\sin\theta_{ab}}, \qquad 0 \le t \le 1, \qquad (F.4)
$$

whose square is a non-Gaussian density for $0 \lt t \lt 1$, with the cross term of (1.6). This is the extrinsic curling of the mode family that (OD 6.5) describes.

At the separations used in the two notes, with distance in inflection radii and $\sigma = x^{\ast}/2$:

| separation d / x* | overlap BC | chord | ambient FR, 2θ | intrinsic FR, d / σ |
|---|---|---|---|---|
| 0.25 | 0.969 | 0.248 | 0.497 | 0.5 |
| 0.6 (Figure 2, right) | 0.835 | 0.574 | 1.164 | 1.2 |
| 1 | 0.607 | 0.887 | 1.838 | 2 |
| 2 | 0.135 | 1.315 | 2.870 | 4 |
| 4 (Figure 2, left) | 0.0003 | 1.414 | 3.141 | 8 |

Suggested replacement for the end of the paragraph after (1.2c):

> Here "Fisher–Rao distance" means the geodesic distance on the space of all densities, where the shortest path between two modes leaves the Gaussian family. Integrating the line element (1.2b) along a path of modes gives instead $\lVert a-b\rVert/\sigma = 2\sqrt2\kappa\lVert a-b\rVert$, twice the path length $\ell_{\mathrm{ov}}$ of the overlap-distance note (§6.3 there). The two agree to leading order but the second grows without bound, because the mode family is not a great circle of the sphere.

### 1.3 Notation clashes

Three symbols carry two meanings within a few lines of the main note. None is an error, but each will confuse a reader who follows the derivations.

- $\theta$ is the parameter vector in (1.2b) and the angle $\theta_{ab}$ in (1.2c), four lines later. The book also uses bold $\boldsymbol{\theta}$ for the internal angles of an aspect, which §1.3 quotes. Since the note only ever uses the location family, (1.2b) can be written directly in $\mu$.
- $\mathcal{I}$ (Fisher information) and $I$ (the identity) meet in the sentence "the Fisher information is the identity divided by $\sigma^2$". Writing the identity as $\mathbf{1}\_L$, or stating $\mathcal{I}(\mu) = \sigma^{-2}\mathbf{1}\_L$ in words, removes the ambiguity.
- $m$ is the mass in $m\upsilon^2$ and the midpoint of $a$ and $b$ in the derivation of (1.4a).

---

## 2. Foundations: definitions

### 2.1 Setting and regularity

Let $\lbrace p_\vartheta : \vartheta \in \Theta \subseteq \mathbb{R}^k \rbrace$ be a family of densities on a sample space $\mathcal{X}$. The standard regularity conditions, assumed throughout unless a statement says otherwise, are:

- the support of $p_\vartheta$ does not depend on $\vartheta$;
- $p_\vartheta(x)$ is twice continuously differentiable in $\vartheta$, and differentiation in $\vartheta$ may be exchanged with integration in $x$;
- $\vartheta$ lies in the interior of $\Theta$.

The first condition does real work. For $\mathrm{Uniform}(0, \vartheta)$ the support moves with the parameter, the Fisher information is not well defined, the Cramér–Rao bound of §4.1 fails, and the maximum-likelihood estimator converges at rate $1/n$ instead of $1/\sqrt{n}$.

### 2.2 Score and Fisher information

The **score** is the gradient of the log-density in the parameter:

$$
s_\vartheta(x) = \nabla_\vartheta \log p_\vartheta(x). \qquad (F.5)
$$

Under regularity the score has mean zero, because the density integrates to one for every parameter value:

$$
\mathbb{E}_\vartheta[s_\vartheta] = \int \nabla_\vartheta p_\vartheta dx = \nabla_\vartheta \int p_\vartheta dx = 0. \qquad (F.6)
$$

The **Fisher information** is the covariance of the score:

$$
\mathcal{I}(\vartheta) = \mathbb{E}_\vartheta\big[s_\vartheta s_\vartheta^\top\big] = \mathrm{Cov}_\vartheta(s_\vartheta). \qquad (F.7)
$$

It is a symmetric $k \times k$ matrix and always positive semi-definite. It is positive definite exactly when the components of the score are linearly independent in $L^2(p_\vartheta)$; §7 develops what that means.

**The Hessian form.** Differentiating (F.6) once more, and using $\nabla^2 \log p = \nabla^2 p / p - s s^\top$ together with $\int \nabla^2 p dx = 0$,

$$
\mathcal{I}(\vartheta) = -\mathbb{E}_\vartheta\big[\nabla^2_\vartheta \log p_\vartheta\big]. \qquad (F.8)
$$

The Fisher information is the expected curvature of the log-likelihood: a sharply peaked likelihood means a well-determined parameter. §6 makes the word curvature precise.

**Observed information** is the sample version, evaluated at the maximum-likelihood estimate $\hat\vartheta$ of $n$ observations:

$$
J_n(\hat\vartheta) = -\sum_{i=1}^{n} \nabla^2_\vartheta \log p_\vartheta(x_i) \Big|_{\vartheta = \hat\vartheta}. \qquad (F.9)
$$

It estimates $n\mathcal{I}$. Efron and Hinkley (1978) argued that it is often the better choice for conditional inference, because it reflects the information in the sample actually observed.

### 2.3 Equivalent forms

Two further forms connect the definition to the single-particle note.

**Root-density form.** Since $\partial_i \sqrt{p} = \tfrac12 \sqrt{p} \partial_i \log p$,

$$
\mathcal{I}_{ij}(\vartheta) = 4\int \partial_i\sqrt{p_\vartheta} \partial_j\sqrt{p_\vartheta} dx = 4\langle \partial_i\phi_\vartheta, \partial_j\phi_\vartheta\rangle. \qquad (F.10)
$$

This is (1.2b): the Fisher information is four times the Gram matrix of the tangent vectors of the root-density embedding.

**Divergence form.** Expanding the Kullback–Leibler divergence to second order,

$$
\mathrm{KL}(p_\vartheta \parallel p_{\vartheta + d\vartheta}) = \tfrac12 d\vartheta^\top \mathcal{I}(\vartheta) d\vartheta + O(\lVert d\vartheta\rVert^3). \qquad (F.11)
$$

The same holds for every smooth $f$-divergence $D_f(p \parallel q) = \int q f(p/q) dx$ with $f(1) = 0$, with the constant $\tfrac12$ replaced by $\tfrac12 f''(1)$. Hellinger is the case $f(t) = \tfrac12(\sqrt{t} - 1)^2$, for which $f''(1) = \tfrac14$ and $\mathrm{He}^2 = \tfrac18 d\vartheta^\top \mathcal{I} d\vartheta$, which is (OD 6.8). Locally all reasonable divergences agree with one metric. They part ways at finite separation, where the Fisher–Rao distance, as the length of a geodesic, keeps the triangle inequality that KL lacks.

---

## 3. Structural properties

**Additivity.** For $n$ independent observations the informations add. In the identically distributed case the total is $n\mathcal{I}(\vartheta)$. Linear growth of information in the sample size is the origin of the $1/\sqrt{n}$ rate of §4.2.

**Reparametrization.** If $\vartheta = g(\zeta)$ with Jacobian $D = \partial\vartheta/\partial\zeta$, the scores are related by the chain rule, and

$$
\mathcal{I}_\zeta(\zeta) = D^\top \mathcal{I}_\vartheta(g(\zeta)) D. \qquad (F.12)
$$

This is the transformation law of a covariant 2-tensor. The Fisher information is therefore a Riemannian metric on the parameter manifold, not merely a matrix attached to a coordinate system, and that is the starting point of information geometry.

**Sufficiency.** For any statistic $T = T(X)$ the information decomposes as

$$
\mathcal{I}_X(\vartheta) = \mathcal{I}_T(\vartheta) + \mathbb{E}_\vartheta\big[\mathcal{I}_{X \mid T}(\vartheta)\big] \succeq \mathcal{I}_T(\vartheta), \qquad (F.13)
$$

with equality for all $\vartheta$ if and only if $T$ is sufficient. Processing data never increases Fisher information, and sufficient statistics are exactly those that lose none. Čencov's theorem (§4.5) turns this monotonicity into a uniqueness statement.

**Nuisance parameters.** Split the parameter into a part of interest $\alpha$ and a nuisance part $\omega$. The information about $\alpha$ that survives when $\omega$ is unknown is the Schur complement

$$
\mathcal{I}_{\alpha \mid \omega} = \mathcal{I}_{\alpha\alpha} - \mathcal{I}_{\alpha\omega}\mathcal{I}_{\omega\omega}^{-1}\mathcal{I}_{\omega\alpha} \preceq \mathcal{I}_{\alpha\alpha}. \qquad (F.14)
$$

When the off-diagonal block vanishes the parameters are orthogonal, and not knowing the nuisance parameter costs nothing to first order. The Gaussian centroid and width are orthogonal in this sense (§8.5), so the centroid of a mode is no harder to estimate when the width is unknown.

**Exponential families.** For $p_\eta(x) = h(x)\exp\big(\eta^\top T(x) - \log Z(\eta)\big)$,

$$
\mathcal{I}(\eta) = \nabla^2 \log Z(\eta) = \mathrm{Cov}_\eta(T). \qquad (F.15)
$$

In the mean parameters $\chi = \nabla \log Z(\eta)$ the information is the inverse, $\mathrm{Cov}\_\eta(T)^{-1}$. This duality is the root of the dually flat structure of Amari and Nagaoka (2000): an exponential family is flat in its natural parameters under one affine connection and flat in its mean parameters under the dual one.

---

## 4. Foundational theorems

### 4.1 The Cramér-Rao bound

Let $T$ be an unbiased estimator of a scalar function $g(\vartheta)$. Differentiating $\mathbb{E}\_\vartheta[T] = g(\vartheta)$ under the integral gives

$$
\mathrm{Cov}_\vartheta(T, s_\vartheta) = \int T \nabla_\vartheta p_\vartheta dx = \nabla g(\vartheta). \qquad (F.16)
$$

Applying the Cauchy–Schwarz inequality to $T$ and the linear combination of score components with coefficient vector $\mathcal{I}^{-1}\nabla g$ yields

$$
\mathrm{Var}_\vartheta(T) \ge \nabla g(\vartheta)^\top \mathcal{I}(\vartheta)^{-1} \nabla g(\vartheta). \qquad (F.17)
$$

For an unbiased estimator of the whole parameter vector this becomes the matrix inequality $\mathrm{Cov}\_\vartheta(\hat\vartheta) \succeq \mathcal{I}(\vartheta)^{-1}$. For a scalar parameter and an estimator with bias $b(\vartheta)$ the bound is $\mathrm{Var}\_\vartheta(T) \ge (1 + b'(\vartheta))^2 / \mathcal{I}(\vartheta)$.

**When equality holds.** Equality in Cauchy–Schwarz requires the score to be affine in $T$, $s_\vartheta = a(\vartheta)(T - g(\vartheta))$ almost surely. Integrating in $\vartheta$ shows that this happens if and only if the family is exponential with sufficient statistic $T$ and $g$ is its mean parameter. Outside exponential families no unbiased estimator attains the bound at finite $n$.

### 4.2 Asymptotic efficiency of the maximum-likelihood estimator

Under regularity, identifiability and a correctly specified model,

$$
\sqrt{n}(\hat\vartheta_n - \vartheta_0) \stackrel{d}{\longrightarrow} \mathcal{N}\big(0, \mathcal{I}(\vartheta_0)^{-1}\big). \qquad (F.18)
$$

The maximum-likelihood estimator attains the Cramér-Rao bound asymptotically, even where it cannot at finite $n$.

**Misspecification.** If the data come from a distribution $q$ outside the model, the estimator converges to the pseudo-true value $\vartheta^\dagger$ that minimizes $\mathrm{KL}(q \parallel p_\vartheta)$, and the limit covariance becomes the sandwich $H^{-1} S H^{-1}$, with

$$
H = -\mathbb{E}_q\big[\nabla^2 \log p_{\vartheta^\dagger}\big], \qquad S = \mathbb{E}_q\big[s_{\vartheta^\dagger} s_{\vartheta^\dagger}^\top\big]. \qquad (F.19)
$$

Under correct specification $H = S = \mathcal{I}$ by (F.7) and (F.8). Testing that equality is White's (1982) information-matrix test for misspecification.

### 4.3 Why the inverse Fisher information is the true limit: Hájek and Le Cam

The Cramér-Rao bound covers unbiased estimators only, and its naive asymptotic version is false: Hodges' estimator beats $\mathcal{I}^{-1}$ at a single parameter value, and in general superefficiency is possible on a set of Lebesgue measure zero. Le Cam's theory gives the correct statement.

**Local asymptotic normality.** In a neighbourhood of size $1/\sqrt{n}$ the log-likelihood ratio behaves like that of a Gaussian shift experiment with covariance $\mathcal{I}(\vartheta_0)$:

$$
\log \frac{dP^n_{\vartheta_0 + h/\sqrt{n}}}{dP^n_{\vartheta_0}} = h^\top \Delta_n - \tfrac12 h^\top \mathcal{I}(\vartheta_0) h + o_P(1), \qquad \Delta_n \stackrel{d}{\longrightarrow} \mathcal{N}\big(0, \mathcal{I}(\vartheta_0)\big). \qquad (F.20)
$$

**Hájek's convolution theorem.** The limit law of any regular estimator is $\mathcal{N}(0, \mathcal{I}^{-1}) \ast M$ for some distribution $M$. An estimator can only add noise to the efficient limit.

**Local asymptotic minimax theorem.** For any estimator sequence $T_n$ and any bowl-shaped loss $r$,

$$
\lim_{c \to \infty} \liminf_{n \to \infty} \sup_{\lVert h \rVert \le c} \mathbb{E}_{\vartheta_0 + h/\sqrt{n}} r\big(\sqrt{n}(T_n - \vartheta_0) - h\big) \ge \mathbb{E} r(Z), \qquad Z \sim \mathcal{N}\big(0, \mathcal{I}(\vartheta_0)^{-1}\big). \qquad (F.21)
$$

This holds for every estimator, regular or not, and is the rigorous sense in which $\mathcal{I}^{-1}$ is the best achievable local precision.

### 4.4 Bernstein–von Mises

Under regularity, and for a prior with a continuous positive density at $\vartheta_0$, the posterior converges in total variation to a Gaussian centred at the maximum-likelihood estimate:

$$
\Big\lVert \Pi(\cdot \mid X_1, \dots, X_n) - \mathcal{N}\big(\hat\vartheta_n, (n\mathcal{I}(\vartheta_0))^{-1}\big) \Big\rVert_{\mathrm{TV}} \stackrel{P}{\longrightarrow} 0. \qquad (F.22)
$$

Bayesian credible sets and frequentist confidence sets therefore agree asymptotically, and the Fisher information sets the size of both.

### 4.5 Čencov's theorem: uniqueness of the metric

On finite sample spaces Čencov (1972; English translation 1982) proved that the Riemannian metrics on the probability simplex that are invariant under Markov morphisms, the congruent embeddings that formalize sufficient statistics, are exactly the constant multiples of the Fisher metric. Campbell (1986) extended the result to positive measures, and Ay, Jost, Lê and Schwachhöfer (2015) to general sample spaces.

This is the theorem behind the word canonical in the third bullet of §1.2. Any metric on densities that respects sufficiency is a multiple of Fisher–Rao, so once a particle is modelled as a density the distance is not a modelling choice.

### 4.6 Jeffreys prior and model volume

The Riemannian volume element of the Fisher metric gives a prior that is invariant under reparametrization:

$$
\pi_J(\vartheta) \propto \sqrt{\det \mathcal{I}(\vartheta)}. \qquad (F.23)
$$

A Gaussian location parameter receives a flat prior, a scale parameter the prior $1/\sigma$, and a Bernoulli probability the $\mathrm{Beta}(\tfrac12, \tfrac12)$ prior. The same volume element measures model complexity in minimum description length: Rissanen (1996) showed that the parametric complexity of a $k$-parameter family is

$$
\frac{k}{2}\log\frac{n}{2\pi} + \log\int_\Theta \sqrt{\det\mathcal{I}(\vartheta)} d\vartheta + o(1), \qquad (F.24)
$$

so the Fisher volume of a region counts the number of distinguishable models in it.

### 4.7 Location families and the extremal property of the Gaussian

For a location family $f(x - \mu)$ on $\mathbb{R}$ the Fisher information does not depend on $\mu$ and is a functional of the shape alone, $J(f) = \int f'(x)^2 / f(x) dx$. Three results single out the Gaussian.

**Cramér-Rao for the shape.** Integrating by parts, $\int (x - \bar{x}) f'(x) dx = -1$, and Cauchy–Schwarz gives

$$
J(f) \ge \frac{1}{\mathrm{Var}(f)}, \qquad (F.25)
$$

with equality if and only if $f'/f$ is affine, that is, $f$ is Gaussian. In $L$ dimensions the statement is $\mathcal{I}\_{\mathrm{loc}}(f) \succeq \mathrm{Cov}(f)^{-1}$. Among all shapes with a given covariance, the Gaussian carries the least location information.

**Stam's inequality.** For independent random variables $X$ and $Y$,

$$
\frac{1}{J(X + Y)} \ge \frac{1}{J(X)} + \frac{1}{J(Y)}, \qquad (F.26)
$$

with equality if and only if both are Gaussian (Stam, 1959).

**De Bruijn's identity.** With $Z$ standard Gaussian and independent of $X$, and $\mathsf{h}$ the differential entropy,

$$
\frac{d}{dt} \mathsf{h}\big(X + \sqrt{t} Z\big) = \tfrac12 J\big(X + \sqrt{t} Z\big). \qquad (F.27)
$$

Fisher information is the rate at which entropy grows under Gaussian smoothing. Stam combined (F.26) and (F.27) to prove the entropy power inequality.

---

## 5. Reference values

| family | parameter | Fisher information | remark |
|---|---|---|---|
| Bernoulli | p | 1 / (p(1 − p)) | |
| Poisson | rate λ | 1 / λ | the estimator k attains the bound |
| Exponential | rate λ | 1 / λ² | |
| Gaussian N(μ, σ²) | mean μ | 1 / σ² | equals 1 / Var: least informative |
| Gaussian N(μ, σ²) | standard deviation σ | 2 / σ² | orthogonal to μ |
| Gaussian N(μ, σ²) | variance σ² | 1 / (2σ⁴) | |
| Laplace, scale b | location | 1 / b² | twice the bound 1 / Var = 1 / (2b²) |
| Cauchy, scale γ | location | 1 / (2γ²) | finite although the variance is infinite |

The Laplace row illustrates §4.7: at the same variance it carries twice the Gaussian's location information.

---

## 6. Curvature and radius

Two different curvatures appear in this subject, and the relation between curvature and radius differs between them.

**Curves.** A plane curve has curvature $1/R$, where $R$ is the radius of its osculating circle.

**Surfaces and higher-dimensional manifolds.** The Gaussian curvature of a surface is the product of its two principal curvatures, so a sphere of radius $R$ has $K = 1/R^2$. A space of constant sectional curvature $K$ has radius $R$ with $K = 1/R^2$ for the sphere and $K = -1/R^2$ for hyperbolic space. Scaling a metric by a factor $c$ divides the curvature by $c$ and multiplies the radius by $\sqrt{c}$.

The Fisher manifolds of this supplement, read in the second sense:

| manifold | metric | sectional curvature K | radius R |
|---|---|---|---|
| unit sphere of root densities | round, the norm of dφ squared | 1 | 1 |
| same sphere | Fisher–Rao, four times round | 1/4 | 2 |
| modes, centroid only | (F.2) | 0 | flat |
| 1-D Gaussians, centroid and width | Fisher–Rao, (F.31) | −1/2 | √2 |
| isotropic Gaussians in L dimensions, centroid and width | Fisher–Rao, (F.32) | −1/(2L) | √(2L), 39.2 at L = 768 |
| same | overlap pullback, a quarter of Fisher–Rao | −2/L, (OD 7.8) | √(L/2), 19.6 at L = 768 |

The radius-2 sphere is why the ambient Fisher–Rao distance of (1.2c) is $2\theta_{ab}$: arc length on a sphere of radius $R$ is $R\theta$.

**The curvature of the log-likelihood is the first kind.** The graph of $\ell(\vartheta) = \sum_i \log p_\vartheta(x_i)$ is a curve, with curvature $\lvert \ell'' \rvert / (1 + \ell'^2)^{3/2}$. At the maximum the slope vanishes, so the curvature there is $\lvert \ell''(\hat\vartheta) \rvert$, the observed information (F.9). Its radius is the osculating radius at the peak, and by (F.18) that radius is the asymptotic variance $1/(n\mathcal{I})$. A broad peak has a large radius and a large variance.

The two curvatures are independent. The location family (F.2) has a flat Fisher metric, zero curvature of the second kind, while its log-likelihood is sharply curved in the first sense whenever $\sigma$ is small.

---

## 7. Identifiability and the rank of the Fisher matrix

### 7.1 Definitions

Let $\lbrace P_\vartheta : \vartheta \in \Theta \rbrace$ be a parametric model.

- **Global identifiability:** the map $\vartheta \mapsto P_\vartheta$ is injective, so that $P_{\vartheta_1} = P_{\vartheta_2}$ implies $\vartheta_1 = \vartheta_2$.
- **Local identifiability at a point:** the model is locally identifiable at $\vartheta_0$ if there is a neighbourhood $U$ of $\vartheta_0$ such that, for $\vartheta \in U$, equality $P_\vartheta = P_{\vartheta_0}$ implies $\vartheta = \vartheta_0$. Other parameters may produce the same distribution, but none arbitrarily close to $\vartheta_0$.

Global identifiability implies local identifiability everywhere. The converse fails: in $\mathcal{N}(\sin\vartheta, 1)$ every point with $\cos\vartheta \ne 0$ is locally identifiable, yet $\vartheta$ and $\pi - \vartheta$ always give the same distribution.

**For Gaussian models identifiability is a question about moments.** A Gaussian is determined by its mean and covariance. For $P_\vartheta = \mathcal{N}(\mu(\vartheta), C(\vartheta))$, write the moment map as $m(\vartheta) = (\mu(\vartheta), \mathrm{vech} C(\vartheta))$, where vech stacks the entries on and below the diagonal. Then $\vartheta$ is identifiable if and only if $m$ is injective, and locally identifiable at $\vartheta_0$ if and only if $m$ is injective near $\vartheta_0$.

### 7.2 The exact equivalence

For any direction $v \in \mathbb{R}^k$, by (F.6) and (F.7),

$$
v^\top \mathcal{I}(\vartheta) v = \mathbb{E}_\vartheta\big[(v^\top s_\vartheta)^2\big] = \mathrm{Var}_\vartheta(v^\top s_\vartheta). \qquad (F.28)
$$

So $v^\top \mathcal{I} v = 0$ exactly when $v^\top s_\vartheta(X) = 0$ almost surely. The null space of the Fisher matrix is the space of linear relations among the score components:

$$
\ker \mathcal{I}(\vartheta) = \lbrace v : v^\top s_\vartheta = 0 \text{ almost surely} \rbrace, \qquad \mathrm{rank} \mathcal{I}(\vartheta) = \dim \mathrm{span}\lbrace s_{\vartheta,1}, \dots, s_{\vartheta,k} \rbrace. \qquad (F.29)
$$

The quantity $v^\top s_\vartheta$ is the first-order change of the log-density along $v$. A null direction is a direction in which the distribution does not change to first order.

Positive definiteness of $\mathcal{I}$ is therefore exactly equivalent to linear independence of the score components. It is sufficient for local identifiability but not equivalent to it; the two coincide at regular points (§7.4).

### 7.3 From independence to local identifiability

**Geometric argument.** Consider the root-density map $F : \vartheta \mapsto \phi_\vartheta = \sqrt{p_\vartheta}$ into the unit sphere of $L^2$. Its derivative has columns $\partial_i\phi_\vartheta = \tfrac12 s_{\vartheta,i}\phi_\vartheta$, and by (F.10) the Fisher information is $4 DF^\top DF$. Because $\phi_\vartheta \gt 0$ on the support, the columns are linearly independent exactly when the score components are. Hence $\mathcal{I}(\vartheta_0)$ is positive definite if and only if $F$ is an immersion at $\vartheta_0$. An immersion is injective on a neighbourhood of the point, by the inverse function theorem applied to its image. Distinct root densities are distinct densities, so $\vartheta_0$ is locally identifiable.

**Information-theoretic argument.** By (F.11), if $\mathcal{I}(\vartheta_0)$ is positive definite then $\mathrm{KL}(p_{\vartheta_0} \parallel p_\vartheta) \gt 0$ in a punctured neighbourhood of $\vartheta_0$, so no nearby parameter reproduces $p_{\vartheta_0}$.

**What a null direction does not say.** If $v$ lies in the kernel, the divergence vanishes to second order along $v$, but higher-order terms may still separate the distributions. A singular Fisher matrix on its own is inconclusive.

### 7.4 Rothenberg's theorem

A point $\vartheta_0$ is a **regular point** of the Fisher matrix if $\mathrm{rank} \mathcal{I}(\vartheta)$ is constant on a neighbourhood of $\vartheta_0$.

**Theorem (Rothenberg, 1971).** Under the regularity conditions of §2.1, if $\vartheta_0$ is a regular point of $\mathcal{I}$, then $\vartheta_0$ is locally identifiable if and only if $\mathcal{I}(\vartheta_0)$ is nonsingular.

The forward direction is §7.3 and needs no regularity. The reverse direction uses the constant-rank theorem: if the rank is $r \lt k$ throughout a neighbourhood, $F$ is locally equivalent to a linear projection of rank $r$, so its level sets near $\vartheta_0$ are submanifolds of dimension $k - r$. Every point of such a level set gives the same distribution, and a whole family of observationally equivalent parameters passes through $\vartheta_0$.

Regular points are generic. Rank is lower semicontinuous, so the set where it is locally constant is open and dense, and the theorem covers almost every point. The interesting cases are the exceptions.

### 7.5 One-dimensional Gaussian examples

| model | Fisher information | at ϑ = 0 | locally identifiable at 0? |
|---|---|---|---|
| N(ϑ, 1) | 1 | nonsingular, regular | yes |
| N(ϑ², 1) | 4ϑ² | singular, not regular | no: ϑ and −ϑ agree |
| N(ϑ³, 1) | 9ϑ⁴ | singular, not regular | yes: ϑ³ is injective |

The last two rows have the same Fisher behaviour at the origin, zero with the rank jumping from one, and opposite answers. For $\mathcal{N}(\vartheta^3, 1)$ the divergence from the origin is $\vartheta^6/2$, positive but invisible to the quadratic term (F.11). This is why the regular-point hypothesis cannot be dropped.

**A constant-rank failure.** In $\mathcal{N}(\vartheta_1 + \vartheta_2, 1)$ both score components equal $x - \vartheta_1 - \vartheta_2$, so the Fisher matrix is the all-ones $2 \times 2$ matrix at every point. Its rank is one everywhere, every point is regular, and the lines on which $\vartheta_1 + \vartheta_2$ is constant are exactly the level sets the constant-rank theorem predicts.

**An overparametrized product.** In $\mathcal{N}(\vartheta_1\vartheta_2, 1)$ the rescaling of $\vartheta_1$ by a factor $c$ and of $\vartheta_2$ by $1/c$ leaves the mean fixed. The rank is one away from the origin and zero at it. This is the scalar version of the rescaling symmetries of neural networks, in which singular Fisher matrices are the rule rather than the exception.

### 7.6 The Gaussian case: Fisher rank equals Jacobian rank

Write $J_\mu = \partial\mu/\partial\vartheta$ and $J_C = \partial \mathrm{vec} C / \partial\vartheta$. The Gaussian Fisher information (F.30) of §8.1 can be written as

$$
\mathcal{I} = J_\mu^\top C^{-1} J_\mu + \tfrac12 J_C^\top \big(C^{-1} \otimes C^{-1}\big) J_C, \qquad (F.30a)
$$

using $\mathrm{tr}(C^{-1} A C^{-1} B) = \mathrm{vec}(A)^\top (C^{-1} \otimes C^{-1}) \mathrm{vec}(B)$ for symmetric $A$ and $B$. Both weight matrices are positive definite, and a sum of two positive semi-definite forms vanishes only if each does. Therefore $v^\top \mathcal{I} v = 0$ if and only if $J_\mu v = 0$ and $J_C v = 0$.

**Proposition.** In a Gaussian model the kernel of the Fisher matrix equals the kernel of the Jacobian of the moment map $m$. Fisher-nonsingularity is full column rank of that Jacobian, and Rothenberg's theorem becomes the constant-rank theorem applied to $m$.

In practice, checking local identifiability of a Gaussian model requires no expectations at all: it is a rank computation on the Jacobian of the mean and covariance, which can often be done symbolically.

**A counting consequence.** The moment map takes values in a space of dimension $L + L(L+1)/2$. A Gaussian model with more parameters than that has a singular Fisher matrix at every point and is nowhere locally identifiable.

### 7.7 Global identifiability is a separate question

Local results say nothing about distant parameter values with the same distribution. In Gaussian mixtures, permuting the components leaves the distribution unchanged, so the model is never globally identifiable, although every point with distinct components is locally identifiable. Teicher (1963) and Yakowitz and Spragins (1968) proved that finite Gaussian mixtures are identifiable up to exactly this permutation. §8.8 discusses the points where components coincide, which are the genuinely singular ones.

---

## 8. Fisher information of the Gaussian modes

### 8.1 The general Gaussian formula

For a family $p_\vartheta = \mathcal{N}(\mu(\vartheta), C(\vartheta))$ the log-density is, up to a constant, $-\tfrac12 \log\det C - \tfrac12 (x - \mu)^\top C^{-1} (x - \mu)$. Its score has a part linear in $x - \mu$, from the mean, and a part quadratic in $x - \mu$, from the covariance. Taking the covariance of the score,

$$
\mathcal{I}_{ij}(\vartheta) = \partial_i\mu^\top C^{-1} \partial_j\mu + \tfrac12 \mathrm{tr}\big(C^{-1}\partial_i C C^{-1}\partial_j C\big). \qquad (F.30)
$$

The first term is the location part and the second the shape part. They never mix: the cross terms are odd moments of a centred Gaussian, which vanish. The shape term follows from $\mathrm{Cov}(\tfrac12 z^\top M_i z, \tfrac12 z^\top M_j z) = \tfrac12 \mathrm{tr}(M_i C M_j C)$ for $z \sim \mathcal{N}(0, C)$ and symmetric $M_i = C^{-1} \partial_i C C^{-1}$. Every case below is (F.30) with some parameters frozen.

### 8.2 The modes of the note: a constant metric

In (1.3) the covariance is frozen at $C = \sigma^2 \mathbf{1}\_L$ and the parameter is the centroid. The shape term drops out and $\partial_i\mu = e_i$, so

$$
\mathcal{I}(\mu) = \frac{1}{\sigma^2}\mathbf{1}_L = 8\kappa^2 \mathbf{1}_L. \qquad (F.2a)
$$

This is the Gaussian location row of §5. The matrix does not depend on $\mu$: the geometry is flat, its geodesics are straight lines in $\Sigma$, and the line element is (F.2).

Two readings of (F.2a) follow from §4.

- **Cramér-Rao.** One draw from a type's density pins its centroid to within covariance $\sigma^2\mathbf{1}\_L$, and $n$ draws to within $\sigma^2\mathbf{1}\_L/n$. This is the precise sense of "the resolution its well sets" in §1.2.
- **Distinguishability.** With equal priors, the best classifier of a single draw from one of two modes errs with probability $\Phi(-d_\Sigma/(2\sigma))$, where $\Phi$ is the standard normal distribution function. This depends only on the intrinsic Fisher–Rao distance $ds = d_\Sigma/\sigma$, as $\Phi(-ds/2)$. The Bhattacharyya bound gives the weaker but general statement that the error is at most $\tfrac12 \mathrm{BC}$.

### 8.3 Three faces of one matrix

**Score.** The score of the location family is $(x - \mu)/\sigma^2$, and its covariance is $\sigma^2\mathbf{1}\_L/\sigma^4$, which is (F.2a).

**Hermite tangent vectors.** By (F.10) the Fisher information is four times the Gram matrix of the tangent vectors of the mode family. Equation (2.3) of the main note already gives these tangent vectors: $\partial_\mu\phi_v = \psi_1/(2\sigma)$ in one dimension, so $\mathcal{I} = 4 \cdot 1/(4\sigma^2) = 1/\sigma^2$. Moving a centroid excites the first-order Hermite function along the direction of motion, and the Fisher information measures how strongly.

**Gram kernel.** Differentiating the overlap kernel once in each argument also gives the Fisher information:

$$
\mathcal{I}_{ij}(\mu) = 4 \frac{\partial^2}{\partial a_i \partial b_j}\langle\phi_a, \phi_b\rangle \Big|_{a = b = \mu}. \qquad (F.10a)
$$

With (1.4) the mixed derivative at the diagonal is $2\kappa^2\delta_{ij}$, which is the pullback metric (OD 6.3), and four times it is $8\kappa^2\delta_{ij}$. The Gram matrix $G_{vw}$ that §5 uses in the commutator and the Fisher metric are therefore one structure: the Fisher metric is the curvature of the Gram kernel along its diagonal.

### 8.4 Worked example: the toy vocabulary

With the toy embeddings of §2 and $\sigma = 0.25$, so that $\kappa^2 = 2$ and $x^{\ast} = 0.5$, the Fisher information is $16 \cdot \mathbf{1}\_2$:

| pair | d | chord | great-circle θ, rad | ambient FR, 2θ | intrinsic FR, d / σ | Bayes error |
|---|---|---|---|---|---|---|
| cat–kitten | 0.112 | 0.222 | 0.223 | 0.445 | 0.447 | 41.2% |
| kitten–tax | 1.235 | 1.380 | 1.523 | 3.047 | 4.940 | 0.68% |
| cat–tax | 1.320 | 1.392 | 1.540 | 3.080 | 5.280 | 0.41% |

Three observations.

- **The ordering (F.3) holds row by row.** For cat–tax the chord is 1.392, the great-circle angle 1.540 and the path length within the family $d/x^{\ast} = 2.64$. The ambient and intrinsic Fisher–Rao distances agree to 0.4% for cat–kitten and differ by more than 40% for the far pairs.
- **"The same state, to within what the well can resolve" becomes a number.** A single draw from cat or kitten is classified correctly only 59% of the time, close to a coin flip, against more than 99.5% for cat–tax. By Cramér-Rao a single draw locates a centroid only to within $\sigma = 0.25$, more than twice the cat–kitten separation.
- **The condition number of §2.3 is a Fisher–Rao quantity.** The main note gives the condition number of a two-mode Gram matrix as $(1+c)/(1-c)$, approximately $2/(\kappa^2 d^2)$. Since $\kappa^2 d^2 = ds_{\mathrm{FR}}^2/8$ by (F.2), this is

$$
\mathrm{cond}(G) \approx \frac{16}{ds_{\mathrm{FR}}^2}. \qquad (F.10b)
$$

For cat–kitten, $ds_{\mathrm{FR}}^2 = 0.2$ and the formula gives 80.0, the value quoted in §2.3. The approximation requires $ds_{\mathrm{FR}} \ll 1$ and does not apply to the far pairs.

### 8.5 Freeing the width: hyperbolic geometry

Let each mode also carry its width, with parameter $(\mu, \sigma)$ and $C = \sigma^2\mathbf{1}\_L$. Then $\partial_\sigma C = 2\sigma\mathbf{1}\_L$, the shape term of (F.30) is $\tfrac12 \mathrm{tr}((2/\sigma)^2 \mathbf{1}\_L) = 2L/\sigma^2$, and the matrix is block diagonal:

$$
\mathcal{I}(\mu, \sigma) = \begin{pmatrix} \sigma^{-2}\mathbf{1}_L & 0 \cr 0 & 2L\sigma^{-2} \end{pmatrix}. \qquad (F.31)
$$

In the main note's shape parameter, $\sigma = 1/(2\sqrt2\kappa)$ gives $d\sigma/\sigma = -d\kappa/\kappa$, so the width entry is $2L/\kappa^2$ and the centroid entry is $8\kappa^2$.

The block-diagonal form is (2.3) again. The width derivative $\partial_\sigma\phi$ is a sum of second-order Hermite functions, orthogonal to the first-order functions excited by a shift. In $L$ dimensions an isotropic widening excites the second-order function along every axis, with squared norm $L/(2\sigma^2)$, and four times that is the entry $2L/\sigma^2$.

The line element

$$
ds_{\mathrm{FR}}^2 = \frac{\lVert d\mu\rVert^2 + 2L d\sigma^2}{\sigma^2} \qquad (F.32)
$$

is (OD 7.6). The overlap-distance note shows that it is $2L$ times the upper half-space model of hyperbolic space of dimension $L + 1$ (§7.4 there), so its sectional curvature is $-1/(2L)$ and its radius $\sqrt{2L}$ (§6 above). The geodesic distance has the closed form

$$
d_{\mathrm{FR}} = \sqrt{2L} \mathrm{arccosh}\Big(1 + \frac{\lVert\mu_1 - \mu_2\rVert^2/(2L) + (\sigma_1 - \sigma_2)^2}{2\sigma_1\sigma_2}\Big). \qquad (F.33)
$$

**A third Fisher–Rao distance between two modes.** With the widths free, the geodesic between two modes of equal width may pass through modes of larger width, which are cheaper to move. This gives a distance between the fixed-width intrinsic distance $d/\sigma$ and the ambient distance $2\theta_{ab}$. The L = 768 column places the same separations, measured in widths, in a space of that dimension:

| pair or separation | ambient 2θ | free-width (F.33), L = 2 | free-width (F.33), L = 768 | fixed width, d / σ |
|---|---|---|---|---|
| cat–kitten | 0.445 | 0.446 | 0.447 | 0.447 |
| cat–tax | 3.080 | 4.362 | 5.276 | 5.280 |
| 1 x* | 1.838 | 1.925 | 2.000 | 2 |
| 4 x* | 3.141 | 5.775 | 7.986 | 8 |

In high dimension the free-width geodesic hugs the fixed-width slice, because width is the expensive direction: a relative width change $\varepsilon$ costs $ds^2 = 2L\varepsilon^2$, since every one of the $L$ axes registers it.

**Orthogonality of centroid and width.** By (F.14) the vanishing off-diagonal block means that the centroid of a mode can be estimated as well with an unknown width as with a known one, to first order.

### 8.6 Heterogeneous widths in high dimension

The overlap-distance note derives the overlap of two co-located isotropic modes with different widths (OD 7.3) and its high-dimensional behaviour (OD 7.5). The Fisher information explains (OD 7.5) directly. For a relative width difference $\varepsilon$, (F.32) gives $ds_{\mathrm{FR}}^2 = 2L\varepsilon^2$, and to leading order $\mathrm{BC} \approx 1 - ds_{\mathrm{FR}}^2/8$, so

$$
\ln \mathrm{BC} \approx -\frac{L\varepsilon^2}{4}, \qquad (F.34)
$$

which is (OD 7.5). The exact prefactor $(2r/(1+r^2))^{L/2}$ with width ratio $r = 1 + \varepsilon$, extending the table of OD §7.3 to small mismatches:

| L | 1% | 5% | 10% | 20% |
|---|---|---|---|---|
| 2 | 0.99995 | 0.9988 | 0.9955 | 0.984 |
| 64 | 0.998 | 0.963 | 0.865 | 0.589 |
| 384 | 0.990 | 0.796 | 0.419 | 0.042 |
| 768 | 0.981 | 0.633 | 0.175 | 0.0018 |
| 1024 | 0.975 | 0.544 | 0.098 | 0.0002 |

At $L = 768$, two modes at the same centroid whose widths differ by 1% overlap at 0.981, about as little as cat and kitten (0.975). Width agreement is the most sensitive coordinate of the mode geometry.

**Consequence for §1.3.** The main note derives each type's $\kappa$ from its own scaled feasibility ellipsoid, and the PM banks carry a per-mode width $\kappa_v$. Equations (1.3)–(1.4), however, assume one common $\sigma$, which is what allows (1.4a) to state that there is no dimension-dependent prefactor. If $\kappa$ varies by type, the prefactor of (OD 7.3) returns and at realistic $L$ dominates (1.4), and the identity $\langle\phi_a, \phi_b\rangle = 1 - V/(m\upsilon^2)$ then holds only between modes of equal width. The common-width assumption should be stated where (1.3) is introduced, or (1.4) restricted to a width class. This is the single-particle counterpart of OD §9.6.

### 8.7 Anisotropic and low-rank wells

A feasibility ellipsoid suggests a full covariance $C_v$ rather than $\sigma^2\mathbf{1}\_L$. With $C$ frozen, the location block of (F.30) is $\mathcal{I} = C^{-1}$, and the line element is the Mahalanobis metric:

$$
ds_{\mathrm{FR}}^2 = d\mu^\top C^{-1} d\mu. \qquad (F.35)
$$

Moving a centroid along the long axis of the well is cheap and moving it across the axis is expensive.

**Low rank plus isotropic.** For $C = \sigma^2\mathbf{1}\_L + UU^\top$ with $U \in \mathbb{R}^{L \times r}$, the Woodbury identity gives

$$
\mathcal{I} = C^{-1} = \sigma^{-2}\big(\mathbf{1}_L - U(\sigma^2\mathbf{1}_r + U^\top U)^{-1}U^\top\big), \qquad (F.36)
$$

isotropic except for a discount along the $r$ directions spanned by $U$. If the low-rank matcher of the trained arms has this form, (F.36) is its Fisher geometry; the parametrization used in the code has not been checked here.

**The rotational null space.** If $U$ itself is a parameter, then for any skew-symmetric $r \times r$ matrix $A$ the perturbation $\delta U = UA$ changes the covariance by $U(A + A^\top)U^\top = 0$. By §7.6, the Fisher matrix in $U$ therefore has a kernel of dimension at least $r(r-1)/2$ at every point, and exactly that when $U$ has full column rank and $r \lt L$. The rank is constant, so every point is regular, and by Rothenberg's theorem the orbits $U \mapsto UQ$ with $Q$ orthogonal are unidentifiable. This is the rotation problem of factor analysis (Anderson and Rubin, 1956). Only $UU^\top$ is identified. The distribution is unaffected, but any analysis that reads the columns of $U$ as meaningful directions, or preconditions with $\mathcal{I}^{-1}$, must work modulo rotations, use a pseudo-inverse, or parametrize $UU^\top$ directly.

**The shape term in general.** With the covariance free, the shape part of (F.30) is the affine-invariant metric $ds^2 = \tfrac12 \mathrm{tr}\big((C^{-1}dC)^2\big)$ on positive definite matrices, a space of non-positive curvature. It is the natural setting for the anisotropic overlap (OD 7.2).

### 8.8 Multi-well banks and mixture singularities

A finite Gaussian mixture fails identifiability in two distinct ways.

- **Label switching.** Permuting components leaves the distribution unchanged. The permuted parameters are isolated points, so this is a failure of global identifiability only (§7.7).
- **Merging.** When two components coincide in centroid and width, the derivative with respect to their mixing weight vanishes and their centroid derivatives become proportional, so the Fisher rank drops. These are non-regular points: the model there is singular in the sense of Watanabe (2009), and Rothenberg's theorem says nothing. Estimation degrades; for over-fitted mixtures the best achievable rate for the mixing distribution falls to $n^{-1/4}$ (Chen, 1995).

**For the framework.** If two entries of a learned bank, such as the $V_\theta$ wells or the PM centres `pm_mu` with their widths, collapse onto the same centre and width, the model sits at such a singularity, and only the sum of their weights or occupations is identified. The smallest eigenvalue of the bank's Fisher block, or more cheaply the largest pairwise overlap (1.4) within the bank, is a direct diagnostic of collapse.

### 8.9 The Fock level: Poisson occupations

The square-root construction reappears one level up. By §7.2 of the main note the coherent states are Poisson distributions, and a Poisson rate $\lambda_v$ has Fisher information $1/\lambda_v$, so

$$
ds^2 = \frac{d\lambda_v^2}{\lambda_v} = 4\big(d\sqrt{\lambda_v}\big)^2. \qquad (F.37)
$$

In the root coordinates $\sqrt{\lambda_v}$ the occupation geometry is flat, with the same factor four as (1.2b). For independent modes the Fisher matrix is diagonal with entries $1/\lambda_v$. The Poisson family is exponential, so the observed occupation count is an unbiased estimator of $\lambda_v$ that attains the Cramér-Rao bound exactly (§4.1). The single-particle space and the Doi–Peliti states share their information geometry, not only their formalism.

### 8.10 Why Gaussian modes: the least informative location family

By (F.25), among all mode shapes with covariance $\sigma^2\mathbf{1}\_L$ the Gaussian has the smallest location Fisher information, $\sigma^{-2}\mathbf{1}\_L$. Since $\mathrm{BC} \approx 1 - ds_{\mathrm{FR}}^2/8$ for nearby modes, Gaussian modes are, to second order in the separation, the least distinguishable and the most overlapping shapes of a given spread. They represent type-level uncertainty without claiming more resolution than the spread supports.

This is a second justification for (1.3), independent of the calibration $\sigma = x^{\ast}/2$ of (1.4b). The calibration fixes the width from the well; the extremal property fixes the shape from the width.

### 8.11 Two kinds of linear independence and the Gram eigenvalue

Section 2.3 of the main note observes that the modes $\lbrace\phi_v\rbrace$ are linearly independent because the Gaussian kernel is strictly positive definite. That is independence across types: it fixes $\dim\mathcal{H}$ and is governed by the Gram matrix $G$. Section 7 above concerns independence of the tangent vectors $\lbrace\partial_i\phi\rbrace$ at a single mode, governed by $\mathcal{I}$. The two meet in the near-synonym limit.

Take two modes at $a$ and $b = a + d u$ with $u$ a unit vector and overlap $c$. Their Gram matrix has eigenvalues $1 + c$ and $1 - c$, and the small one is

$$
1 - c = \tfrac12 \lVert\phi_a - \phi_b\rVert^2 \approx \kappa^2 d^2 = \tfrac18 ds_{\mathrm{FR}}^2. \qquad (F.38)
$$

The corresponding normalized function, $(\phi_b - \phi_a)/\lVert\phi_b - \phi_a\rVert$, tends to the normalized tangent vector, which by (2.3) is the first-order Hermite function along $u$. As two types approach each other their pair of states degenerates into one state and one tangent direction, and how close the Gram matrix is to singular is measured by the Fisher–Rao distance between them. At $d = 0$ the two types are literally unidentifiable from their modes, the type-level version of the merging singularity of §8.8.

**The coreference tolerance is a Fisher–Rao resolution.** The overlap-distance note regularizes the number operator with $(G + \varepsilon\mathbf{1})^{-1}$ and reads $\varepsilon$ as a coreference tolerance (OD 9.5). By (F.38), two modes are counted as one when $1 - c$ falls below $\varepsilon$, that is, when

$$
ds_{\mathrm{FR}} \lesssim \sqrt{8\varepsilon}, \qquad d_\Sigma \lesssim \frac{\sqrt{\varepsilon}}{\kappa}. \qquad (F.39)
$$

---

## 9. Scope: the mode family is not the language model

Everything in this supplement is the Fisher information of the mode family, a statement about the type-level construction of §1.3, which the main note is careful to separate from the trained models. It is not the Fisher information of the language model's predictive distribution over the next token, which is the matrix a natural-gradient optimizer for Fock-PARFLM training would use. The two coincide only if the training loss is a likelihood of the mode densities themselves.

Where the mode-family geometry is wanted as a preconditioner, for instance for a learned bank of centres with per-mode widths, (F.31) gives the natural-gradient steps directly: the centroid gradient of mode $v$ is multiplied by $\sigma_v^2 = 1/(8\kappa_v^2)$, and the gradient in $\kappa_v$ by $\kappa_v^2/(2L)$. Whether this helps depends on how the bank enters the loss, which has not been examined here.

---

## 10. Additions to the Section 8 dictionary

| Abstract object | SemSimula meaning |
|---|---|
| Fisher information of the modes | 8κ² times the identity on centroid space; one Fisher–Rao unit is one width σ, half an inflection radius |
| Fisher–Rao line element | four times the squared norm of dφ, (1.2b) and (F.1); flat for the modes |
| Ambient Fisher–Rao distance | 2θ, twice the great-circle angle of (1.2c); bounded by π |
| Intrinsic Fisher–Rao distance | d / σ, the integral of (1.2b) along a path of modes; unbounded |
| Gram kernel and Fisher metric | the Fisher metric is four times the mixed second derivative of the overlap kernel on its diagonal |
| Condition number of a close pair | approximately 16 divided by the squared Fisher–Rao distance |
| Coreference tolerance ε | a Fisher–Rao resolution, the square root of 8ε |
| Free width | hyperbolic geometry, curvature −1/(2L); width is the stiff direction |
| Width mismatch | suppresses overlap as exp(−Lε²/4); 1% at L = 768 matches cat–kitten |
| Low-rank well parameter U | identified only up to rotation; Fisher kernel of dimension r(r − 1)/2 |
| Bank collapse | a singular point of the mixture model; only summed weights identified |
| Poisson occupation | Fisher information 1/λ, flat in the root coordinate √λ |
| Gaussian shape | the least informative location family of a given spread |

---

## 11. Numerical checks

The following were verified numerically by one-dimensional quadrature on a fine grid, with σ = 0.7 and μ = 0.3 unless stated otherwise:

- the centroid and width entries of (F.31) for L = 1, 1/σ² and 2/σ², and the vanishing of the cross term, both from the score (F.7) and from the root-density form (F.10);
- the Hermite projections (2.3), 1/(2σ) and 1/(√2 σ);
- the Gram-kernel identity (F.10a), by finite differences of the overlap integral;
- the Laplace, Cauchy and Poisson rows of §5;
- the closed form (F.33) against its small-displacement limits, pure translation and pure widening.

The tables of §1.2, §8.4, §8.5 and §8.6 were computed from (1.4), (F.33) and (OD 7.3) with the toy embeddings of §2. This file passes `_ghlint.py` with no hits, and every math span parses under KaTeX 0.16 in strict mode.

---

## 12. References

Standard references for the results above.

- Amari, S. and Nagaoka, H. (2000). Methods of Information Geometry. American Mathematical Society and Oxford University Press.
- Anderson, T. W. and Rubin, H. (1956). Statistical inference in factor analysis. Proceedings of the Third Berkeley Symposium on Mathematical Statistics and Probability, vol. 5.
- Ay, N., Jost, J., Lê, H. V. and Schwachhöfer, L. (2015). Information geometry and sufficient statistics. Probability Theory and Related Fields 162.
- Campbell, L. L. (1986). An extended Čencov characterization of the information metric. Proceedings of the American Mathematical Society 98.
- Čencov, N. N. (1982). Statistical Decision Rules and Optimal Inference. American Mathematical Society. Russian original 1972.
- Chen, J. (1995). Optimal rate of convergence for finite mixture models. Annals of Statistics 23.
- Cramér, H. (1946). Mathematical Methods of Statistics. Princeton University Press.
- Efron, B. and Hinkley, D. V. (1978). Assessing the accuracy of the maximum likelihood estimator: observed versus expected Fisher information. Biometrika 65.
- Hájek, J. (1970). A characterization of limiting distributions of regular estimates. Zeitschrift für Wahrscheinlichkeitstheorie und verwandte Gebiete 14.
- Jeffreys, H. (1946). An invariant form for the prior probability in estimation problems. Proceedings of the Royal Society A 186.
- Le Cam, L. (1986). Asymptotic Methods in Statistical Decision Theory. Springer.
- Rao, C. R. (1945). Information and the accuracy attainable in the estimation of statistical parameters. Bulletin of the Calcutta Mathematical Society 37.
- Rissanen, J. (1996). Fisher information and stochastic complexity. IEEE Transactions on Information Theory 42.
- Rothenberg, T. J. (1971). Identification in parametric models. Econometrica 39.
- Stam, A. J. (1959). Some inequalities satisfied by the quantities of information of Fisher and Shannon. Information and Control 2.
- Teicher, H. (1963). Identifiability of finite mixtures. Annals of Mathematical Statistics 34.
- van der Vaart, A. W. (1998). Asymptotic Statistics. Cambridge University Press.
- Watanabe, S. (2009). Algebraic Geometry and Statistical Learning Theory. Cambridge University Press.
- White, H. (1982). Maximum likelihood estimation of misspecified models. Econometrica 50.
- Yakowitz, S. J. and Spragins, J. D. (1968). On the identifiability of finite mixtures. Annals of Mathematical Statistics 39.
