# Fisher Information, the Fisher–Rao Line Element, and Identifiability in the Single-Particle Hilbert Space

**What Fisher information is, why its metric is canonical, when it identifies parameters, and what it says about the Gaussian modes of the Semantic Simulation framework**

[The single-particle note](Single_Particle_Hilbert_Space_in_Semantic_Simulation.md) represents each semantic particle type by a **mode**: the square root of a Gaussian density on semantic space, centred on the type's centroid. Two modes are compared by their inner product, the overlap, and the note calls the distance this induces canonical because, for nearby modes, its square is a quarter of the Fisher–Rao line element. This note sets out what that statement rests on and what follows from it:

- the line element of the modes, and the three different lengths that can be measured between two of them (§1);
- the definition of Fisher information, its structural properties and its foundational theorems, including the one that makes the metric canonical (§2–§6);
- the link between a nonsingular Fisher matrix and parameters that the distribution determines, called identifiability (§7);
- the Fisher geometry of the modes themselves: the toy vocabulary, free and mismatched widths, anisotropic wells, banks of modes, and Poisson occupations (§8);
- what these results do not cover (§9);
- a step-by-step derivation of the root-density form, with the remainder of the line element computed exactly (Appendix A).

Several results also appear in [the overlap-distance note](Overlap_Distance_in_Semantic_Simulation.md), in its §6.2–§6.4 and §7.2–§7.4. Where they do, this note cites them and adds the Fisher-information reading.

**Setting.** Semantic space is $\Sigma = (\mathbb{R}^L, d_\Sigma)$, with $d_\Sigma$ the Euclidean distance and $L$ the dimension. The framework's Gaussian well $V(x) = m\upsilon^2(1 - e^{-\kappa^2 x^2})$ has depth $m\upsilon^2$, shape parameter $\kappa$ and inflection radius $x^{\ast} = 1/(\kappa\sqrt2)$. The mode of type $v$ is $\phi_v = \sqrt{p_v}$, where $p_v$ is the Gaussian density with mean $\mu_v$, the type's centroid, and covariance $\sigma^2\mathbf{1}\_L$. Here $\mathbf{1}\_L$ is the $L \times L$ identity, and the width $\sigma = x^{\ast}/2 = 1/(2\sqrt2\kappa)$ is half an inflection radius. The inner product of two modes is the **Bhattacharyya coefficient** $\mathrm{BC}(p_a, p_b)$, the integral of $\sqrt{p_a p_b}$ over $\Sigma$. For modes whose centroids are a distance $d$ apart it equals $e^{-\kappa^2 d^2}$, and its arccosine $\theta_{ab}$ is the angle between the two modes on the unit sphere of $L^2(\Sigma)$. The **toy vocabulary** of the single-particle note has three types, cat, kitten and tax, with two-dimensional centroids $(0.90, 0.40)$, $(0.85, 0.50)$ and $(-0.30, 0.95)$.

**References to the companion notes.** Equation and section numbers prefixed SP, such as (SP 1.2b) or SP §2.3, refer to the single-particle note. Numbers prefixed OD, such as (OD 6.3) or OD §7.3, refer to the overlap-distance note. Equations of this note are numbered (F.1), (F.2), and so on, and those of Appendix A (A.1), (A.2), and so on.

**Symbols.** A generic parameter vector is $\vartheta$, kept distinct from the angle $\theta_{ab}$. The Fisher information matrix is $\mathcal{I}$. A generic covariance matrix is $C$, so that $\Sigma$ keeps its meaning as semantic space; the overlap-distance note writes $\Sigma_v$ for the covariance of type $v$, which is $C_v$ here.

---

## Contents

1. [The line element of the modes and three lengths between them](#1-the-line-element-of-the-modes-and-three-lengths-between-them)
2. [Foundations: definitions](#2-foundations-definitions)
3. [Structural properties](#3-structural-properties)
4. [Foundational theorems](#4-foundational-theorems)
5. [Reference values](#5-reference-values)
6. [Curvature and radius](#6-curvature-and-radius)
7. [Identifiability and the rank of the Fisher matrix](#7-identifiability-and-the-rank-of-the-fisher-matrix)
8. [Fisher information of the Gaussian modes](#8-fisher-information-of-the-gaussian-modes)
9. [Scope: the mode family is not the language model](#9-scope-the-mode-family-is-not-the-language-model)
10. [Numerical checks](#10-numerical-checks)
11. [References](#11-references)

- [Appendix A. Derivation of the root-density form and its remainder](#appendix-a-derivation-of-the-root-density-form-and-its-remainder)

---

## 1. The line element of the modes and three lengths between them

### 1.1 The line element

For a smooth family of densities $p_\vartheta$, the **Fisher–Rao line element**, the squared length of an infinitesimal change $d\vartheta$ of the parameter, is

$$
ds_{\mathrm{FR}}^2 = d\vartheta^\top \mathcal{I}(\vartheta) d\vartheta, \qquad \mathcal{I}_{ij}(\vartheta) = \mathbb{E}_{\vartheta}\big[\partial_i \log p_\vartheta \partial_j \log p_\vartheta\big], \qquad (F.1)
$$

where $\mathcal{I}$ is the Fisher information matrix of §2.2. By (SP 1.2b) the squared change of the root density is a quarter of it, $\lVert d\phi\rVert^2 = \tfrac14 ds_{\mathrm{FR}}^2$. For the modes the parameter is the centroid, $\vartheta = \mu \in \mathbb{R}^L$, and the Fisher information is the constant matrix $\sigma^{-2}\mathbf{1}\_L$ (§8.2), so

$$
ds_{\mathrm{FR}}^2 = \frac{\lVert d\mu\rVert^2}{\sigma^2} = 8\kappa^2\lVert d\mu\rVert^2 = \frac{4\lVert d\mu\rVert^2}{(x^{\ast})^2}. \qquad (F.2)
$$

One unit of Fisher–Rao length is one width $\sigma$, half an inflection radius. A quarter of (F.2) is the metric $\delta_{ij}/(x^{\ast})^2$ that the overlap distance induces on centroid space (OD 6.3), which is how the overlap-distance note reaches the same result.

### 1.2 Three lengths and two meanings of "arc"

Between two modes $\phi_a$ and $\phi_b$ there are three natural lengths, and the two companion notes use the word "arc" for different ones.

1. **The chord** in $L^2(\Sigma)$, the overlap distance (SP 1.2a): $d_{\mathrm{ov}} = \lVert\phi_a - \phi_b\rVert = 2\sin(\theta_{ab}/2)$.
2. **The great-circle angle** $\theta_{ab}$ of (SP 1.2c), the length of the shortest path on the unit sphere of $L^2(\Sigma)$. The single-particle note calls this the arc.
3. **The path length within the mode family**, the length of the curve $t \mapsto \phi_{\mu(t)}$ as the centroid moves along the straight segment from $a$ to $b$: $\ell_{\mathrm{ov}} = d_\Sigma/x^{\ast}$ by (OD 6.4). The overlap-distance note calls this the arc (OD §6.3).

Because the chord is the shortest path in $L^2$ and the great circle the shortest path on the sphere,

$$
d_{\mathrm{ov}} \le \theta_{ab} \le \ell_{\mathrm{ov}}. \qquad (F.3)
$$

The Fisher–Rao metric is four times the round metric on root densities, so its lengths are twice the round ones. There are therefore two Fisher–Rao distances:

- the **ambient** Fisher–Rao distance $2\theta_{ab} = 2\arccos \mathrm{BC}(p_a, p_b)$, the geodesic distance on the space of all densities, bounded by $\pi$;
- the **intrinsic** Fisher–Rao distance $2\ell_{\mathrm{ov}} = d_\Sigma/\sigma = 2\sqrt2\kappa d_\Sigma$, obtained by integrating (F.2) along a path of modes, unbounded.

The Fisher–Rao distance of the single-particle note, exactly $2\theta_{ab}$, is the ambient one; integrating its line element (SP 1.2b) along modes gives the intrinsic one. The two agree to leading order, since $\arccos(e^{-\kappa^2 d^2}) = \sqrt2\kappa d + O(d^3)$, and separate as the modes move apart. The ambient geodesic leaves the Gaussian family: it is the great-circle interpolation

$$
\phi_t = \frac{\sin((1-t)\theta_{ab})\phi_a + \sin(t\theta_{ab})\phi_b}{\sin\theta_{ab}}, \qquad 0 \le t \le 1, \qquad (F.4)
$$

whose square is a non-Gaussian density for $0 \lt t \lt 1$, with the cross term $\phi_a\phi_b$ of (SP 1.6). The mode family curls away from the great circle, as (OD 6.5) quantifies. The single-particle note states (F.3) and (F.4) as (SP 1.2d) and (SP 1.2e).

The table gives the overlap $\mathrm{BC}$, the chord $d_{\mathrm{ov}}$, the ambient distance $2\theta_{ab}$ and the intrinsic distance $d_\Sigma/\sigma$ at five separations, measured in inflection radii; two of them are the pairs of SP Figure 2.

| separation, in inflection radii | overlap | chord | ambient Fisher–Rao | intrinsic Fisher–Rao |
|---|---|---|---|---|
| 0.25 | 0.969 | 0.248 | 0.497 | 0.5 |
| 0.6 (SP Figure 2, right) | 0.835 | 0.574 | 1.164 | 1.2 |
| 1 | 0.607 | 0.887 | 1.838 | 2 |
| 2 | 0.135 | 1.315 | 2.870 | 4 |
| 4 (SP Figure 2, left) | 0.0003 | 1.414 | 3.141 | 8 |

---

## 2. Foundations: definitions

### 2.1 Setting and regularity

Let $\lbrace p_\vartheta : \vartheta \in \Theta \subseteq \mathbb{R}^k \rbrace$ be a family of densities on a sample space $\mathcal{X}$. The standard regularity conditions, assumed throughout unless a statement says otherwise, are:

- the support of $p_\vartheta$ does not depend on $\vartheta$;
- $p_\vartheta(x)$ is twice continuously differentiable in $\vartheta$, and differentiation in $\vartheta$ may be exchanged with integration in $x$;
- $\vartheta$ lies in the interior of $\Theta$.

The first condition does real work. For $\mathrm{Uniform}(0, \vartheta)$ the support moves with the parameter, the Fisher information is not well defined, the Cramér–Rao bound of §4.1 fails, and the maximum-likelihood estimator converges at rate $1/n$ instead of $1/\sqrt{n}$.

Appendix A.5 gives a weaker condition, differentiability in quadratic mean, under which (SP 1.2b) and the root-density form (F.10) of §2.3 still hold.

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

Two further forms connect the definition to the root densities of the single-particle note.

**Root-density form.** Since $\partial_i \sqrt{p} = \tfrac12 \sqrt{p} \partial_i \log p$,

$$
\mathcal{I}_{ij}(\vartheta) = 4\int \partial_i\sqrt{p_\vartheta} \partial_j\sqrt{p_\vartheta} dx = 4\langle \partial_i\phi_\vartheta, \partial_j\phi_\vartheta\rangle. \qquad (F.10)
$$

This is (SP 1.2b) in matrix form: the Fisher information is four times the Gram matrix, the matrix of inner products, of the tangent vectors $\partial_i\phi_\vartheta$ of the map $\vartheta \mapsto \phi_\vartheta$. Appendix A derives it step by step and computes the remainder of (SP 1.2b) exactly.

**Divergence form.** Expanding the Kullback–Leibler divergence to second order,

$$
\mathrm{KL}(p_\vartheta \parallel p_{\vartheta + d\vartheta}) = \tfrac12 d\vartheta^\top \mathcal{I}(\vartheta) d\vartheta + O(\lVert d\vartheta\rVert^3). \qquad (F.11)
$$

The same holds for every smooth $f$-divergence, $D_f(p \parallel q) = \int q f(p/q) dx$ for a convex function $f$ with $f(1) = 0$, with the constant $\tfrac12$ replaced by $\tfrac12 f''(1)$. Hellinger is the case $f(t) = \tfrac12(\sqrt{t} - 1)^2$, for which $f''(1) = \tfrac14$ and $\mathrm{He}^2 = \tfrac18 d\vartheta^\top \mathcal{I} d\vartheta$, which is (OD 6.8). Locally all reasonable divergences agree with one metric. They part ways at finite separation, where the Fisher–Rao distance, as the length of a geodesic, keeps the triangle inequality that KL lacks.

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

### 4.1 The Cramér–Rao bound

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

The maximum-likelihood estimator attains the Cramér–Rao bound asymptotically, even where it cannot at finite $n$.

**Misspecification.** If the data come from a distribution $q$ outside the model, the estimator converges to the pseudo-true value $\vartheta^\dagger$ that minimizes $\mathrm{KL}(q \parallel p_\vartheta)$, and the limit covariance becomes the sandwich $H^{-1} S H^{-1}$, with

$$
H = -\mathbb{E}_q\big[\nabla^2 \log p_{\vartheta^\dagger}\big], \qquad S = \mathbb{E}_q\big[s_{\vartheta^\dagger} s_{\vartheta^\dagger}^\top\big]. \qquad (F.19)
$$

Under correct specification $H = S = \mathcal{I}$ by (F.7) and (F.8). Testing that equality is White's (1982) information-matrix test for misspecification.

### 4.3 Why the inverse Fisher information is the true limit: Hájek and Le Cam

The Cramér–Rao bound covers unbiased estimators only, and its naive asymptotic version, that no estimator has asymptotic variance below $\mathcal{I}^{-1}$, is false. Hodges' estimator for the mean of $\mathcal{N}(\vartheta, 1)$ takes the sample mean, but replaces it by zero whenever it lies within $n^{-1/4}$ of zero. Its asymptotic variance is zero at $\vartheta = 0$ and equals the bound $1$ elsewhere. Beating the bound in this way, called superefficiency, can happen only on a set of parameter values of Lebesgue measure zero. Le Cam's theory gives the correct statement.

**Local asymptotic normality.** In a neighbourhood of size $1/\sqrt{n}$ the log-likelihood ratio behaves like that of a Gaussian shift experiment with covariance $\mathcal{I}(\vartheta_0)$:

$$
\log \frac{dP^n_{\vartheta_0 + h/\sqrt{n}}}{dP^n_{\vartheta_0}} = h^\top \Delta_n - \tfrac12 h^\top \mathcal{I}(\vartheta_0) h + o_P(1), \qquad \Delta_n \stackrel{d}{\longrightarrow} \mathcal{N}\big(0, \mathcal{I}(\vartheta_0)\big). \qquad (F.20)
$$

**Hájek's convolution theorem.** An estimator sequence $T_n$ is **regular** at $\vartheta_0$ if, when the true parameter is $\vartheta_n = \vartheta_0 + h/\sqrt{n}$, the limit law of $\sqrt{n}(T_n - \vartheta_n)$ exists and does not depend on $h$: small moves of the true parameter do not change the error distribution. The limit law of any regular estimator is $\mathcal{N}(0, \mathcal{I}^{-1}) \ast M$ for some distribution $M$, where $\ast$ is convolution, the law of the sum of two independent variables with those laws. An estimator can only add noise to the efficient limit.

**Local asymptotic minimax theorem.** For any estimator sequence $T_n$ and any bowl-shaped loss $r$, one whose sublevel sets $\lbrace z : r(z) \le c \rbrace$ are convex and symmetric about the origin, such as squared error,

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

On finite sample spaces Čencov (1972; English translation 1982) proved that the Riemannian metrics on the probability simplex that are invariant under Markov morphisms are exactly the constant multiples of the Fisher metric. A Markov morphism refines each outcome into several by a fixed probability rule that does not depend on the parameter, so the original outcome is a sufficient statistic for the refined one; invariance under these maps is the geometric form of respecting sufficiency. Campbell (1986) extended the result to positive measures, and Ay, Jost, Lê and Schwachhöfer (2015) to general sample spaces.

This is the theorem behind the single-particle note's statement that the distance between modes is canonical (SP §1.2). Any metric on densities that respects sufficiency is a multiple of Fisher–Rao, so once a particle type is modelled as a density, the distance between types is not a modelling choice.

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

**Cramér–Rao for the shape.** Integrating by parts, $\int (x - \bar{x}) f'(x) dx = -1$, and Cauchy–Schwarz gives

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

The Fisher information of some common one-parameter families:

- **Bernoulli** with success probability $p$: $1/(p(1-p))$.
- **Poisson** with rate $\lambda$: $1/\lambda$. The observed count is an unbiased estimator of $\lambda$ that attains the Cramér–Rao bound.
- **Exponential** with rate $\lambda$: $1/\lambda^2$.
- **Gaussian** $\mathcal{N}(\mu, \sigma^2)$: $1/\sigma^2$ for the mean $\mu$, which equals one over the variance, the least possible (§4.7); $2/\sigma^2$ for the standard deviation $\sigma$, which is orthogonal to the mean; and $1/(2\sigma^4)$ for the variance $\sigma^2$.
- **Laplace** with scale $b$, for its location: $1/b^2$, twice the bound $1/(2b^2)$ set by its variance.
- **Cauchy** with scale $\gamma$, for its location: $1/(2\gamma^2)$, finite although the variance is infinite.

The Laplace entry illustrates §4.7: at the same variance it carries twice the Gaussian's location information.

---

## 6. Curvature and radius

Two different curvatures appear in this subject, and the relation between curvature and radius differs between them.

**Curves.** A plane curve has curvature $1/R$, where $R$ is the radius of its osculating circle.

**Surfaces and higher-dimensional manifolds.** The Gaussian curvature of a surface is the product of its two principal curvatures, so a sphere of radius $R$ has $K = 1/R^2$. A space of constant sectional curvature $K$ has radius $R$ with $K = 1/R^2$ for the sphere and $K = -1/R^2$ for hyperbolic space. Scaling a metric by a factor $c$ divides the curvature by $c$ and multiplies the radius by $\sqrt{c}$.

The manifolds of this note, read in the second sense:

- the unit sphere of root densities with its round metric $\lVert d\phi\rVert^2$: curvature $1$, radius $1$;
- the same sphere with the Fisher–Rao metric, four times the round one: curvature $1/4$, radius $2$;
- the modes with the centroid as the only parameter, metric (F.2): flat;
- one-dimensional Gaussians with centroid and width, the Fisher–Rao metric (F.31) at $L = 1$: curvature $-1/2$, radius $\sqrt2$;
- isotropic Gaussians in $L$ dimensions with centroid and width, the Fisher–Rao metric (F.32): curvature $-1/(2L)$, radius $\sqrt{2L}$, which is 39.2 at $L = 768$;
- the same family with the metric the overlap distance induces, a quarter of Fisher–Rao: curvature $-2/L$ (OD 7.8), radius $\sqrt{L/2}$, which is 19.6 at $L = 768$.

The radius-2 sphere is why the ambient Fisher–Rao distance of §1.2 is $2\theta_{ab}$: arc length on a sphere of radius $R$ is $R\theta$.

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

Three models with one parameter, each examined at $\vartheta = 0$:

- $\mathcal{N}(\vartheta, 1)$ has $\mathcal{I}(\vartheta) = 1$, nonsingular and regular at $0$. It is locally identifiable.
- $\mathcal{N}(\vartheta^2, 1)$ has $\mathcal{I}(\vartheta) = 4\vartheta^2$, singular at $0$, which is not a regular point. It is not locally identifiable there: $\vartheta$ and $-\vartheta$ give the same distribution.
- $\mathcal{N}(\vartheta^3, 1)$ has $\mathcal{I}(\vartheta) = 9\vartheta^4$, singular at $0$, which is not a regular point. It is locally identifiable there, because $\vartheta^3$ is injective.

The last two models have the same Fisher behaviour at the origin, zero with the rank jumping from one, and opposite answers. For $\mathcal{N}(\vartheta^3, 1)$ the divergence from the origin is $\vartheta^6/2$, positive but invisible to the quadratic term (F.11). This is why the regular-point hypothesis cannot be dropped.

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

In the modes (SP 1.3) the covariance is frozen at $C = \sigma^2 \mathbf{1}\_L$ and the parameter is the centroid. The shape term drops out and $\partial_i\mu = e_i$, so

$$
\mathcal{I}(\mu) = \frac{1}{\sigma^2}\mathbf{1}_L = 8\kappa^2 \mathbf{1}_L. \qquad (F.2a)
$$

This is the Gaussian location row of §5. The matrix does not depend on $\mu$: the geometry is flat, its geodesics are straight lines in $\Sigma$, and the line element is (F.2).

Two readings of (F.2a) follow from §4.

- **Cramér–Rao.** One draw from a type's density pins its centroid to within covariance $\sigma^2\mathbf{1}\_L$, and $n$ draws to within $\sigma^2\mathbf{1}\_L/n$. This is the precise sense of the single-particle note's phrase "the resolution its well sets" (SP §1.2).
- **Distinguishability.** With equal priors, the best classifier of a single draw from one of two modes errs with probability $\Phi(-d_\Sigma/(2\sigma))$, where $\Phi$ is the standard normal distribution function. This depends only on the intrinsic Fisher–Rao distance $ds = d_\Sigma/\sigma$, as $\Phi(-ds/2)$. The Bhattacharyya bound gives the weaker but general statement that the error is at most $\tfrac12 \mathrm{BC}$.

### 8.3 Three faces of one matrix

**Score.** The score of the location family is $(x - \mu)/\sigma^2$, and its covariance is $\sigma^2\mathbf{1}\_L/\sigma^4$, which is (F.2a).

**Hermite tangent vectors.** By (F.10) the Fisher information is four times the Gram matrix of the tangent vectors of the mode family. (SP 2.3) gives these tangent vectors: $\partial_\mu\phi_v = \psi_1/(2\sigma)$ in one dimension, with $\psi_1$ the first-order Hermite function centred on the mode, so $\mathcal{I} = 4 \cdot 1/(4\sigma^2) = 1/\sigma^2$. Moving a centroid excites the first-order Hermite function along the direction of motion, and the Fisher information measures how strongly.

**Gram kernel.** Differentiating the overlap kernel once in each argument also gives the Fisher information:

$$
\mathcal{I}_{ij}(\mu) = 4 \frac{\partial^2}{\partial a_i \partial b_j}\langle\phi_a, \phi_b\rangle \Big|_{a = b = \mu}. \qquad (F.10a)
$$

With (SP 1.4) the mixed derivative at the diagonal is $2\kappa^2\delta_{ij}$, which is the metric the overlap distance induces on centroid space (OD 6.3), and four times it is $8\kappa^2\delta_{ij}$. The Gram matrix $G_{vw}$ of overlaps between modes, which SP §5 uses in the commutator of creation and annihilation operators, and the Fisher metric are therefore one structure: the Fisher metric is the curvature of the Gram kernel along its diagonal.

### 8.4 Worked example: the toy vocabulary

For the toy vocabulary with $\sigma = 0.25$, so that $\kappa^2 = 2$ and $x^{\ast} = 0.5$, the Fisher information is $16 \cdot \mathbf{1}\_2$. The table gives, for each pair, the distance $d$ between the centroids, the chord $d_{\mathrm{ov}}$, the angle $\theta_{ab}$ in radians, the ambient and intrinsic Fisher–Rao distances $2\theta_{ab}$ and $d/\sigma$, and the error of the best classifier of a single draw (§8.2):

| pair | distance | chord | angle, in radians | ambient Fisher–Rao | intrinsic Fisher–Rao | Bayes error |
|---|---|---|---|---|---|---|
| cat–kitten | 0.112 | 0.222 | 0.223 | 0.445 | 0.447 | 41.2% |
| kitten–tax | 1.235 | 1.380 | 1.523 | 3.047 | 4.940 | 0.68% |
| cat–tax | 1.320 | 1.392 | 1.540 | 3.080 | 5.280 | 0.41% |

Three observations.

- **The ordering (F.3) holds row by row.** For cat–tax the chord is 1.392, the great-circle angle 1.540 and the path length within the family $d/x^{\ast} = 2.64$. The ambient and intrinsic Fisher–Rao distances agree to 0.4% for cat–kitten and differ by more than 40% for the far pairs.
- **"The same state, to within what the well can resolve" becomes a number.** A single draw from cat or kitten is classified correctly only 59% of the time, close to a coin flip, against more than 99.5% for cat–tax. By Cramér–Rao a single draw locates a centroid only to within $\sigma = 0.25$, more than twice the cat–kitten separation.
- **The condition number of SP §2.3 is a Fisher–Rao quantity.** SP §2.3 gives the condition number of a two-mode Gram matrix as $(1+c)/(1-c)$, approximately $2/(\kappa^2 d^2)$. Since $\kappa^2 d^2 = ds_{\mathrm{FR}}^2/8$ by (F.2), this is

$$
\mathrm{cond}(G) \approx \frac{16}{ds_{\mathrm{FR}}^2}. \qquad (F.10b)
$$

For cat–kitten, $ds_{\mathrm{FR}}^2 = 0.2$ and the formula gives 80.0, the value quoted in SP §2.3. The approximation requires $ds_{\mathrm{FR}} \ll 1$ and does not apply to the far pairs.

### 8.5 Freeing the width: hyperbolic geometry

Let each mode also carry its width, with parameter $(\mu, \sigma)$ and $C = \sigma^2\mathbf{1}\_L$. Then $\partial_\sigma C = 2\sigma\mathbf{1}\_L$, the shape term of (F.30) is $\tfrac12 \mathrm{tr}((2/\sigma)^2 \mathbf{1}\_L) = 2L/\sigma^2$, and the matrix is block diagonal:

$$
\mathcal{I}(\mu, \sigma) = \begin{pmatrix} \sigma^{-2}\mathbf{1}_L & 0 \cr 0 & 2L\sigma^{-2} \end{pmatrix}. \qquad (F.31)
$$

In the well's shape parameter $\kappa$, the relation $\sigma = 1/(2\sqrt2\kappa)$ gives $d\sigma/\sigma = -d\kappa/\kappa$, so the width entry is $2L/\kappa^2$ and the centroid entry is $8\kappa^2$.

The block-diagonal form is (SP 2.3) again. The width derivative $\partial_\sigma\phi$ is a sum of second-order Hermite functions, orthogonal to the first-order functions excited by a shift. In $L$ dimensions an isotropic widening excites the second-order function along every axis, with squared norm $L/(2\sigma^2)$, and four times that is the entry $2L/\sigma^2$.

The line element

$$
ds_{\mathrm{FR}}^2 = \frac{\lVert d\mu\rVert^2 + 2L d\sigma^2}{\sigma^2} \qquad (F.32)
$$

is (OD 7.6). The overlap-distance note shows that it is $2L$ times the upper half-space model of hyperbolic space of dimension $L + 1$ (OD §7.4), so its sectional curvature is $-1/(2L)$ and its radius $\sqrt{2L}$ (§6 above). The geodesic distance has the closed form

$$
d_{\mathrm{FR}} = \sqrt{2L} \mathrm{arccosh}\Big(1 + \frac{\lVert\mu_1 - \mu_2\rVert^2/(2L) + (\sigma_1 - \sigma_2)^2}{2\sigma_1\sigma_2}\Big). \qquad (F.33)
$$

**A third Fisher–Rao distance between two modes.** With the widths free, the geodesic between two modes of equal width may pass through modes of larger width, which are cheaper to move. This gives a distance between the fixed-width intrinsic distance $d/\sigma$ and the ambient distance $2\theta_{ab}$. The table compares the ambient distance, the free-width distance (F.33) in $L = 2$ and in $L = 768$ dimensions, and the fixed-width distance, for two toy pairs and two separations in inflection radii. The $L = 768$ column places the same separations, measured in widths, in a space of that dimension:

| pair or separation | ambient | free width, 2 dimensions | free width, 768 dimensions | fixed width |
|---|---|---|---|---|
| cat–kitten | 0.445 | 0.446 | 0.447 | 0.447 |
| cat–tax | 3.080 | 4.362 | 5.276 | 5.280 |
| 1 inflection radius | 1.838 | 1.925 | 2.000 | 2 |
| 4 inflection radii | 3.141 | 5.775 | 7.986 | 8 |

In high dimension the free-width geodesic hugs the fixed-width slice, because width is the expensive direction: a relative width change $\varepsilon$ costs $ds^2 = 2L\varepsilon^2$, since every one of the $L$ axes registers it.

**Orthogonality of centroid and width.** By (F.14) the vanishing off-diagonal block means that the centroid of a mode can be estimated as well with an unknown width as with a known one, to first order.

### 8.6 Heterogeneous widths in high dimension

The overlap-distance note derives the overlap of two co-located isotropic modes with different widths (OD 7.3) and its high-dimensional behaviour (OD 7.5). The Fisher information explains (OD 7.5) directly. For a relative width difference $\varepsilon$, (F.32) gives $ds_{\mathrm{FR}}^2 = 2L\varepsilon^2$, and to leading order $\mathrm{BC} \approx 1 - ds_{\mathrm{FR}}^2/8$, so

$$
\ln \mathrm{BC} \approx -\frac{L\varepsilon^2}{4}, \qquad (F.34)
$$

which is (OD 7.5). The table gives the exact prefactor $(2r/(1+r^2))^{L/2}$, with width ratio $r = 1 + \varepsilon$, by dimension $L$ (rows) and relative width difference $\varepsilon$ (columns), extending the table of OD §7.3 to small mismatches:

| dimension | 1% | 5% | 10% | 20% |
|---|---|---|---|---|
| 2 | 0.99995 | 0.9988 | 0.9955 | 0.984 |
| 64 | 0.998 | 0.963 | 0.865 | 0.589 |
| 384 | 0.990 | 0.796 | 0.419 | 0.042 |
| 768 | 0.981 | 0.633 | 0.175 | 0.0018 |
| 1024 | 0.975 | 0.544 | 0.098 | 0.0002 |

At $L = 768$, two modes at the same centroid whose widths differ by 1% overlap at 0.981, about as little as cat and kitten (0.975). Width agreement is the most sensitive coordinate of the mode geometry.

**What this means for the overlap formula.** The modes (SP 1.3) give every type one common width $\sigma$, and that is what lets (SP 1.4a) hold with no dimension-dependent prefactor. The book, however, derives each type's $\kappa$ from its own scaled feasibility ellipsoid, and the Poisson-mode banks of the trained models carry a width $\kappa_v$ per mode. Where $\kappa$ varies by type, the prefactor of (OD 7.3) returns and at realistic $L$ dominates the overlap (SP 1.4). The identity between the overlap and one minus the normalized well potential, $1 - V/(m\upsilon^2)$, then holds only between modes of equal width. This is the single-particle counterpart of OD §9.6, and the single-particle note states the restriction after (SP 1.4a).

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

isotropic except for a discount along the $r$ directions spanned by $U$. If the low-rank matcher of the trained models (SP §1.3) has this form, (F.36) is its Fisher geometry; whether the implemented parametrization has it has not been checked here.

**The rotational null space.** If $U$ itself is a parameter, then for any skew-symmetric $r \times r$ matrix $A$ the perturbation $\delta U = UA$ changes the covariance by $U(A + A^\top)U^\top = 0$. By §7.6, the Fisher matrix in $U$ therefore has a kernel of dimension at least $r(r-1)/2$ at every point, and exactly that when $U$ has full column rank and $r \lt L$. The rank is constant, so every point is regular, and by Rothenberg's theorem the orbits $U \mapsto UQ$ with $Q$ orthogonal are unidentifiable. This is the rotation problem of factor analysis (Anderson and Rubin, 1956). Only $UU^\top$ is identified. The distribution is unaffected, but any analysis that reads the columns of $U$ as meaningful directions, or preconditions with $\mathcal{I}^{-1}$, must work modulo rotations, use a pseudo-inverse, or parametrize $UU^\top$ directly.

**The shape term in general.** With the covariance free, the shape part of (F.30) is the affine-invariant metric $ds^2 = \tfrac12 \mathrm{tr}\big((C^{-1}dC)^2\big)$ on positive definite matrices, a space of non-positive curvature. It is the natural setting for the anisotropic overlap (OD 7.2).

### 8.8 Multi-well banks and mixture singularities

A finite Gaussian mixture fails identifiability in two distinct ways.

- **Label switching.** Permuting components leaves the distribution unchanged. The permuted parameters are isolated points, so this is a failure of global identifiability only (§7.7).
- **Merging.** When two components coincide in centroid and width, the derivative with respect to their mixing weight vanishes and their centroid derivatives become proportional, so the Fisher rank drops. These are non-regular points: the model there is singular in the sense of Watanabe (2009), meaning that the Fisher matrix degenerates and the usual asymptotics such as (F.18) fail, and Rothenberg's theorem says nothing. Estimation degrades; for over-fitted mixtures the best achievable rate for the mixing distribution falls to $n^{-1/4}$ (Chen, 1995).

**For the framework.** If two entries of a learned bank, such as two wells of the learned potential $V_\theta$ in one context, or two Poisson-mode centres `pm_mu` with their widths, collapse onto the same centre and width, the model sits at such a singularity, and only the sum of their weights or occupations is identified. The smallest eigenvalue of the bank's Fisher block, or more cheaply the largest pairwise overlap (SP 1.4) within the bank, is a direct diagnostic of collapse.

### 8.9 The Fock level: Poisson occupations

The square-root construction reappears one level up. By SP §7.2 the Doi–Peliti coherent states are Poisson distributions, and a Poisson rate $\lambda_v$ has Fisher information $1/\lambda_v$, so

$$
ds^2 = \frac{d\lambda_v^2}{\lambda_v} = 4\big(d\sqrt{\lambda_v}\big)^2. \qquad (F.37)
$$

In the root coordinates $\sqrt{\lambda_v}$ the occupation geometry is flat, with the same factor four as (SP 1.2b). For independent modes the Fisher matrix is diagonal with entries $1/\lambda_v$. The Poisson family is exponential, so the observed occupation count is an unbiased estimator of $\lambda_v$ that attains the Cramér–Rao bound exactly (§4.1). The single-particle space and the Doi–Peliti states share their information geometry, not only their formalism.

### 8.10 Why Gaussian modes: the least informative location family

By (F.25), among all mode shapes with covariance $\sigma^2\mathbf{1}\_L$ the Gaussian has the smallest location Fisher information, $\sigma^{-2}\mathbf{1}\_L$. Since $\mathrm{BC} \approx 1 - ds_{\mathrm{FR}}^2/8$ for nearby modes, Gaussian modes are, to second order in the separation, the least distinguishable and the most overlapping shapes of a given spread. They represent type-level uncertainty without claiming more resolution than the spread supports.

This is a second justification for the modes (SP 1.3), independent of the calibration $\sigma = x^{\ast}/2$ of (SP 1.4b). The calibration fixes the width from the well; the extremal property fixes the shape from the width.

### 8.11 Two kinds of linear independence and the Gram eigenvalue

SP §2.3 observes that the modes $\lbrace\phi_v\rbrace$ are linearly independent because the Gaussian kernel is strictly positive definite. That is independence across types: it fixes $\dim\mathcal{H}$ and is governed by the Gram matrix $G$. Section 7 concerns independence of the tangent vectors $\lbrace\partial_i\phi\rbrace$ at a single mode, governed by $\mathcal{I}$. The two meet in the near-synonym limit.

Take two modes at $a$ and $b = a + d u$ with $u$ a unit vector and overlap $c$. Their Gram matrix has eigenvalues $1 + c$ and $1 - c$, and the small one is

$$
1 - c = \tfrac12 \lVert\phi_a - \phi_b\rVert^2 \approx \kappa^2 d^2 = \tfrac18 ds_{\mathrm{FR}}^2. \qquad (F.38)
$$

The corresponding normalized function, $(\phi_b - \phi_a)/\lVert\phi_b - \phi_a\rVert$, tends to the normalized tangent vector, which by (SP 2.3) is the first-order Hermite function along $u$. As two types approach each other their pair of states degenerates into one state and one tangent direction, and how close the Gram matrix is to singular is measured by the Fisher–Rao distance between them. At $d = 0$ the two types are literally unidentifiable from their modes, the type-level version of the merging singularity of §8.8.

**The coreference tolerance is a Fisher–Rao resolution.** The overlap-distance note regularizes the number operator with $(G + \varepsilon\mathbf{1})^{-1}$ and reads $\varepsilon$ as a coreference tolerance (OD 9.5). By (F.38), two modes are counted as one when $1 - c$ falls below $\varepsilon$, that is, when

$$
ds_{\mathrm{FR}} \lesssim \sqrt{8\varepsilon}, \qquad d_\Sigma \lesssim \frac{\sqrt{\varepsilon}}{\kappa}. \qquad (F.39)
$$

---

## 9. Scope: the mode family is not the language model

Everything in this note is the Fisher information of the mode family, a statement about the type-level construction of SP §1.3, which the single-particle note keeps separate from the trained models. It is not the Fisher information of a language model's predictive distribution over the next token. That is the matrix a natural-gradient optimizer, one that multiplies the loss gradient by the inverse Fisher matrix, would use to train a Fock-PARFLM model. The two coincide only if the training loss is a likelihood of the mode densities themselves.

Where the mode-family geometry is wanted as a preconditioner, for instance for a learned bank of centres with per-mode widths, (F.31) gives the natural-gradient steps directly: the centroid gradient of mode $v$ is multiplied by $\sigma_v^2 = 1/(8\kappa_v^2)$, and the gradient in $\kappa_v$ by $\kappa_v^2/(2L)$. Whether this helps depends on how the bank enters the loss, which has not been examined here.

The dictionary of the single-particle note (SP §8) gives the Fisher reading of each object treated here in one line.

---

## 10. Numerical checks

The following were verified numerically by one-dimensional quadrature on a fine grid, with $\sigma = 0.7$ and $\mu = 0.3$ unless stated otherwise:

- the centroid and width entries of (F.31) for $L = 1$, $1/\sigma^2$ and $2/\sigma^2$, and the vanishing of the cross term, both from the score (F.7) and from the root-density form (F.10);
- the norms of the tangent vectors (SP 2.3), $1/(2\sigma)$ and $1/(\sqrt2\sigma)$;
- the Gram-kernel identity (F.10a), by finite differences of the overlap integral;
- the Laplace, Cauchy and Poisson entries of §5;
- the closed form (F.33) against its small-displacement limits, pure translation and pure widening.

The tables of §1.2, §8.4, §8.5 and §8.6 were computed from (SP 1.4), (F.33) and (OD 7.3) and the toy vocabulary. The remainder formula (A.10) was checked on $\mathcal{N}(0, \vartheta^2)$ against the closed-form overlap (§A.3). This file passes `_ghlint.py` with no hits, and every math span parses under KaTeX in strict mode.

---

## 11. References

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

---

## Appendix A. Derivation of the root-density form and its remainder

This appendix derives (SP 1.2b) and its matrix form (F.10) step by step, computes the remainder of (SP 1.2b) exactly, and gives a second route through the overlap. The family $p_\vartheta$, with $\vartheta \in \mathbb{R}^k$, satisfies the conditions of §2.1; §A.5 says how much of them the argument needs. The root densities $\phi_\vartheta = \sqrt{p_\vartheta}$ lie in $L^2(\Sigma)$, whose inner product and norm are used throughout, and $v = d\vartheta$ is a step in the parameter. Every root density is a unit vector, $\lVert\phi_\vartheta\rVert^2 = \int p_\vartheta dx = 1$, and the score $s_\vartheta$ of (F.5) has mean zero by (F.6).

**The root-density map.** Write $F : \vartheta \mapsto \phi_\vartheta = \sqrt{p_\vartheta}$ for the map from parameter space into the unit sphere of $L^2(\Sigma)$, as in §7.3. The derivation expands the **increment** of this map over a step $v$, the vector $F(\vartheta + v) - F(\vartheta) = \phi_{\vartheta+v} - \phi_\vartheta$ of $L^2(\Sigma)$; the map itself is $F$. For the modes of SP §1, parametrized by the centroid, $F$ is the map that the overlap-distance note calls an embedding (OD 6.1), and it is one in the sense of differential geometry: an immersion that is a homeomorphism onto its image. It is an immersion because its derivative is injective: the derivative along the $i$-th centroid coordinate is $\partial_i\phi_\mu$, by (A.1) the root density times half the score component $(x_i - \mu_i)/\sigma^2$, and these $L$ functions are linearly independent, which by §7.3 is the statement that the Fisher information $\sigma^{-2}\mathbf{1}\_L$ is nonsingular. It is a homeomorphism onto its image because the squared distance between two modes, $2(1 - e^{-\kappa^2 d^2})$ by (SP 1.2a) and (SP 1.4), with $d$ the distance between their centroids, is strictly increasing in $d$: distinct centroids give distinct root densities, and root densities close in $L^2(\Sigma)$ have centroids close in $\Sigma$. For a general family neither property is guaranteed. Where $\mathcal{I}$ is singular, $F$ is not an immersion (§7.3), and where the model is not identifiable, $F$ is not injective (§7.1). Nothing below uses either property, so the appendix speaks of the root-density map, not of an embedding.

### A.1 The tangent vectors

Where $p_\vartheta \gt 0$, the chain rule gives $\partial_i\sqrt{p} = \partial_i p/(2\sqrt{p})$, and writing $\partial_i p = p\partial_i\log p$,

$$
\partial_i\phi_\vartheta = \tfrac12\sqrt{p_\vartheta}\partial_i\log p_\vartheta = \tfrac12\phi_\vartheta s_{\vartheta,i}. \qquad (A.1)
$$

Each tangent vector of $F$, a partial derivative $\partial_i\phi_\vartheta$, is the root density multiplied by half a component of the score.

### A.2 The squared distance to second order

The increment of $F$ over the step $v$ has the Taylor expansion, in $L^2(\Sigma)$,

$$
\phi_{\vartheta+v} - \phi_\vartheta = A + B + O(\lVert v\rVert^3), \qquad A = \sum_i v_i\partial_i\phi_\vartheta, \qquad B = \tfrac12\sum_{i,j} v_i v_j\partial_{ij}\phi_\vartheta, \qquad (A.2)
$$

Here $A = DF(\vartheta)v$ is the derivative of $F$ applied to the step, of first order in $v$, and $B = \tfrac12 D^2F(\vartheta)[v, v]$ is half the second derivative applied to the step twice, of second order. In the square of its norm, $\lVert B\rVert^2$ and the inner product of $A$ with the third-order term are of fourth order, so

$$
\lVert\phi_{\vartheta+v} - \phi_\vartheta\rVert^2 = \lVert A\rVert^2 + 2\langle A, B\rangle + O(\lVert v\rVert^4). \qquad (A.3)
$$

The leading term is a quadratic form in $v$:

$$
\lVert A\rVert^2 = \sum_{i,j} v_i v_j g_{ij}(\vartheta), \qquad g_{ij}(\vartheta) = \langle\partial_i\phi_\vartheta, \partial_j\phi_\vartheta\rangle. \qquad (A.4)
$$

The matrix $g$ is the Gram matrix of the tangent vectors: the round metric of the unit sphere of $L^2(\Sigma)$, pulled back to parameter space. It is not the Gram matrix $G$ of §8.3 and §8.11, whose entries are inner products of the modes themselves. For the modes, $g = 2\kappa^2\mathbf{1}\_L$, the pullback metric of (OD 6.3).

Substituting (A.1) into each entry, the two factors of one half give one quarter and the two factors of $\phi_\vartheta$ give $\phi_\vartheta^2 = p_\vartheta$:

$$
g_{ij}(\vartheta) = \tfrac14\int_\Sigma p_\vartheta s_{\vartheta,i}s_{\vartheta,j} dx = \tfrac14\mathbb{E}_\vartheta\big[s_{\vartheta,i}s_{\vartheta,j}\big] = \tfrac14\mathcal{I}_{ij}(\vartheta), \qquad (A.5)
$$

by (F.7), since the score has mean zero. This is (F.10). The cross term $2\langle A, B\rangle$ in (A.3) is cubic in $v$, so

$$
\lVert\phi_{\vartheta+v} - \phi_\vartheta\rVert^2 = \tfrac14 v^\top\mathcal{I}(\vartheta)v + O(\lVert v\rVert^3), \qquad (A.6)
$$

which is (SP 1.2b). With $v = d\vartheta$ it says $ds_{\mathrm{FR}} = 2\lVert d\phi\rVert$, as in §1.1.

### A.3 The remainder, exactly

The cubic term of (A.3) has a closed form. Differentiate the entries of $g$ along $\partial_k$:

$$
\partial_k g_{ij} = \langle\partial_{ik}\phi, \partial_j\phi\rangle + \langle\partial_i\phi, \partial_{jk}\phi\rangle. \qquad (A.7)
$$

Contract with $v_i v_j v_k$ and sum over all three indices. Exchanging the names of $i$ and $j$ turns the first term into the second, so the two contribute equally:

$$
\sum_{i,j,k} v_i v_j v_k\partial_k g_{ij} = 2\sum_{i,j,k} v_i v_j v_k\langle\partial_i\phi, \partial_{jk}\phi\rangle. \qquad (A.8)
$$

By (A.2) the right side without its factor 2 is $2\langle A, B\rangle$. With (A.5),

$$
2\langle A, B\rangle = \tfrac12\sum_{i,j,k}\partial_k g_{ij} v_i v_j v_k = \tfrac18\sum_{i,j,k}\partial_k\mathcal{I}_{ij}(\vartheta) v_i v_j v_k. \qquad (A.9)
$$

This is exactly the first-order change of $\tfrac14 v^\top\mathcal{I}v$ when the Fisher information is evaluated at the midpoint of the step instead of its start. To third order, therefore,

$$
\lVert\phi_{\vartheta+v} - \phi_\vartheta\rVert^2 = \tfrac14 v^\top\mathcal{I}(\vartheta + v/2)v + O(\lVert v\rVert^4). \qquad (A.10)
$$

The whole third-order error of (SP 1.2b) comes from where $\mathcal{I}$ is evaluated. It vanishes when the Fisher information does not change along the step, and (SP 1.2b) then holds to fourth order.

**A family where it does change.** For the one-dimensional Gaussian $\mathcal{N}(0, \vartheta^2)$, with the standard deviation as parameter, $\mathcal{I}(\vartheta) = 2/\vartheta^2$ (§5). The overlap of two members has the closed form $\mathrm{BC} = \sqrt{2\vartheta_1\vartheta_2/(\vartheta_1^2 + \vartheta_2^2)}$, so (SP 1.2a) gives the exact squared distance. At $\vartheta = 0.7$, halving the step from 0.1 to 0.05 and then to 0.025 shrinks the error of (A.6) by factors of 7.7 and 7.8, approaching the 8 of a cubic error, and the error of (A.10) by factors of 13.9 and 14.9, approaching the 16 of a quartic one.

**The modes.** For the modes the Fisher information $\sigma^{-2}\mathbf{1}\_L$ does not depend on the centroid (§8.2), so the cubic term vanishes. The exact distance confirms it: by (SP 1.2a) and (SP 1.4), for a step $v$ of the centroid,

$$
\lVert\phi_{\mu+v} - \phi_\mu\rVert^2 = 2\big(1 - e^{-\kappa^2\lVert v\rVert^2}\big) = 2\kappa^2\lVert v\rVert^2 - \kappa^4\lVert v\rVert^4 + O(\lVert v\rVert^6). \qquad (A.11)
$$

The first term is $\tfrac14 \cdot 8\kappa^2\lVert v\rVert^2$, as (A.6) predicts, and the first correction is of fourth order, as (A.10) predicts. This is why the local and the exact pictures of SP §1.2 agree beyond the leading order.

### A.4 A second route through the overlap

By (SP 1.2a), the statement (A.6) is the same as an expansion of the overlap between nearby members of the family,

$$
\mathrm{BC}(p_\vartheta, p_{\vartheta+v}) = 1 - \tfrac18 v^\top\mathcal{I}(\vartheta)v + O(\lVert v\rVert^3), \qquad (A.12)
$$

which is the Hellinger case of (F.11). It also follows without expanding the squared distance. Differentiating $\langle\phi_\vartheta, \phi_\vartheta\rangle = 1$ once gives $\langle\phi_\vartheta, \partial_i\phi_\vartheta\rangle = 0$: every tangent vector is orthogonal to the state. Differentiating again,

$$
\langle\phi_\vartheta, \partial_{ij}\phi_\vartheta\rangle = -\langle\partial_i\phi_\vartheta, \partial_j\phi_\vartheta\rangle = -g_{ij}(\vartheta). \qquad (A.13)
$$

In the expansion of the overlap to second order, the first-order term vanishes by orthogonality, and by (A.13) and (A.5) the second-order term is

$$
\tfrac12\sum_{i,j} v_i v_j\langle\phi_\vartheta, \partial_{ij}\phi_\vartheta\rangle = -\tfrac12 v^\top g(\vartheta)v = -\tfrac18 v^\top\mathcal{I}(\vartheta)v,
$$

which is (A.12).

### A.5 Regularity

Formula (A.1) holds pointwise only where $p_\vartheta \gt 0$. The argument for (A.6) needs less: only that $\vartheta \mapsto \phi_\vartheta$ be differentiable as a map into $L^2(\Sigma)$, with derivative $\tfrac12\phi_\vartheta s_\vartheta$. This is Le Cam's condition of **differentiability in quadratic mean**. It is the standard sufficient condition for (SP 1.2b) with a remainder of order $o(\lVert d\vartheta\rVert^2)$, and the condition under which local asymptotic normality (F.20) holds (van der Vaart, 1998, chapter 7). The stronger remainder $O(\lVert d\vartheta\rVert^3)$ of (A.6), and the exact cubic term of (A.10), also need the second derivatives $\partial_{ij}\phi_\vartheta$ to exist in $L^2(\Sigma)$, as (A.2) assumes.
