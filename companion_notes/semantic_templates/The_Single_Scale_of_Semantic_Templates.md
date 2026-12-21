# The Single Scale of Semantic Templates

**How the calibration that ties a mode's width to its well gives the template apparatus one length, set by the dynamics, and what follows for matching, firing and creating templates**

Companion note to [Overlap Distance in the Semantic Simulation Framework](../Overlap_Distance_in_Semantic_Simulation.md) (equations (3.5) to (3.7), the calibration), [Semantic Templates as Doi–Peliti Reactions](../Semantic_Templates_as_Doi_Peliti_Reactions.md) (the threshold as a binding radius), [Implementing Semantic Templates: A Path](../Implementing_Semantic_Templates_A_Path.md) (Stages 0′ to 3), [Firing a Template: Possible Mechanisms and Their Analysis](Template_Firing_Mechanisms.md) (mechanisms F1 to F8) and [Deploying Semantic Templates](Deploying_Semantic_Templates.md) (scenarios I.3 to I.6). Written 2026-12-20. **Status: derived.** Nothing here reads a trained model; every number is computed from closed forms, and the measured numbers that appear are quoted from the notes named beside them. Section 8 proposes tests; none is a call.

---

## Contents

0. [The result at a glance](#0-the-result-at-a-glance)
1. [Notation](#1-notation)
2. [What the two equations say](#2-what-the-two-equations-say)
3. [One scale, four conventions](#3-one-scale-four-conventions)
4. [Repercussions for the template matcher](#4-repercussions-for-the-template-matcher)
5. [Repercussions for firing](#5-repercussions-for-firing)
6. [Repercussions for creating templates](#6-repercussions-for-creating-templates)
7. [What the single scale does not fix](#7-what-the-single-scale-does-not-fix)
8. [Proposed tests](#8-proposed-tests)
9. [Dictionary](#9-dictionary)
10. [References and files](#10-references-and-files)

Appendices: [A. The two quantiles in the formulas](#appendix-a-the-two-quantiles-in-the-formulas) · [B. From targets to lengths: definitions and a worked example](#appendix-b-from-targets-to-lengths-definitions-and-a-worked-example)

---

## 0. The result at a glance

The overlap-distance note calibrates the width of a semantic mode against the well that binds it, in its equations (3.6) and (3.7):

$$
\sigma = \frac{x^{\ast}}{2}, \qquad \sqrt{2}\kappa = \frac{1}{x^{\ast}}.
$$

Here $\sigma$ is the width of a type's mode, $\kappa$ is the shape parameter of its Gaussian well, and $x^{\ast}$ is the well's inflection radius. The two equations say that the framework has **one length per well, $x^{\ast}$**, and that this length is fixed by the dynamics, not chosen for the matcher. This note works out what that means for the template apparatus. In brief:

- **Every scale a template needs is a multiple of $x^{\ast}$** (§2, §4, §5). The threshold is a binding radius, the reach of a cloud is a radius, the sharpness of the firing gate is a width, the separation a bank needs between templates is a distance, and the dwell a probe must show before it counts as captured is measured in periods of the well. Each is $x^{\ast}$ times a number fixed by a target (a false-fire rate, a detection rate, a share of a cloud to keep, a gate width, a number of periods) and by the matching dimension, never by a free bandwidth, that is, a length chosen by hand. Appendix B defines these terms and works one template through from targets to lengths; Appendix A defines the two quantiles the formulas use. *Derived.*
- **The slope of the overlap is the well's force, and the overlap is the share of the well's depth a particle still has to climb to escape** (§2.4). From these two identities, the gradient that trains a template's centre is proportional to the force of the template's well, and a threshold on the overlap is the capture condition for a probe of fixed kinetic energy. Firing by overlap (F1, F6) and firing by capture (F7) become one rule (§5.4). *Derived.*
- **A natural threshold exists:** $\Theta^{\ast} = e^{-1/2} \approx 0.607$, the overlap at one inflection radius. There the training signal on the template is largest, the gate is sharpest for a given inverse temperature, and the template's boundary sits where its well pulls hardest (§5.1). *Derived.*
- **The template notes use two different "widths", a factor of 2 apart** (§3). The geometry matcher measures distances in cloud widths, $\sigma$; the well frame measures them in well widths, which are inflection radii, $x^{\ast} = 2\sigma$. Every conversion between the two families of notes has to carry that factor. *Derived from the definitions in the code and the notes.*
- **The calibration holds direction by direction; in $n$ matching dimensions a cloud's own members sit at about $\sqrt{n}/2$ inflection radii** (§2.6, §4.2). This one fact explains why an isotropic matcher in 384 dimensions cannot grade, why rank-8 and rank-16 matchers can, and what the Stage 0′ width rule actually sets. *Derived.*
- **Installing, placing and admitting templates all get a rule from the same length** (§6): the width of an installed template well, the minimum displacement of a template's product from its matcher (beyond which the template cannot re-trigger itself and run away), the largest overlap a new template may have with the bank, and the width a created particle must carry. *Derived.*
- **The scale is not free, and it costs something** (§4.3, §7). A selective matcher needs a small $x^{\ast}$, and a small $x^{\ast}$ is a stiff well: the harmonic frequency is $\upsilon/x^{\ast}$. Selectivity is paid in stiffness.

![The single scale: well, force, overlap and membership against distance; the calibrated mode over its well](../figures/single_scale/ss_scale.png)

**Figure 1.** (a) Against centroid distance in inflection radii: the normalised well potential, the overlap of two calibrated modes (one minus the first), the restoring force (scaled to its peak) and the density membership weight (the overlap to the fourth power, §3.3). At one inflection radius the force peaks, the overlap is steepest, and the overlap is $e^{-1/2} = 0.607$. (b) One direction: the well profile, a calibrated mode density of width $x^{\ast}/2$ and its root density; 95.4% of the mode lies inside $x^{\ast}$.

```mermaid
flowchart TB
    XS["inflection radius<br>one length per well, set by the dynamics"]
    M1["mode width<br>half the inflection radius"]
    M2["binding radius<br>fixed by the threshold"]
    M3["reach of a cloud<br>grows with the matching dimension"]
    M4["template space metric<br>and coreference tolerance"]
    F1["gate sharpness<br>beta measured in inflection radii"]
    F2["firing as capture<br>kinetic energy below the overlap"]
    F3["dwell time and window<br>one over the harmonic frequency"]
    F4["separation from rivals<br>from the operating point"]
    C1["width of an installed well<br>from the cloud spread"]
    C2["placement of a product<br>beyond twice the binding radius"]
    C3["admission to the bank<br>an overlap ceiling"]
    C4["width carried by created particles<br>the bank's own"]
    subgraph MATCH [Matching]
        M1
        M2
        M3
        M4
    end
    subgraph FIRE [Firing]
        F1
        F2
        F3
        F4
    end
    subgraph CREATE [Creation]
        C1
        C2
        C3
        C4
    end
    XS --> M1
    XS --> M2
    XS --> M3
    XS --> M4
    XS --> F1
    XS --> F2
    XS --> F3
    XS --> F4
    XS --> C1
    XS --> C2
    XS --> C3
    XS --> C4
```

**Figure 2.** What the single scale sets, grouped by the three parts of the apparatus. Each box is a section of this note: matching §4, firing §5, creation §6.

---

## 1. Notation

The symbols follow the overlap-distance note and the template notes. Where two notes use one letter for different things, this note picks one meaning and says so.

- **Semantic space** is $\Sigma = (\mathbb{R}^L, d_\Sigma)$, with $L$ the model width.
- **The well** of a type is $V(x) = m\upsilon^2\left(1 - e^{-\kappa^2 x^2}\right)$, the book's Gaussian inverse semantic energy well, with $x$ the displacement from the centre of the ensemble the well binds. In the book an **ensemble** is a group of semantic properties bound around a common, mass-weighted centre; a semantic particle is such an ensemble of properties, so in the single-particle setting the ensemble is the particle's own constituents, not a collection of particles or of templates. The mass of the bound property is $m$ (the book writes $\mathfrak{m}$). Its **asymptotic velocity** is $\upsilon = \sqrt{E_t/m}$ (the Greek letter upsilon), where $E_t$ is the total net energy of the ensemble, so the depth $m\upsilon^2 = E_t$ is the same for every property of one ensemble whatever its mass. The book also sets $\kappa = f/\upsilon$, with $f$ a normalisation constant of the dimension of a semantic frequency (§2.2). The normalised well potential is $\bar{V} = V/(m\upsilon^2)$.
- **The inflection radius** is $x^{\ast} = 1/(\kappa\sqrt{2})$, where $V''(x^{\ast}) = 0$ (overlap-distance note (2.3)).
- **The force** is $F(x) = -V'(x)$, the restoring force toward the centre.
- **A mode** is the root density $\phi_v = \sqrt{p_v}$ of a Gaussian $p_v = \mathcal{N}(\mu_v, \sigma^2\mathbf{1}\_L)$, with centroid $\mu_v$ and width $\sigma$.
- **The overlap** of two modes is the Bhattacharyya coefficient $\mathrm{BC} = \langle \phi_a, \phi_b \rangle$. The trained models compute the same kernel with the token's state in place of one centroid, $e^{-\kappa^2 \lVert h - \mu \rVert^2}$, which treats the token as the centre of a cloud of the standard width (Doi–Peliti note §3.3).
- **The distance** $d$ is a centroid separation, $d = \lVert \mu_a - \mu_b \rVert$, or the distance from a token's state $h$ to a template's centre.
- **The matching dimension** $n$ is the dimension of the subspace in which a matcher compares states, not the number of properties in an ensemble (Appendix A.6): 10 for the geometry matcher's clouds, 8 or 16 for the low-rank Poisson-mode matcher, $L$ for an isotropic mode. The geometry-matcher notes call this $d$; this note keeps $d$ for distance.
- **A template** $\mathcal{T}$ has a matcher cloud with centre $\mu_\mathcal{T}$, a threshold $\Theta$ on the overlap, a firing rate $r_\mathcal{T} = r_0 \sigma_{\mathrm{s}}(\beta(\mathrm{BC} - \Theta))$ with rate scale $r_0$, inverse temperature $\beta$ and logistic function $\sigma_{\mathrm{s}}$ (written with a subscript to keep it apart from the width $\sigma$), and a placement displacement $\delta_\mathcal{T}$ for what it creates (implementation path §4.3).
- **The binding radius** $r_\Theta$ is the distance inside which the overlap exceeds $\Theta$ (§4.1).
- **Kinetic energy** of a probe of speed $v$ is $K = \tfrac12 m v^2$.
- **The operating point** of a template is a pair of rates: the false-fire rate $\alpha$, the share of its hardest rival's instances on which it fires, and the detection rate $\delta$, the share of true instances on which it fires. The symbols are those of the firing note (§3.2); $\delta$ without a subscript is never the placement displacement $\delta_\mathcal{T}$.
- **Two quantiles.** $\chi^2_n(q)$ is the $q$-quantile of the chi-square distribution with $n$ degrees of freedom, and $z_p = \Phi^{-1}(p)$ is the $p$-quantile of the standard normal distribution, whose distribution function is $\Phi$. Appendix A defines both, with examples.

Equations of other notes are cited with the note's name, as in "overlap-distance note (3.6)". New equations are numbered (S.1), (S.2), and so on.

---

## 2. What the two equations say

### 2.1 Equation (3.5) is a matching condition

Two modes of width $\sigma$ at centroid distance $d$ overlap as a Gaussian in $d$, and the well profile is a Gaussian in the displacement:

$$
\mathrm{BC}(d) = e^{-d^2/(8\sigma^2)}, \qquad 1 - \bar{V}(d) = e^{-\kappa^2 d^2}.
$$

The two functions coincide for every $d$ exactly when the exponents agree, $8\sigma^2\kappa^2 = 1$, which is overlap-distance note (3.5). With $x^{\ast} = 1/(\kappa\sqrt2)$ that is (3.6), $\sigma = x^{\ast}/2$, and (3.7) is the same statement solved for $\kappa$. The coincidence is what makes the overlap identity of overlap-distance note (3.4) exact rather than approximate:

$$
\mathrm{BC}(d) = 1 - \frac{V(d)}{m\upsilon^2} = e^{-d^2/(2 (x^{\ast})^2)}. \qquad (S.1)
$$

The last form, written in the inflection radius alone, is the one this note uses throughout.

### 2.2 What the inflection radius is in the dynamics

The restoring force is $F(x) = -2m\upsilon^2\kappa^2 x e^{-\kappa^2 x^2}$. Its magnitude rises linearly near the centre, peaks where $V''$ vanishes, and decays beyond. So **$x^{\ast}$ is the radius of maximum restoring force**: the edge of the harmonic core, inside which the well is a spring and beyond which the particle is increasingly free (overlap-distance note §2). The peak force is

$$
\lvert F \rvert_{\max} = \lvert F(x^{\ast}) \rvert = \frac{m\upsilon^2 e^{-1/2}}{x^{\ast}}.
$$

Equation (3.6) then says that **a type's semantic resolution is half the radius at which its well pulls hardest**. Along any one direction, 95.4% of a calibrated mode lies inside that radius (the share of a normal law within two standard deviations).

The harmonic frequency of the well, $\omega^2 = 2\upsilon^2\kappa^2$ (overlap-distance note (2.4)), becomes with (3.7)

$$
\omega = \sqrt{2}\upsilon\kappa = \frac{\upsilon}{x^{\ast}}. \qquad (S.2)
$$

The natural time of the well is the time a property moving at its asymptotic velocity takes to cross one inflection radius. With the book's $\kappa = f/\upsilon$ the two factors separate: the frequency is $\omega = \sqrt{2}f$, set by the normalisation constant alone, and the length is $x^{\ast} = \upsilon/(\sqrt{2}f)$, set by the asymptotic velocity. If $f$ is one constant for the whole model, the inflection radius grows with the ensemble's energy per unit mass, $x^{\ast} \propto \sqrt{E_t/m}$: within one ensemble a heavier property has a narrower well and a finer resolution. §4.4 and §7 return to this. In the code's convention, a well $-D e^{-q/2}$ of depth $D$ acting on a token of mass $m$, the same statement reads $\omega = \sqrt{D/m}/x^{\ast}$, since the learned depth $D$ plays the role of $m\upsilon^2 = E_t$.

### 2.3 One length, six readings

With (S.1) and (S.2), every quantity that compares two modes, or describes a mode in its well, is a function of $d/x^{\ast}$ alone.

**Overlap distance.** For nearby modes, overlap-distance note (5.5):

$$
\lVert \phi_a - \phi_b \rVert \approx \frac{d}{x^{\ast}}.
$$

**Fisher–Rao distance.** The Fisher information of the mode family is $8\kappa^2\mathbf{1}\_L = 4\mathbf{1}\_L/(x^{\ast})^2$, so the intrinsic Fisher–Rao distance between two modes, integrated along a path of modes, is

$$
s_{\mathrm{FR}} = \frac{2d}{x^{\ast}}.
$$

**Discrimination.** The best possible classifier of a single draw from one of two equal-prior modes errs with probability $\Phi(-d/(2\sigma))$, where $\Phi$ is the standard normal distribution function (Appendix A.2). With (3.6),

$$
P_{\mathrm{err}} = \Phi\left(-\frac{d}{x^{\ast}}\right). \qquad (S.3)
$$

Two types one inflection radius apart are confused 16% of the time from one draw; two inflection radii apart, 2.3%.

**Conditioning.** Two modes with overlap $c$ have a Gram matrix with eigenvalues $1 \pm c$, so its condition number is $(1+c)/(1-c)$, which for nearby modes is approximately $4 (x^{\ast})^2/d^2$.

**Time.** The well's period is $2\pi x^{\ast}/\upsilon$, by (S.2).

**Force and energy.** The next subsection.

| reading | quantity | at one inflection radius |
| --- | --- | --- |
| overlap | the Bhattacharyya coefficient | 0.607 |
| overlap distance | chord between root densities | 0.887 |
| Fisher–Rao | intrinsic distance | 2 |
| discrimination | single-draw error | 15.9% |
| conditioning | two-mode Gram matrix | 4.1 |
| force | restoring force over its peak | 1 |

### 2.4 Two identities the template notes do not use yet

**The slope of the overlap is the well's force.** Differentiating (S.1) in the distance,

$$
\frac{\partial\mathrm{BC}}{\partial d} = -\frac{V'(d)}{m\upsilon^2} = \frac{F(d)}{m\upsilon^2}. \qquad (S.4)
$$

The overlap falls fastest exactly where the well pulls hardest, at $d = x^{\ast}$, where $\mathrm{BC} = e^{-1/2}$. Any gradient that flows through an overlap is, up to the depth, the well's force.

**The overlap is the share of the well's depth a particle still has to climb to escape.** A probe at distance $d$ with kinetic energy $K$ has mechanical energy $K + V(d)$, and it can reach infinity only if that energy is at least the depth $m\upsilon^2$. Since $V(d) = m\upsilon^2(1 - \mathrm{BC}(d))$, the probe is bound exactly when

$$
\frac{K}{m\upsilon^2} \lt \mathrm{BC}(d). \qquad (S.5)
$$

In words: the overlap at a point is the largest kinetic energy, as a fraction of the depth, that a particle at that point can carry and still be held. In speeds, $v^2 \lt 2\upsilon^2 \mathrm{BC}(d)$. Friction only lowers the energy, so in a damped flow a bound probe stays bound. With thermal noise, as in the Langevin O-step, binding becomes a matter of escape rates rather than a strict condition.

### 2.5 Lengths in inflection radii are frame-free

The admissible-regions note proves that the quadratic $q_k = (h - \mu_k)^{\top} P_k (h - \mu_k)$ of a well is unchanged by any invertible affine change of coordinates applied jointly to states and wells (Proposition 1 there). In the code's convention, where a well is $-w_k e^{-q_k/2}$, the inflection radius along any ray from the centre sits at $q_k = 1$ (§3.1). So the well radius $r_k = \sqrt{q_k}$ is the distance in inflection radii, and **every length written in units of $x^{\ast}$ inherits the frame invariance**. A threshold written as a Euclidean distance does not.

The binding region of a template at threshold $\Theta$ (§4.1) is then exactly the admissible-regions note's basin of radius $\rho$,

$$
\lbrace h : \mathrm{BC} \gt \Theta \rbrace = \lbrace h : q_k \lt \rho^2 \rbrace, \qquad \rho = \sqrt{2\ln(1/\Theta)}.
$$

The Doi–Peliti note's binding radius and the admissible-regions note's basin are the same object.

### 2.6 The calibration holds per direction

Equation (3.6) compares widths along one direction. A calibrated mode in $n$ dimensions has its mass at radius about $\sqrt{n}\sigma = (\sqrt{n}/2)x^{\ast}$, so the share of the mode inside one inflection radius falls quickly with dimension:

| matching dimension | 1 | 2 | 4 | 8 | 10 | 16 | 64 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| share of a mode inside the inflection radius | 95.4% | 86.5% | 59.4% | 14.3% | 5.3% | 0.11% | 0 |

In high dimension a calibrated mode lives almost entirely outside its own well's harmonic core, where the force is already falling. This does not break the calibration, which is a statement about the overlap of two modes as a function of their centroid distance and holds in any dimension. It does change everything that compares a **point** with a cloud, which is what the trained matchers do (§4.2).

---

## 3. One scale, four conventions

### 3.1 The same Gaussian, four ways

The notes write the same Gaussian in four forms, and each puts the inflection radius in a different place.

**The book's well**, as above: $1 - \bar{V} = e^{-\kappa^2 x^2}$, with $x^{\ast} = 1/(\kappa\sqrt2)$.

**The code's well bank** ($V_\theta$, and the well frame of the template notes): a well is $-w_k e^{-q_k/2}$. Along a unit direction $e$ through the centre, $q_k = t^2 e^{\top}P_k e$ at distance $t$, so the inflection radius along $e$ and the calibrated mode covariance are

$$
x^{\ast}_e = \left(e^{\top} P_k e\right)^{-1/2}, \qquad C_{\mathrm{mode}} = \tfrac14 P_k^{-1}. \qquad (S.6)
$$

The "well width" of the admissible-regions note and the well radius $r_k = \sqrt{q_k}$ of the well frame are therefore measured in inflection radii.

**The deployment note's well** (I.3 there): $-D_k e^{-(h-\mu_k)^{\top}\Lambda_k(h-\mu_k)}$. Then $\Lambda_k$ plays the role of $\kappa^2$ direction by direction, and

$$
x^{\ast}_e = \left(2 e^{\top} \Lambda_k e\right)^{-1/2}, \qquad C_{\mathrm{mode}} = \tfrac18 \Lambda_k^{-1}. \qquad (S.7)
$$

**The geometry matcher's clouds**: in its discriminant coordinates every cloud is a unit Gaussian, $\rho_p(y) \propto e^{-\lVert y - m_p \rVert^2/2}$ (geometry matcher note §3.2). Read as a calibrated mode, its width is $\sigma = 1$ cloud width, so its inflection radius is **two cloud widths**.

### 3.2 The factor of 2 between the two families of notes

The geometry-matcher family reports distances in cloud widths, $\sigma$. The well-frame family (the admissible-regions note, the dynamics matchers, the well-frame note) reports radii in well widths, which are inflection radii, $2\sigma$. A distance of $\Delta$ cloud widths is $\Delta/2$ inflection radii. The geometry matcher's distances between template centres (geometry matcher note §5.2), re-expressed, for its four valid forms: modus ponens, modus tollens, and the two disjunctive syllogisms DS1 (the second sentence denies the first disjunct) and DS2 (it denies the second):

| pair of templates | distance in cloud widths | distance in inflection radii | single-draw confusion, (S.3) |
| --- | --- | --- | --- |
| modus tollens and DS2 | 6.0 | 3.0 | 0.13% |
| modus ponens and DS1 | 10.8 | 5.4 | about 3 in 10⁸ |
| DS1 and DS2 | 13.8 | 6.9 | about 3 in 10¹² |
| modus tollens and DS1 | 14.9 | 7.45 | below 10⁻¹³ |
| modus ponens and modus tollens | 15.9 | 7.95 | below 10⁻¹⁵ |
| modus ponens and DS2 | 16.8 | 8.4 | below 10⁻¹⁶ |

The confusion column is the geometry matcher note's own prediction (§3.4 there), written in the other unit. Nothing is new in the numbers; what is new is that they can now be compared with anything measured in a well frame, because both are in inflection radii.

![One template in two units, and four conventions calibrated](../figures/single_scale/ss_units.png)

**Figure 3.** (a) One template cloud in two dimensions, in cloud widths: one cloud width, one inflection radius (two cloud widths, a well radius of 1 in the well frame), the binding radius at threshold 0.5 (1.18 inflection radii) and the cloud's own 99% reach in two dimensions (1.52 inflection radii). (b) The book's well, the code's well and the deployment note's well, each calibrated by (S.6) or (S.7), give one curve against distance in inflection radii. The geometry matcher's density at the same centres is the fourth power of that curve (§3.3).

### 3.3 Rates and shares are overlaps, at different powers

**The well share is a depth-weighted overlap.** In the code's convention the share of well $k$ at a token is $\pi_k \propto w_k e^{-q_k/2}$ (admissible-regions note, Definition 2). Since $e^{-q_k/2}$ is the overlap of the token with the well's calibrated mode, by (S.6),

$$
\pi_k = \frac{w_k \mathrm{BC}_k}{\sum_j w_j \mathrm{BC}_j}.
$$

The share is a template rate with the depths as rate scales.

**The geometry matcher's rate is the same at the fourth power.** Its rate is a share of densities, $e^{-\lVert y - m_p \rVert^2/2}$ (geometry matcher note §3.3). With $\sigma = 1$ and $x^{\ast} = 2$, the density at distance $d$ is $e^{-2d^2/(x^{\ast})^2} = \mathrm{BC}^4$, so

$$
\lambda_\mathcal{T}(y) = \frac{\sum_{p \in \mathcal{T}} \mathrm{BC}_p^4}{\sum_q \mathrm{BC}_q^4}. \qquad (S.8)
$$

A density reading and an amplitude reading of the same clouds differ by an inverse temperature of 4. The ordering of templates is the same; the thresholds are not. For two clouds of equal weight the log-odds scale by exactly 4, so a matcher threshold $\rho$ on $\lambda$ corresponds to a share threshold $\pi$ with

$$
\ln\frac{\pi}{1-\pi} = \frac14 \ln\frac{\rho}{1-\rho}.
$$

| matcher rate threshold | 0.3 | 0.5 | 0.9 | 0.99 |
| --- | --- | --- | --- | --- |
| equivalent well share, equal depths | 0.447 | 0.5 | 0.634 | 0.759 |

This matters wherever a threshold fitted on the geometry matcher is carried into a well (Deploying I.4, F7; §6.1).

---

## 4. Repercussions for the template matcher

### 4.1 The threshold is a radius

By (S.1) the firing condition $\mathrm{BC} \gt \Theta$ is a condition on distance alone (Doi–Peliti note (3.4)):

$$
\frac{d}{x^{\ast}} \lt \sqrt{2\ln\frac{1}{\Theta}} = \frac{r_\Theta}{x^{\ast}}. \qquad (S.9)
$$

| threshold on the overlap | 0.9 | 0.607 | 0.5 | 0.2 | 0.1 | 0.031 |
| --- | --- | --- | --- | --- | --- | --- |
| binding radius, in inflection radii | 0.46 | 1.00 | 1.18 | 1.79 | 2.15 | 2.64 |

What the single scale adds to the Doi–Peliti note's table is the column at 0.607 (§5.1) and the observation that the threshold has a dynamical meaning as well as a geometric one (§5.4).

### 4.2 Matching in many dimensions

A point drawn from a template's own cloud lies at squared distance $\chi^2_n \sigma^2$ from the centre, with $\chi^2_n$ a chi-square variable with $n$ degrees of freedom (Appendix A.1). With (3.6) its distance in inflection radii and its overlap with the template are

$$
\frac{d}{x^{\ast}} = \frac{\sqrt{\chi^2_n}}{2}, \qquad \mathrm{BC} = e^{-\chi^2_n/8}. \qquad (S.10)
$$

| matching dimension | median member: radius | median member: overlap | 99% reach: radius | 99% reach: overlap |
| --- | --- | --- | --- | --- |
| 2 | 0.59 | 0.84 | 1.52 | 0.32 |
| 8 | 1.36 | 0.40 | 2.24 | 0.081 |
| 10 | 1.53 | 0.31 | 2.41 | 0.055 |
| 16 | 1.96 | 0.15 | 2.83 | 0.018 |
| 31 | 2.75 | 0.023 | 3.61 | 0.0015 |
| 64 | 3.98 | 0.00037 | 4.83 | 0.0000087 |
| 384 | 9.79 | about 10⁻²¹ | 10.62 | about 10⁻²⁵ |

(Radii in inflection radii; the radius columns are the reach (A.5) at shares 0.5 and 0.99.) Five consequences.

1. **A threshold must be chosen with the dimension in view.** A threshold of 0.5 keeps the median member of a two-dimensional cloud and loses the median member of an eight-dimensional one. In $n$ dimensions the overlap of a cloud's own typical member is about $e^{-n/8}$.
2. **The reach condition of the present firing rule is a threshold.** The geometry matcher fires only inside the 99% reach of the nearest cloud (geometry matcher note §3.3). In its ten dimensions that reach is a binding radius of 2.41 inflection radii, an overlap threshold of 0.055. The rule's second and third conditions (rate threshold and reach) are both conditions in the same unit.
3. **Why an isotropic matcher in 384 dimensions cannot grade** (implementation path, Stage 0′a). Distances concentrate: a calibrated cloud's own members sit near 9.8 inflection radii from its centre, in a narrow band of radii, where every overlap is negligible. Shrinking the width moves all tokens out of reach at once; widening it brings all of them in. The rank-8 and rank-16 matchers work because $e^{-n/8}$ is 0.37 at $n = 8$ and 0.14 at $n = 16$: a member still overlaps its template.
4. **What the Stage 0′ width rule sets.** The low-rank matcher uses $\kappa_v^2 = c_v/\bar{D}^2$, with $\bar{D}^2$ the median squared distance that the rule tracks in the subspace and $c_v$ learned, starting at 1. By (3.7) this is

$$
\frac{\bar{D}}{x^{\ast}} = \sqrt{2c_v}. \qquad (S.11)
$$

The factor $c_v$ chooses how many inflection radii the median distance spans: 1.41 at $c_v = 1$, 2 at $c_v = 2$, with overlaps at that distance of $e^{-c_v}$, 0.37 and 0.14. The rule is a recalibration of $x^{\ast}$ to the cloud, and its single number can be set from a target binding radius rather than tuned.
5. **The context wells are broad off their stiff directions.** The code caps the diagonal precision of the context bank at $2/384$ (dynamics matchers note §3.1). By (S.6) the inflection radius along any direction outside the stiff factor is then at least $\sqrt{192} \approx 13.9$ state units, and the calibrated mode at least 6.9 units wide, against layer-1 states of norm about 19.6 (Stage 0′a). Outside the stiff span these wells cannot resolve content, and a template that relies on them must live in that span.

![Where a cloud's own members sit, and the threshold that keeps them](../figures/single_scale/ss_dimension.png)

**Figure 4.** (a) The radius of a cloud's median member and of its 99% reach, in inflection radii, against the matching dimension, with the binding radii at thresholds 0.5 and 0.1. (b) The share of a cloud's own members whose overlap exceeds a threshold, for four dimensions. The dotted lines are thresholds 0.5 and 0.607.

### 4.3 Selectivity is paid in stiffness

The overlap-distance note §9.5 names a tension: the $\kappa$ that makes overlaps informative need not be the $\kappa$ the dynamics uses. The single scale removes the freedom to resolve it by decoupling, unless the calibration is abandoned. Its cost is (S.2): a matcher made $s$ times more selective, with $x^{\ast}$ divided by $s$, sits on a well whose harmonic frequency is $s$ times higher. An explicit step is stable for a harmonic mode only while $\omega\Delta t \lt 2$ (dynamics matchers note §3.1), so a selective template well is a stiff mode.

Two design rules follow. The sharp directions of a template well should lie in the subspace the integrator propagates exactly (the 16 stiffest modes of the SR2 recipe, or the span of the low-rank projection of Stage 0′), where stiffness costs nothing. And the resonance line of the training log, which reports $\omega\Delta t$, is a direct reading of $\Delta t/x^{\ast}$ times the velocity scale: it measures how selective the wells have become.

### 4.4 One scale per bank, or a price per width class

The calibration fixes $\sigma$ given $\kappa$, but nothing forces two types to share a $\kappa$. The book's $\kappa = f/\upsilon = f\sqrt{m/E_t}$ even predicts that they will not, whenever the bound properties differ in mass or their ensembles in energy (§2.2). When they do not, two co-located modes of widths $\sigma_a$ and $\sigma_b$ overlap through a prefactor (overlap-distance note §7.3):

$$
\mathrm{BC} = \left(\frac{2\sigma_a\sigma_b}{\sigma_a^2 + \sigma_b^2}\right)^{n/2} e^{-d^2/(4(\sigma_a^2 + \sigma_b^2))}. \qquad (S.12)
$$

Overlap of two modes at the same centre, by width difference and matching dimension:

| matching dimension | 5% | 10% | 20% |
| --- | --- | --- | --- |
| 2 | 0.999 | 0.996 | 0.984 |
| 8 | 0.995 | 0.982 | 0.936 |
| 16 | 0.990 | 0.964 | 0.876 |
| 64 | 0.963 | 0.865 | 0.589 |
| 384 | 0.796 | 0.419 | 0.042 |
| 768 | 0.633 | 0.175 | 0.0018 |

In the full model width a 10% width difference makes two types at the same place more distinct than cat and kitten (0.975); in a rank-8 subspace it costs only 2%. The choice is between one scale per bank, or per width class within which (S.9) holds as written, and per-type widths matched only in a low-rank subspace, where the prefactor is mild. The single-particle note's (1.4) holds as written only in the first case.

### 4.5 Hybrids and factorised templates

The hybrid note's decomposition of the squared separation (§3.3 there), $\Delta^2_{ab} = \Delta^2_a + \Delta^2_{b \cdot a}$, is in cloud widths. In inflection radii and overlaps it reads

$$
\left(\frac{d_{ab}}{x^{\ast}}\right)^2 = \left(\frac{d_a}{x^{\ast}}\right)^2 + \left(\frac{d_{b \cdot a}}{x^{\ast}}\right)^2, \qquad \mathrm{BC}_{ab} = \mathrm{BC}_a \mathrm{BC}_{b \cdot a}. \qquad (S.13)
$$

Separations add in quadrature, and overlaps multiply. For a factorised template (approach F of the hybrid note) the template's separation from a rival is the quadrature sum of the factors' separations. A twin differs from its valid form in one factor only (the restated clause for the conditional forms, the polarity for the disjunctive ones), so that factor alone must carry the whole separation the operating point demands (§5.3).

### 4.6 Template space gets a unit

The Doi–Peliti note proposes the overlap distance as the metric on template space that book Definition 8 defers. With a single scale the metric has a unit, and two quantities of the bank's Gram matrix $G$ become distances. Its conditioning for a close pair is

$$
\mathrm{cond}(G) \approx 4\left(\frac{x^{\ast}}{d}\right)^2, \qquad (S.14)
$$

80 for cat and kitten of the single-particle note's toy vocabulary, where $d/x^{\ast} = 0.224$. And the coreference tolerance $\varepsilon$ with which the overlap-distance note regularises the number operator, $(G + \varepsilon\mathbf{1})^{-1}$, counts two modes as one when $1 - c \lt \varepsilon$, that is when

$$
\frac{d}{x^{\ast}} \lt \sqrt{2\varepsilon}. \qquad (S.15)
$$

A tolerance of 0.01 merges types closer than 0.14 inflection radii.

---

## 5. Repercussions for firing

### 5.1 The gate in distance, and a natural threshold

The firing rate $r_\mathcal{T} = r_0\sigma_{\mathrm{s}}(\beta(\mathrm{BC} - \Theta))$ (Doi–Peliti note (4.4)) changes fastest at the gate, $\mathrm{BC} = \Theta$, at distance $r_\Theta$. There, by (S.4) and (S.9), the derivative of the rate with respect to the distance, and so with respect to the template's centre, has magnitude

$$
\left\lvert \frac{\partial r_\mathcal{T}}{\partial d} \right\rvert_{d = r_\Theta} = \frac{r_0\beta}{4} \frac{\lvert F(r_\Theta) \rvert}{m\upsilon^2} = \frac{r_0\beta}{4x^{\ast}} \Theta\sqrt{2\ln\frac{1}{\Theta}}. \qquad (S.16)
$$

Two readings.

- **The training signal on a template's centre is its well's force.** A probe at the gate pulls on $\mu_\mathcal{T}$ in proportion to the restoring force the template's well exerts there. Learning where a template sits is feeling where its well pulls.
- **The signal is largest at $\Theta^{\ast} = e^{-1/2} \approx 0.607$.** The factor $\Theta\sqrt{2\ln(1/\Theta)}$ peaks there, at a binding radius of exactly one inflection radius. It is 3% lower at 0.5, 32% lower at 0.9, and 65% lower at 0.1. A template whose threshold is learned is pushed by its own gradient toward a binding radius where the slope is not too small, and $\Theta^{\ast}$ is a principled starting value.

![The firing gate against distance, and the training signal at the gate against the threshold](../figures/single_scale/ss_gate.png)

**Figure 5.** (a) The firing rate over its maximum against distance, at threshold $e^{-1/2}$, for three inverse temperatures, with the 10–90% width of the gate. (b) The slope of the overlap at the gate, times $x^{\ast}$, against the threshold: the factor in (S.16). The maximum is at $e^{-1/2}$; the Doi–Peliti note's four thresholds are marked.

### 5.2 Measuring the sharpness of the gate in inflection radii

Implementing §2 shows that the gate's 10–90% width shrinks as $1/\beta$ and that the gradient vanishes as the gate sharpens, so annealing $\beta$ is the central training schedule; §8 there lists the schedule as open. In distance the 10–90% width of the gate is

$$
\Delta d_{\mathrm{gate}} \approx \frac{2\ln 9}{\beta \lvert \partial\mathrm{BC}/\partial d \rvert} = \frac{2\ln 9}{\beta\Theta\sqrt{2\ln(1/\Theta)}} x^{\ast}, \qquad (S.17)
$$

which at $\Theta^{\ast}$ is $7.25x^{\ast}/\beta$. The threshold that maximises the training signal also gives the narrowest gate for a given $\beta$. Appendix B.2 defines the sharpness of the gate and gives examples.

| inverse temperature | 10 | 30 | 72 | 300 |
| --- | --- | --- | --- | --- |
| gate width at the natural threshold, inflection radii | 0.72 | 0.24 | 0.10 | 0.024 |

The single scale turns the schedule into a statement about distance: anneal $\beta$ so that the gate width falls from about one inflection radius to a target such as one twentieth, $\beta(t) = 7.25/w(t)$ for a target width $w(t)$ in inflection radii. Since a fraction of an inflection radius is the same fraction of the resolution in every well, one schedule serves every template of the bank, whatever its $\kappa$. Implementing §8 remarks that $\beta$ and the Gumbel temperature of the routing may need to be annealed together. If the routing score is the overlap, which implementation path §3 leaves open, the two temperatures act on the same quantity and share this unit.

### 5.3 The operating point is a separation in inflection radii

The firing note's bound (§3.2 there): under the equal-variance Gaussian model, detecting a share $\delta$ of valid premises at false-fire rate $\alpha$ requires a score separation $d' = z_{1-\alpha} + z_{\delta}$ against the hardest rival, with $z_p = \Phi^{-1}(p)$ (Appendix A.2; A.3 derives the bound). Under the same model the separation of the scores equals the separation of the clouds in cloud widths, which is twice the separation in inflection radii. So

$$
\frac{d}{x^{\ast}} = \frac{z_{1-\alpha} + z_\delta}{2}, \qquad \Theta_{\mathrm{adm}} = \exp\left(-\frac{(z_{1-\alpha} + z_\delta)^2}{8}\right). \qquad (S.18)
$$

The second expression is the overlap at that separation: the largest overlap a template may have with its hardest rival. Appendix A.4 gives the conversion from scores to distance, and A.5 the limits of the bound, including the case of many rivals.

| target | separation, in inflection radii | largest overlap with the rival |
| --- | --- | --- |
| 90% detection at 1% false fires | 1.80 | 0.196 |
| 90% detection at 5% false fires | 1.46 | 0.343 |
| 90% detection at 10% false fires | 1.28 | 0.440 |
| 50% detection at 1% false fires | 1.16 | 0.508 |

Two measured readers on this scale:

- **The geometry matcher on verbatim premises** separates its closest pair of valid forms by 3.0 inflection radii (§3.2), well beyond 1.8.
- **The reader at "Therefore"** separates a valid form from its twin with an area under the ROC curve (AUROC) of 0.745 to 0.756, a score separation of about 0.95 by (A.9) (firing note §3.2), which is **0.48 inflection radii, an overlap of 0.89**. In the geometry of the single scale, a valid form and its fallacy twin read at the summary position are near-synonyms: they sit at the binding radius of a template that fires only on near-synonyms (threshold 0.9, 0.46 inflection radii, Doi–Peliti note §3.4). The firing note's conclusion that "the obstacle to firing is separation, not the rule" has a size: the twin must move by about 1.3 inflection radii more.

![The separation a template needs, and the admission ceiling of a bank](../figures/single_scale/ss_operating.png)

**Figure 6.** (a) The separation from the hardest rival needed for a detection rate, at three false-fire rates, in inflection radii, with the two measured readers. (b) The largest admissible overlap with an existing template against the false-fire rate, at three detection rates: the admission ceiling of §6.4.

### 5.4 Firing as capture

Combining (S.5) with (S.9): **a template with threshold $\Theta$ fires exactly where a probe of kinetic energy $\Theta m\upsilon^2$ would be bound by the template's well.** The threshold has a dynamical reading, the kinetic energy of a reference probe, alongside its geometric reading, the binding radius. In speeds, $\Theta = v^2/(2\upsilon^2)$.

That puts the firing note's mechanisms on one axis:

| mechanism | what decides firing | in single-scale terms |
| --- | --- | --- |
| F1, the present rule | rate above a threshold, inside the reach | overlap above a fixed threshold, inside a radius |
| F6, firing at a rate | a smooth gate on the overlap | the same threshold, as a rate |
| F7, capture by a template well | the state stays in the basin | the probe's own kinetic energy below the overlap, by (S.5) |

F1 and F6 use a fixed reference energy for every probe. F7, written with (S.5), uses the probe's own: a settled, slow particle fires further out, a fast one must come closer. The capture condition gives F7 an exact form in place of the firing note's radius and dwell test:

$$
\text{fire at } t \quad \Longleftrightarrow \quad \frac{K(t)}{m\upsilon^2} \lt \mathrm{BC}(d(t)) \quad \text{for the first time}. \qquad (S.19)
$$

With damping, the crossing is a single event, the moment the probe's energy first falls below the escape level, and the template fires once. Figure 7 simulates it.

![Firing as capture: the plane of distance and kinetic energy, and two simulated probes](../figures/single_scale/ss_capture.png)

**Figure 7.** (a) In the plane of distance and kinetic energy over depth, the bound region lies below the overlap curve. The threshold 0.5 and its binding radius of 1.18 inflection radii cut it at one point: a template at threshold 0.5 fires where a probe whose kinetic energy is half the depth is held. (b) Two probes from the same start in one Gaussian well with light damping (0.05, in units of $\upsilon/x^{\ast}$), at speeds 0.7 and 0.9 in units of $\upsilon$. The slower is captured and oscillates inside; the faster crosses the basin and leaves. (c) Their energy over depth: the captured probe crosses zero once, at the dot, which is the firing event of (S.19). A simulation of the closed-form well, not a trained model.

The firing note's caveat stands: on SR2-2B the particles move away from the well that dominates them on entry, so trained wells do not capture today. (S.19) is a design rule for a template well that is trained or installed to capture, not a description of the present wells.

### 5.5 Time: the dwell, the window and the layers

Equation (S.2) gives firing a clock. The dwell time of F7 and the window $\tau$ of F6, which the firing note lists as having "no natural length in a two-layer model", both have one:

$$
\tau \sim \frac{1}{\omega} = \frac{x^{\ast}}{\upsilon}, \qquad n_{\mathrm{steps}} \sim \frac{1}{\omega\Delta t}. \qquad (S.20)
$$

A window of one radian of the template well's oscillation is $x^{\ast}/\upsilon$, and $1/(\omega\Delta t)$ integrator steps cover it. A dwell of a fraction of a period separates a probe that is held from one that passes, as in Figure 7. When $\omega\Delta t$ is near or above 1, a single layer already spans a radian, and dwell must be read over substeps rather than layers. This is a quantitative form of the firing note's remark that "with two layers there are only two time steps". Appendix B.3 bounds how long a probe that is not captured can stay in the binding region, which sets the dwell threshold at one period.

### 5.6 The 2022 trajectory rule, calibrated

The manuscript's matching rule is the arc-length average of the template's density along the probe's path (Doi–Peliti note (1.4)), and the Doi–Peliti note observes that it is not dimensionless unless the density is replaced by a membership weight $f_p/\max f_p$. At the calibrated width that weight is

$$
\frac{f_p(d)}{\max f_p} = e^{-d^2/(2\sigma^2)} = e^{-2d^2/(x^{\ast})^2} = \mathrm{BC}(d)^4 = \left(1 - \bar{V}(d)\right)^4. \qquad (S.21)
$$

So the trajectory rule, made dimensionless, is **the arc-length average of the fourth power of one minus the normalised potential that the template's well puts on the path**. It is an energetic observable, computable from the potential along the trajectory, and it supplies the "trajectory half" of book Definition 8 that the Doi–Peliti note records as deferred (§3.2 there).

For a straight path whose closest approach to the centre is $b$, and a window of length $\ell$ centred on the closest approach,

$$
\bar{w}(b, \ell) = e^{-2b^2/(x^{\ast})^2} \sqrt{\frac{\pi}{2}} \frac{x^{\ast}}{\ell} \mathrm{erf}\left(\frac{\ell}{\sqrt2 x^{\ast}}\right). \qquad (S.22)
$$

The window length is the rule's free parameter, and the single scale sets it: windows up to about one inflection radius leave the score of a central pass near 1, while longer windows dilute it as $x^{\ast}/\ell$ (Figure 8b). That is the firing note's objection to F5, that a trajectory average dilutes a short strong signal, with a size attached. Two variants follow: the arc-length average, which is blind to speed and asks "did the path cross the template", and the time average, $\frac{1}{\tau}\int (1-\bar{V})^4 dt$, which weights slow passages more and asks "did the probe linger".

![The 2022 trajectory rule at the calibrated width](../figures/single_scale/ss_trajectory.png)

**Figure 8.** (a) The average membership weight (S.22) against the closest approach, for four window lengths. (b) The same against the window length, for three closest approaches: a window longer than about two inflection radii dilutes a central pass.

### 5.7 The admissible-region tolerances share the unit

The admissible-regions note admits a region for template search under five tolerances (Definition 6 there). Two of them are lengths in well widths, so they are inflection radii, and the single scale gives them an overlap reading.

- **Context-tame.** A well whose centre is moved by the context by a typical $s_k$ inflection radii overlaps its own mean mode at $e^{-s_k^2/2}$. A tolerance can be set as a self-overlap: self-overlap at least 0.9 is $s_k \le 0.46$, at least $\Theta^{\ast}$ is $s_k \le 1$.
- **Reproducibility horizon.** The Grönwall bound of Proposition 3 there grows as $e^{\Lambda s}$, where $\Lambda$ is the Lipschitz constant of the single-well flow, of order $\omega$ inside the harmonic core. A signature read along a trajectory is reproducible to first order in the tolerances over a depth of a few $1/\omega = x^{\ast}/\upsilon$, the same clock as (S.20).

---

## 6. Repercussions for creating templates

```mermaid
flowchart TB
    S0["candidate template<br>fitted on premises or induced in context"]
    S1["width of its cloud<br>gives the inflection radius, eq S.6 or S.7"]
    Q1{"overlap with every bank member<br>below the admission ceiling"}
    Q2{"product placed beyond<br>twice the binding radius"}
    Q3{"product graph of the bank<br>free of cycles"}
    Q4{"created particles carry<br>the bank's width"}
    OK["admit to the bank"]
    R1["reject or merge<br>with the nearest template"]
    R2["move the placement<br>or keep the rate subcritical"]
    R3["break the cycle<br>or add consumption"]
    R4["set the width<br>or match in low rank"]
    S0 --> S1
    S1 --> Q1
    Q1 -->|yes| Q2
    Q1 -->|no| R1
    Q2 -->|yes| Q3
    Q2 -->|no| R2
    Q3 -->|yes| Q4
    Q3 -->|no| R3
    Q4 -->|yes| OK
    Q4 -->|no| R4
```

**Figure 9.** The checks the single scale supplies for a template entering a bank, in the order of §6.1 to §6.4. Every test is a comparison of distances in inflection radii; none needs a bandwidth.

### 6.1 Installing a template as a well

Deploying I.3 and I.4, F7 of the firing note, and the continual-learning note's well spawning all install a template as a well, with "a width from the template cloud's spread" (Deploying I.4). The calibration makes that rule exact. For a template cloud of covariance $C$, the installed well's precision is, by (S.6) and (S.7),

$$
P = \tfrac14 C^{-1} \quad \text{for a well } -w e^{-q/2}, \qquad \Lambda = \tfrac18 C^{-1} \quad \text{for a well } -D e^{-x^{\top}\Lambda x}. \qquad (S.23)
$$

**The naive choice is four times too stiff.** Giving the well the cloud's own covariance, $P = C^{-1}$, puts the inflection radius at one cloud width instead of two. The installed well's overlap with the cloud's members is then the fourth power of the calibrated one, every binding radius halves, and the dictionary of §4.1 (threshold, radius, depth fraction) no longer holds for that well. A threshold fitted on the geometry matcher transfers to the installed well's share through (S.8), not directly.

**Depth from capture.** For the installed well to capture, by (S.5), a probe with typical kinetic energy $K$ at the binding radius, its depth $D$ must satisfy

$$
D \gt \frac{K}{\Theta}, \qquad (S.24)
$$

about $1.65K$ at the natural threshold. The width is fixed by the cloud; the depth is fixed by the kinetic energy of the probes at the layer where the well acts, which the integrator's velocities supply. The single scale does not set the depth, but it reduces it to a measurable quantity.

### 6.2 Where a product may go: the no-autocatalysis radius

A firing template creates a particle at its placement, the matched centre plus a displacement, $\mu_{\mathrm{new}} = \mu_{\mathrm{match}} + \delta_\mathcal{T}$ (implementation path §4.3). If the product lands inside the template's own binding region it can trigger the template again, and each of its products can do the same. A trigger may sit anywhere within $r_\Theta$ of the template's centre, so the product lies at least $\lVert \delta_\mathcal{T} \rVert - r_\Theta$ from the centre, and no product can re-trigger the template when

$$
\lVert \delta_\mathcal{T} \rVert \gt 2r_\Theta = 2x^{\ast}\sqrt{2\ln\frac{1}{\Theta}}. \qquad (S.25)
$$

| threshold | 0.9 | 0.607 | 0.5 | 0.2 |
| --- | --- | --- | --- | --- |
| safe placement, in inflection radii | 0.92 | 2.00 | 2.35 | 3.59 |

**Why it matters: the live count runs away.** For a catalytic template that fires at rate $r_\mathcal{T}$ on every live trigger, and products that die at rate $\lambda_{\mathrm{d}}$ (spontaneous decay or consumption), the expected live count from one trigger obeys

$$
\frac{dN}{dt} = r_\mathcal{T}(1 + N) - \lambda_{\mathrm{d}}N \quad \text{(products inside)}, \qquad \frac{dN}{dt} = r_\mathcal{T} - \lambda_{\mathrm{d}}N \quad \text{(products outside)}. \qquad (S.26)
$$

Outside, the count grows linearly without decay and saturates at $r_\mathcal{T}/\lambda_{\mathrm{d}}$ with it. Inside, it grows as $e^{(r_\mathcal{T} - \lambda_{\mathrm{d}})t}$ whenever the rate exceeds the death rate. The no-decay particle store, the arm that lifts the expressivity class (implementation path, Stage 0″), has $\lambda_{\mathrm{d}} = 0$ until consumption is built, so for it **a template placed inside twice its binding radius is always supercritical**. The deployment note's "runaway creation" challenge (I.6) has a geometric guard.

**For a bank: the product graph.** Draw an edge from template $i$ to template $j$ when a product of $i$ can trigger $j$, which, with equal thresholds, is guaranteed absent when $\lVert \mu_i + \delta_i - \mu_j \rVert \gt 2r_\Theta$. A cycle in this graph is an autocatalytic set: templates that feed each other. A bank is safe from runaway creation when its product graph has no cycle, or every cycle's total rate is below its death rate. With the single scale the graph is computable from the centres and placements alone.

![Creation: the no-autocatalysis radius, the live count, and width mismatch](../figures/single_scale/ss_creation.png)

**Figure 10.** (a) The overlap of a product with its template's matcher against the placement displacement, for a trigger at the centre and for the worst trigger inside the binding region, at threshold 0.5; beyond twice the binding radius no product re-triggers. (b) The expected live products from one trigger, by (S.26): outside the binding region the count grows linearly or saturates; inside it runs away, with or without decay at half the firing rate. (c) The overlap of two co-located modes against the matching dimension, for three width differences (§6.3).

### 6.3 What a product inherits

A created particle acts on later tokens through a well, $-e_p D_p e^{-\kappa_p^2 \lVert P_\ell(h - \mu_p) \rVert^2}$ (Deploying I.5), and later templates match it through the same overlap. If it carries the bank's $\kappa$, it is a mode of the bank's width and every rule above applies to it as written; the payload needs no width field. If it carries its own $\kappa_p$, every later comparison pays the prefactor (S.12). In the store's rank-8 subspace a 10% width difference costs 2% of overlap, which is tolerable; in the full width it would make the product a stranger to every template (Figure 10c). The single scale is what lets a product be matched by templates that never saw it created.

Its existence, set at birth to the firing strength, is in the $k_v = 0$ build the overlap itself, $e = \mathrm{BC} = 1 - \bar{V}$ (implementation path, Stage 0″): a particle's existence is the share of the template well's depth the matched token had not climbed.

### 6.4 Admission: the bank as a repulsive system

Stage 2 of the implementation path makes an admission rule a precondition for a learned bank and proposes its form, "admit a candidate when its overlap with every existing template is below a radius", without a value; the manuscript has listed repulsion between template properties as a `//TODO` since 2022. Equation (S.18) supplies the value from the operating point the bank must meet: at 90% detection and 1% false fires, **no two templates may overlap by more than 0.196, a separation of 1.8 inflection radii**.

Three ways to impose it while training a bank, all with the kernel fixed by the single scale, $G_{ij} = e^{-d_{ij}^2/(2(x^{\ast})^2)}$:

- **A hard rule at admission:** reject or merge a candidate whose largest overlap with the bank exceeds $\Theta_{\mathrm{adm}}$.
- **A hinge penalty in training:** a smooth penalty on every pair whose overlap exceeds $\Theta_{\mathrm{adm}}$, which acts as a short-range repulsion between template centres with range set by $x^{\ast}$.
- **A determinantal prior:** maximising $\log\det G$ over the bank's centres favours spread-out, well-conditioned banks (a determinantal point process with a Gaussian kernel). With the single scale the kernel's bandwidth is not a hyperparameter, and (S.14) ties the prior to the conditioning of the number operator.

**How many templates fit.** A simple construction gives a lower bound. Place templates at radius $R$ along the $2n$ signed axes of an $n$-dimensional matching subspace; every pair is at least $\sqrt2 R$ apart. If $R$ is the scale of the token cloud in that subspace, which by (S.11) is about $\sqrt{2c}x^{\ast}$ under the Stage 0′ width rule, the closest pair is $2\sqrt{c}$ inflection radii apart, and the bank meets the operating point (S.18) when

$$
c \ge \frac{(z_{1-\alpha} + z_\delta)^2}{16}. \qquad (S.27)
$$

With the quantiles of Appendix A, at 90% detection and 1% false fires that is $c \ge 0.81$: the starting value $c = 1$ admits $2n$ well-separated templates, 16 at rank 8. That is the Stage 0′ configuration's own mode count. More templates fit by packing directions more densely, at a count that grows exponentially with $n$ but whose constant the volume bounds leave uncertain; the measurement belongs to §8.

### 6.5 Induction and the template hierarchy

Implementing §5 reads Tier 2 (templates induced in context) as one level up a hierarchy: a level $k+1$ template matches configurations of level $k$ objects and creates a level $k$ template. It names three missing pieces, the first being "templates as particles: a space in which a template is a cloud with an overlap". The single scale contributes three things to that space.

- **A template at level $k$ needs a width to be matched at level $k+1$.** By (3.6) applied at level $k$, its width is half the inflection radius of the level $k$ well that would bind it. One number per level, $x^{\ast}\_k$, then sets every rule of §4 to §6.4 at that level.
- **The scale ratio is the one new parameter per level.** A level $k+1$ template must resolve configurations of level $k$ templates that are themselves spaced by at least the admission distance, $1.8x^{\ast}\_k$ at the reference operating point. Its own scale $x^{\ast}\_{k+1}$ is therefore not free relative to $x^{\ast}\_k$, and the ratio $x^{\ast}\_{k+1}/x^{\ast}\_k$ is what a renormalisation reading along the semantic-resolution axis would follow (the renormalisation-group proposal, axis C and §2.2 there). If the hierarchy is self-similar, the ratio is the same at every level. *Hypothesis.*
- **The first level-1 template is already in unit form.** The admissible-regions note proposes "this region has become stationary" as the first level-1 template. Its tolerances (§5.7) are in inflection radii, so it is a level-1 matcher whose threshold is a self-overlap at level 0.

### 6.6 A budget for creation at inference

The deployment note asks that a model which writes its own rules at inference have a budget (I.6). The single scale supplies two of its terms: the placement and product-graph conditions of §6.2, which bound runaway creation from any one template or cycle, and the admission ceiling of §6.4, which bounds how close induced templates may crowd. A third is a hypothesis. A token resolves the field of the store's particles only to about one inflection radius, so a matching subspace of extent $R$ in $n$ dimensions holds of order $(R/x^{\ast})^n$ distinguishable cells. Once the live particles far outnumber the cells, every cell is occupied and the summed field loses its contrast, which is the trivial fixed point the renormalisation-group proposal describes for the no-death store (§2.4 there). The critical count would then scale as $(2c)^{n/2}$ under the Stage 0′ rule. *Hypothesis; the proposal's first measurement can test it.*

---

## 7. What the single scale does not fix

The single scale removes free bandwidths and thresholds-as-scalars. It leaves the following open, and this note claims nothing about them.

- **The scale itself.** One $\kappa$ per well, or per width class, remains a parameter of the dynamics. Through the book's $\kappa = f/\upsilon$ it is set by the normalisation constant $f$ and by the energy per unit mass of the bound property; whether $f$ is one constant for the model, and whether the trained wells follow the predicted dependence on mass, are open. The single scale says matching must use it; it does not say what it should be. The overlap-distance note's §9.5 tension (the informative $\kappa$ against the dynamical one) is a measurement, not a theorem.
- **Whether trained models honour (3.6).** The calibration is an identification made by the framework. A trained model may learn wells whose $\kappa$ does not match the spread of the states they hold, and then every rule here is a design target rather than a description.
- **The rate scale $r_0$.** The single scale fixes where a template fires and, through $\beta$, how sharply; it says nothing about how often (implementation path §8).
- **The depth**, except through the kinetic energy of the probes (S.24).
- **The schedule of $\beta$**, beyond its unit (§5.2).
- **The stoichiometry and the pairing of matcher with inference structure** (implementation path §3 and §4), and with them order: forces add, and a well of any width is order-blind.
- **Which directions.** The single scale sets lengths, not the subspace in which they are measured; the projection of the low-rank matcher, or the stiff factor of a well, is a separate choice.

---

## 8. Proposed tests

Each test would get its own calls, confirmed by the author before it is run. All but the last two run on the CPU.

| id | test | data | cost |
| --- | --- | --- | --- |
| SS1 | the geometry matcher's pairwise false fires against the admission ceilings of (S.18), with distances in inflection radii | stored clouds and development premises | minutes |
| SS2 | own-member overlaps of the rank-8 and rank-16 matchers, at initialisation and trained, against the chi-square law (S.10) | the Stage 0′ verification outputs | minutes |
| SS3 | Deploying I.4's first test run twice: the installed well at the calibrated width (S.23) and at the cloud's own covariance; occupation separation of form against twin, and the cost on ordinary text | SR2-NP, summary-reader centroids | an hour |
| SS4 | a Stage 1 template trained from thresholds 0.1, 0.5, 0.607 and 0.9: gradient norm on the centre and steps to convergence, against (S.16) | the Stage 1 harness when built | hours |
| SS5 | the capture rule (S.19) against the overlap rule on simulated trajectories, then on real ones with the integrator's velocities | simulation; stored trajectories | minutes, then an extraction |
| SS6 | autocatalysis in the no-decay store: a template placed inside and outside twice its binding radius; growth of the live count against (S.26) | the particle store, short CPU run | an hour |
| SS7 | width inheritance: created particles with the bank's width against free widths; existences, content-swap cost | the particle store | an hour |
| SS8 | the informative and the dynamical scale on a trained model: the ratio of the two, the overlap-distance note's §9.5 diagnostic | trained centroids and wells | minutes |
| SS9 | the critical live count of the no-death store against the cell count of §6.6, varying the width factor and the rank | the store, several short runs | GPU or long CPU |
| SS10 | the admission ceiling on a learned bank: false fires against the smallest pairwise separation in inflection radii | a Stage 2 bank | GPU |

---

## 9. Dictionary

| object | in single-scale terms |
| --- | --- |
| inflection radius | the one length of a well: radius of maximum force, twice the mode width |
| mode width | half the inflection radius, per direction |
| overlap of two modes | one minus the normalised well potential at their separation |
| slope of the overlap | the well's force over its depth |
| overlap at a point | the largest kinetic energy, as a share of the depth, that a particle there can carry and stay bound |
| threshold | a binding radius; also the kinetic energy of a reference probe |
| natural threshold | 0.607, one inflection radius: largest training signal, narrowest gate |
| cloud width (geometry matcher) | half an inflection radius |
| well width and well radius (well frame) | inflection radii |
| well share | depth-weighted overlap with the well's calibrated mode |
| geometry matcher rate | a share of overlaps to the fourth power |
| reach of a cloud | grows as the square root of the matching dimension, in inflection radii |
| gate sharpness | gate width of 7.25 inflection radii over the inverse temperature |
| operating point | a separation from the hardest rival, half the score separation, in inflection radii |
| dwell time and window | one over the harmonic frequency, the inflection radius over the asymptotic velocity |
| 2022 trajectory rule | path average of the fourth power of one minus the normalised potential |
| installed template well | precision a quarter of the cloud's inverse covariance, in the code's convention |
| placement of a product | beyond twice the binding radius, or a subcritical rate |
| admission to a bank | overlap ceiling set by the operating point |
| created particle | carries the bank's width; its existence is an overlap |
| coreference tolerance | a merge radius of the square root of twice the tolerance, in inflection radii |
| selectivity | paid in stiffness: harmonic frequency inversely proportional to the inflection radius |

---

## 10. References and files

**Companion notes.**

- [Overlap Distance in the Semantic Simulation Framework](../Overlap_Distance_in_Semantic_Simulation.md): the well, the calibration (3.5)–(3.7), heterogeneous widths (§7), high-dimensional calibration (§9.5).
- [The Single-Particle Hilbert Space](../Single_Particle_Hilbert_Space_in_Semantic_Simulation.md): modes, the overlap identity (1.4), the Hermite basis.
- [Semantic Templates as Doi–Peliti Reactions](../Semantic_Templates_as_Doi_Peliti_Reactions.md): the trajectory rule (1.4), the threshold as a binding radius (3.4), firing as a rate (4.4).
- [Implementing Semantic Templates: A Path](../Implementing_Semantic_Templates_A_Path.md): the rate and its annealing (§2), the placement map (§4.3), the hierarchy (§5), Stages 0′ to 3 (§7), open calibration questions (§8).
- [Renormalization Group Readings of Template Matching](../Renormalization_Group_Readings_of_Template_Matching_A_Proposal.md): the three scale axes, the admission rule as a cutoff, the no-death fixed point.
- [Firing a Template: Possible Mechanisms and Their Analysis](Template_Firing_Mechanisms.md): mechanisms F1 to F8, the operating-point bound.
- [A Template Matcher From Geometry](Template_Matcher_From_Geometry.md): the clouds, their distances and the reach.
- [Template Matchers on the Dynamics](Template_Matchers_on_the_Dynamics.md): the well bank in mechanical terms, stiffness.
- [Admissible Regions for Template Search](Admissible_Regions_for_Template_Search.md): the well frame, its invariance, the tolerances.
- [Why the Well Frame Does Not Read Meaning](Why_the_Well_Frame_Does_Not_Read_Meaning.md): the frame as a chart; energy as similarity.
- [Hybrid Template Matchers](Hybrid_Template_Matchers.md): separations of joint readings.
- [Deploying Semantic Templates](Deploying_Semantic_Templates.md): template wells (I.3, I.4), the particle store (I.5), induction (I.6).

**Standard references,** cited from memory and not rechecked online on 2026-12-20.

- Bhattacharyya, A. (1943). On a measure of divergence between two statistical populations defined by their probability distributions. Bulletin of the Calcutta Mathematical Society 35.
- Green, D. M. and Swets, J. A. (1966). Signal Detection Theory and Psychophysics. Wiley.
- Hordijk, W. and Steel, M. (2004). Detecting autocatalytic, self-sustaining sets in chemical reaction systems. Journal of Theoretical Biology 227.
- Kulesza, A. and Taskar, B. (2012). Determinantal point processes for machine learning. Foundations and Trends in Machine Learning 5.

**Files.** Figures: [`_make_single_scale_figs.py`](../figures/_make_single_scale_figs.py), writing into `figures/single_scale/`. Numerical checks of every equation and table: [`verify_single_scale.py`](../figures/verify_single_scale.py), in the same folder, printing each identity against its numerical value.

---

## Appendix A. The two quantiles in the formulas

The formulas (S.3), (S.10), (S.18) and (S.27), and Figures 4 and 6, use two quantiles; A.6 says what the matching dimension in them counts. Both are fixed numbers read from a probability distribution, not statistics computed from data. The examples below were computed with SciPy and checked by simulation (200,000 draws each).

### A.1 The chi-square distribution and its quantile

**The distribution.** Let $Z_1, \dots, Z_n$ be independent standard normal variables. The sum of their squares,

$$
Q = Z_1^2 + Z_2^2 + \dots + Z_n^2, \qquad (A.1)
$$

has the chi-square distribution with $n$ degrees of freedom, written $Q \sim \chi^2_n$. Its density on $c \ge 0$ is

$$
f_n(c) = \frac{c^{n/2 - 1} e^{-c/2}}{2^{n/2}\Gamma(n/2)}, \qquad (A.2)
$$

with mean $n$ and variance $2n$. In §4.2 the symbol $\chi^2_n$ without an argument stands for such a random variable.

**The quantile.** With an argument, $\chi^2_n(q)$ is the value that $Q$ falls below with probability $q$:

$$
P\left(Q \le \chi^2_n(q)\right) = q, \qquad \chi^2_n(q) = F_n^{-1}(q), \qquad (A.3)
$$

where $F_n$ is the cumulative distribution function of $\chi^2_n$.

**Why it gives the reach of a cloud.** A point $y$ drawn from a template's cloud $\mathcal{N}(\mu, \sigma^2\mathbf{1}\_n)$ has standardised coordinates $(y_i - \mu_i)/\sigma$ that are independent standard normals, so by (A.1)

$$
\frac{\lVert y - \mu \rVert^2}{\sigma^2} \sim \chi^2_n. \qquad (A.4)
$$

A share $q$ of the cloud's members therefore lies within $\sigma\sqrt{\chi^2_n(q)}$ of the centre, and with $\sigma = x^{\ast}/2$ from (3.6) the reach is

$$
r_q = \frac{x^{\ast}}{2}\sqrt{\chi^2_n(q)}. \qquad (A.5)
$$

For an anisotropic cloud of covariance $C$ the same holds with the squared Mahalanobis distance $(y - \mu)^{\top} C^{-1} (y - \mu)$ in place of $\lVert y - \mu \rVert^2/\sigma^2$. The overlap of a member with its template, (S.10), follows by putting (A.4) into (S.1).

**Examples.** The reach is (A.5) in inflection radii, half the square root of the quantile. Here $n$ counts coordinates of one state, not properties of an ensemble; A.6 shows where the number of properties enters.

| matching dimension | share kept | chi-square quantile | reach, in inflection radii |
| --- | --- | --- | --- |
| 1 | 0.99 | 6.635 | 1.29 |
| 2 | 0.99 | 9.210 | 1.52 |
| 8 | 0.50 | 7.344 | 1.36 |
| 8 | 0.99 | 20.09 | 2.24 |
| 10 | 0.99 | 23.21 | 2.41 |
| 16 | 0.99 | 32.00 | 2.83 |
| 64 | 0.99 | 93.22 | 4.83 |

Three remarks.

- **In one dimension the chi-square quantile is a squared normal quantile.** By (A.1) with $n = 1$, $Q = Z_1^2$, so $\chi^2_1(q) = z^2_{(1+q)/2}$ with $z_p$ as in A.2. For example $\chi^2_1(0.95) = 1.96^2 = 3.84$. The first row is the familiar statement that 99% of a normal law lies within 2.58 standard deviations, here 1.29 inflection radii.
- **The reach grows as the square root of the dimension.** The mean of $\chi^2_n$ is $n$ and its standard deviation only $\sqrt{2n}$, so in high dimension a cloud's members crowd onto a thin shell at radius about $\sqrt{n}\sigma = (\sqrt{n}/2)x^{\ast}$. This is the effect behind §2.6 and §4.2.
- **Check.** Of 200,000 draws from an 8-dimensional standard normal, 98.99% fell within $\sqrt{\chi^2_8(0.99)}$ of the origin.

### A.2 The standard normal distribution function and its quantile

**Definition.** The standard normal distribution function and its quantile are

$$
\Phi(z) = \int_{-\infty}^{z} \frac{e^{-t^2/2}}{\sqrt{2\pi}} dt, \qquad z_p = \Phi^{-1}(p). \qquad (A.6)
$$

So $z_p$ is the value a standard normal variable falls below with probability $p$. By symmetry $z_{1-p} = -z_p$ and $\Phi(-z) = 1 - \Phi(z)$.

| probability | 0.5 | 0.841 | 0.90 | 0.95 | 0.975 | 0.99 | 0.999 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| quantile | 0 | 1.000 | 1.282 | 1.645 | 1.960 | 2.326 | 3.090 |

In (S.3), $\Phi(-d/x^{\ast})$ is the probability that a standard normal variable exceeds $d/x^{\ast}$: for two types one inflection radius apart, $\Phi(-1) = 1 - 0.841 = 0.159$.

### A.3 The detection bound and where its sum of quantiles comes from

**The two rates.** The symbols are those of the firing note (§3.2 there).

- The **false-fire rate** $\alpha$ is the share of the hardest rival's instances on which the template fires anyway: for a valid form, the share of its fallacy twin's premises.
- The **detection rate** $\delta$ is the share of true instances on which the template fires. Written without a subscript, $\delta$ is always this rate and never the placement displacement $\delta_\mathcal{T}$ of §6.2.

**The model.** This is the equal-variance Gaussian model of signal detection theory (Green and Swets 1966). Standardise the template's score so that the rival's scores are $\mathcal{N}(0, 1)$ and the true instances' scores are $\mathcal{N}(d', 1)$, and let the template fire when the score exceeds a threshold $t$.

1. Misfiring on a share $\alpha$ of rivals means $P(\mathcal{N}(0,1) \gt t) = \alpha$, so $t = z_{1-\alpha}$.
2. Detecting a share $\delta$ of true instances means $P(\mathcal{N}(d',1) \gt t) = \delta$, so $d' - t = z_\delta$.
3. Together these give the required separation of the two score distributions:

$$
d' = z_{1-\alpha} + z_\delta. \qquad (A.7)
$$

**Example.** At $\alpha = 1\%$ and $\delta = 90\%$: $t = z_{0.99} = 2.326$ and $d' = 2.326 + 1.282 = 3.61$. Drawing 200,000 scores from each distribution and firing above $t$ gave a false-fire rate of 1.006% and a detection rate of 90.1%.

### A.4 From the separation of scores to a distance

When the score is the projection onto the line joining the centres of two clouds of unit width, which is the discriminant direction for two Gaussians of equal covariance, $d'$ is the distance between the centres in cloud widths, $d/\sigma$. With $\sigma = x^{\ast}/2$ this is $d' = 2d/x^{\ast}$, and (A.7) becomes the first half of (S.18):

$$
d_{\min} = \frac{x^{\ast}}{2}\left(z_{1-\alpha} + z_\delta\right). \qquad (A.8)
$$

At $\alpha = 1\%$ and $\delta = 90\%$ that is $1.80x^{\ast}$; for a well with $x^{\ast} = 2$ state units, a template's centre must sit at least 3.6 units from its nearest rival. The second half of (S.18) is the overlap (S.1) at that distance, $e^{-d_{\min}^2/(2(x^{\ast})^2)} = e^{-d'^2/8} = 0.196$.

### A.5 Limits of the bound

- **One rival, one threshold.** (A.7) treats the hardest rival alone. With $K$ rivals and a total false-fire budget $\alpha$, a union bound asks for about $\alpha/K$ per rival. For $K = 10$ and $\alpha = 1\%$ that is $z_{0.999} = 3.090$, so $d' = 4.37$ and $d_{\min} = 2.19x^{\ast}$ instead of $1.80x^{\ast}$.
- **Equal variances and Gaussian scores.** When the two score distributions differ in spread or shape, (A.7) is an approximation, and the measured receiver operating characteristic should be used directly.
- **Reading a measured AUROC.** Under the same model, the area under the ROC curve is $\Phi(d'/\sqrt2)$, so

$$
d' = \sqrt{2} z_{\mathrm{AUROC}}. \qquad (A.9)
$$

This is how §5.3 turns the reader's AUROC of 0.75 into $d' = \sqrt2 \times 0.674 = 0.95$, and that into 0.48 inflection radii by A.4.

### A.6 What the matching dimension counts

The $n$ of (A.4), (A.5) and (S.10) is the **matching dimension**: the number of coordinates in which a matcher compares one state with a template's cloud. It is 10 for the geometry matcher's discriminant coordinates, 8 or 16 for the low-rank Poisson-mode matcher, and $L$ for a mode compared in the full semantic space. It is **not** the number of semantic properties in an ensemble.

Each member of a template's cloud is a single point $y \in \mathbb{R}^n$: one token's state projected into the matching subspace, or one premise's reading at the matching position. The chi-square variable of (A.4) sums the squares of that one point's $n$ standardised coordinates. How many members the cloud has never enters the degrees of freedom; it only sets how precisely a quantile can be estimated from data.

**Where the number of properties enters.** Let a semantic particle be an ensemble of $k$ properties at positions $r_1, \dots, r_k$ in the matching subspace, each scattered with width $\sigma$ around the particle's centre $\mu$, and let $\bar{r}$ be their mean. The property count appears in two places, neither of which is the reach (A.5).

- **The scatter of the properties around their own centroid** has $n(k-1)$ degrees of freedom; one degree per coordinate is used by the centroid:

$$
\frac{1}{\sigma^2} \sum_{j=1}^{k} \lVert r_j - \bar{r} \rVert^2 \sim \chi^2_{n(k-1)}. \qquad (A.10)
$$

- **The particle's centre, estimated as the mean of its properties,** keeps $n$ degrees of freedom, but its width shrinks by the square root of $k$:

$$
\frac{k \lVert \bar{r} - \mu \rVert^2}{\sigma^2} \sim \chi^2_n, \qquad r_q^{\mathrm{centre}} = \frac{x^{\ast}}{2} \sqrt{\frac{\chi^2_n(q)}{k}}. \qquad (A.11)
$$

**Examples.** With $k = 5$ properties in $n = 8$ dimensions, the scatter (A.10) has 32 degrees of freedom and a 99% quantile of 53.5; a simulation of 100,000 such ensembles gave a mean scatter of 31.98 against the expected 32, with 98.99% of them below that quantile. By (A.11) the 99% radius of the estimated centre is $\tfrac12\sqrt{20.09/5} = 1.00$ inflection radius, against 2.24 for a single property.

**Two remarks.**

- With unequal masses and a mass-weighted centre, (A.10) and (A.11) hold unchanged if heavier properties scatter less, with variance proportional to $1/\mathfrak{m}\_j$, in the spirit of the book's Axiom M4 (heavier properties sit closer to the ensemble centre). That condition is an assumption here, not a result.
- The calibration (3.6) concerns the width of a mode, $\sigma$. A matcher that compares estimated particle centres rather than single states sees clouds of width $\sigma/\sqrt{k}$, so its reach shrinks by $\sqrt{k}$ as in (A.11), while the inflection radius of the binding well does not change. Which of the two a template should compare is a design choice the note leaves open.

---

## Appendix B. From targets to lengths: definitions and a worked example

The first bullet of §0 claims that every scale a template needs is $x^{\ast}$ times a number fixed by a target. This appendix defines the terms of that claim and works one template through.

### B.1 Targets and free bandwidths

**A target** is a dimensionless specification of what a template should do, chosen by whoever builds it:

- a false-fire rate $\alpha$ and a detection rate $\delta$ (A.3);
- a share $q$ of the template's own cloud that it should keep inside its reach (A.1);
- a width of the firing gate, as a fraction of an inflection radius (B.2);
- a dwell, as a number of periods of the well (B.3).

The matching dimension $n$ is not a target but a property of the matcher; it enters the conversion alongside the targets, as in (A.5).

**A free bandwidth** is a length chosen by hand, independent of the dynamics. The term comes from kernel methods, where the bandwidth is a kernel's length scale. Examples:

- the book's type matcher $\Phi(l_1, l_2) = \exp(-d_l^2/\sigma_l^2)$, whose $\sigma_l$ the single-particle note (§1.3) calls a free modelling constant;
- a raw distance cutoff such as "fire if $\lVert h - \mu \rVert \lt 3.0$";
- the basin radius $r$ of mechanism F7 as the firing note states it;
- a temperature applied directly to distances.

Each such length sets every other length of the template, must be tuned, and does not follow the wells when they change in training. Under the single scale the only length is $x^{\ast}$, which the well fixes through $\kappa$, and every quantity in this appendix is $x^{\ast}$ times a function of targets and of $n$.

### B.2 The sharpness of the firing gate

The firing rate $r_\mathcal{T} = r_0\sigma_{\mathrm{s}}(\beta(\mathrm{BC} - \Theta))$ switches from off to on around the binding radius; the **gate** is the region where it does so. Its **sharpness** is set by the inverse temperature $\beta$, but $\beta$ is measured in units of overlap, and the same $\beta$ gives different gates in wells of different width. The meaningful measure is the **gate width**: the distance over which the rate rises from 10% to 90% of $r_0$, which is (S.17). At the natural threshold $\Theta^{\ast} = e^{-1/2}$ it is $7.25x^{\ast}/\beta$.

- At $\beta = 10$ the gate is $0.72x^{\ast}$ wide: the template fades in over most of a resolution element, and a probe near its edge fires at a partial rate.
- At $\beta = 72$ it is $0.10x^{\ast}$: the template is practically on or off.

A sharpness is therefore specified as a width, such as a tenth of an inflection radius, and $\beta$ is read from (S.17) rather than guessed. The coefficient depends on the threshold: it is 7.25 at 0.607, 7.46 at 0.5, 10.6 at 0.9 and 20.5 at 0.1. The overlap changes slowly far from the centre, so a gate placed there needs a larger $\beta$ for the same width.

### B.3 The dwell threshold

Mechanism F7 fires a template that is installed as a well when the well captures a probe. Capture must be told apart from a probe that only flies through the basin, and F7 does so with a **dwell threshold**: the probe must stay in the binding region for at least a time $\tau_d$. The firing note leaves $\tau_d$ without a natural size; the single scale gives it one.

**How long a probe that is not captured can stay.** Inside the binding region the overlap exceeds $\Theta$. A probe that is not bound has, by (S.5), kinetic energy above $\mathrm{BC}$ times the depth, so above $\Theta$ times the depth, and its speed exceeds $\sqrt{2\Theta}\upsilon$. Along a straight path the time it spends inside is then at most

$$
t_{\mathrm{pass}} \le \frac{2r_\Theta}{\sqrt{2\Theta}\upsilon} = \frac{2\sqrt{2\ln(1/\Theta)}}{\sqrt{2\Theta}} \frac{x^{\ast}}{\upsilon}. \qquad (B.1)
$$

**How long a captured probe takes to come round.** A captured probe oscillates. Small oscillations have period $2\pi x^{\ast}/\upsilon$ by (S.2); the Gaussian well softens away from the centre, so larger oscillations take longer.

| threshold | 0.9 | 0.607 | 0.5 | 0.2 |
| --- | --- | --- | --- | --- |
| longest straight pass, in units of the inflection radius over the asymptotic velocity | 0.68 | 1.82 | 2.35 | 5.67 |
| shortest period of a captured probe, same units | 6.28 | 6.28 | 6.28 | 6.28 |

A dwell threshold of one period, $\tau_d = 2\pi x^{\ast}/\upsilon$, therefore separates the two cases at every threshold in the table, with a wide margin above about 0.5. The bound (B.1) assumes a straight path; a path curved by the well is longer, and at low thresholds the margin narrows. In integrator steps of size $\Delta t$ one period is

$$
n_{\mathrm{period}} = \frac{2\pi}{\omega\Delta t}, \qquad (B.2)
$$

about 25 steps at $\omega\Delta t = 0.25$. A model with two layers cannot express such a test, since it never runs for a period.

### B.4 A worked example

Take a template in a rank-8 matching subspace whose well has $x^{\ast} = 2.0$ state units, and suppose its builder asks for 90% detection at 1% false fires, 99% of its own members inside its reach, a gate one tenth of an inflection radius wide, and a dwell of one period. The formulas give:

- separation from the nearest rival, by (A.8): $1.80x^{\ast}$;
- reach, by (A.5) with $n = 8$ and $q = 0.99$: $2.24x^{\ast}$, where the overlap is $e^{-20.09/8} = 0.081$, so a template whose firing boundary is its reach has threshold 0.081;
- inverse temperature, by (S.17) at threshold 0.081: $\beta = 24.2/0.1 \approx 242$, against $\beta \approx 72$ had the boundary been placed at the natural threshold;
- dwell, by (B.2): one period, $2\pi x^{\ast}/\upsilon$.

| specification | in inflection radii or periods | with the inflection radius at 2.0 units |
| --- | --- | --- |
| separation from the nearest rival | 1.80 | 3.6 units |
| reach of the cloud | 2.24 | 4.5 units |
| width of the gate | 0.10 | 0.2 units |
| dwell | one period | 25 steps at the step size above |

Now let training widen the well to $x^{\ast} = 3.0$ units. Every length in the last column grows by the factor 1.5 with no change to any target, and $\beta$ stays at 242 because the gate width is fixed in inflection radii. If the asymptotic velocity and the step size are unchanged, the harmonic frequency falls by the same factor and the dwell lengthens to about 38 steps. With a free bandwidth, each of the four numbers would have to be retuned by hand.
