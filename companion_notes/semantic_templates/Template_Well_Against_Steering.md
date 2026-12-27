# A Template Well Against a Steering Vector: Test WV on SR2-NP-L8 and GPT-2 W2

**What this note is.** The results of test WV, set out in [Template_Hosts_Time_Flow_and_Energy.md](Template_Hosts_Time_Flow_and_Energy.md) §7.2, with calls WV1 to WV4 confirmed by the author on 2026-12-23 before any score. The two amendments of the gates were agreed with the author before any score (§3). Scored 2026-12-24.

## In brief

- **The question.** Can a push at "Therefore" write the valid conclusion of a logical form? The test compares a template well in SR2-NP-L8 with a steering vector in GPT-2 W2. It asks whether each raises the valid conclusion's margin, whether the well is more selective than the steering vector, and whether it costs less perplexity on ordinary text.
- **The outcome.** WV1 missed and WV2 missed. WV3 and WV4 have no reading. Neither push's mean effect reached the floor of 0.1 nats on any of the four forms in the development premises, so no form got an operating strength and the test premises were never read with a push.
- **The well does nothing measurable.** The largest change of the margin is 0.0019 nats, at depths of up to 64 times the well's unit. Its centre is the mean state of the valid premises, so it pulls them toward their own average, which to first order leaves their average margin where it was. It acts several tokens before the conclusion is decided.
- **The steering vector lowers the margin.** On every form and at every strength tried, adding the steering vector lowers the valid conclusion's margin: by 0.02 nats at unit strength on the conditional forms, by 0.17 nats on the disjunctive forms, and by up to 0.53 nats with a vector about 40% of the state's length. The vector is the mean state of the valid premises minus that of their twins. On a disjunctive form that difference is, by construction, the "not" of the second sentence, the opposite of the valid conclusion's polarity.
- **What it says about the hosts.** Nothing for or against the hypothesis of §7.1 of the host note. Neither method wrote, so selectivity and cost could not be compared. Test WV-b (host note §7.5, calls WB1 to WB4 confirmed 2026-12-24) fits the well to the states at the token where the conclusion is decided and centres it on the confident third of the valid premises. Its steering arm pushes along the well's own force direction, not along the mean difference of the premises.

## Contents

- [1. Definitions](#1-definitions)
- [2. Method](#2-method)
- [3. Checks](#3-checks)
- [4. Results](#4-results)
- [5. Readings not called](#5-readings-not-called)
- [6. What the outcome means](#6-what-the-outcome-means)
- [7. Caveats](#7-caveats)
- [8. Files and reproduction](#8-files-and-reproduction)

## 1. Definitions

- **Depth premises.** Two clauses joined by a connective, a second sentence, then "Therefore", in six conditional and six disjunctive wordings ("unless" left out), built by `debug/template_depth_test.py`. There are 60 development and 60 test clause triples.
- **Valid form and twin.** MP against AC, MT against DA, DS1 against the affirmed first disjunct, DS2 against the affirmed second disjunct. Each twin differs from its valid form in one factor.
- **The conclusion and its margin.** A conditional form concludes the other clause with the polarity of the second sentence; a disjunctive form concludes the other clause with the opposite polarity. For template $T$ and premise $x$, $c_T(x)$ is that conclusion and $\bar{c}\_T(x)$ the same clause with the opposite polarity. Each is scored as the continuation ", clause." after "Therefore", with its log probability summed over its tokens:

$$
m_T(x) = \log p\left(c_T(x) \mid x\right) - \log p\left(\bar{c}_T(x) \mid x\right).
$$

- **A push and its effect.** A push is a force added to a layer's potential (the well) or a displacement added to the residual stream (steering), at every token ([terminology](README.md#terminology-for-pushes)). Its effect $\Delta m_T(x)$ is the margin with the push minus the margin without it, per premise, averaged over the valid premises of $T$.
- **The template well (SR2-NP-L8).** A term added to the potential of layer $\ell^{\ast}$, outside the softmax of the trained wells:

$$
U_T(h) = -D_T \exp\left(-\tfrac{1}{2} (h - \mu_T)^{\top} P_T (h - \mu_T)\right), \qquad P_T = \tfrac{1}{4} \Pi_T C_T^{-1} \Pi_T^{\top}.
$$

Here $\mu_T$ is the mean state at "Therefore", entering layer $\ell^{\ast}$, of $T$'s valid development premises. The well acts at every token, strongly only where a token's state lies near its centre. $\Pi_T$ maps the reader's discriminant subspace (dimension 6) back to the state space, and $C_T$ is the covariance of $T$'s valid states in that subspace. The depth $D_T$ is the fitted scalar.

- **The well's unit.** The book's binding depth at the natural threshold: $e^{1/2}$ times the median kinetic energy at "Therefore", entering layer $\ell^{\ast}$, in the span of $\Pi_T$. It is 0.049 to 0.068 for the four forms.
- **The steering vector (GPT-2 W2).** At the entry of block $b^{\ast}$, at every position, $h \leftarrow h + \alpha_T v_T$. Here $v_T$ is the mean residual state at "Therefore" of $T$'s valid development premises minus that of its twins. The unit of $\alpha_T$ is 1.
- **Floor and target.** The target is a mean effect of 0.5 nats on the valid development premises, or the largest mean effect both methods reach if that is smaller. A form whose common target is below 0.1 nats is dropped from WV3 and WV4 and counts as a miss for the method that could not reach 0.1.

## 2. Method

The design is that of the host note, §7.2. The script is `debug/template_well_steering.py`, which reuses the states of test XD's extraction ([Readers_Carried_Across_Depth.md](Readers_Carried_Across_Depth.md)).

- **Layer and block.** The reader at "Therefore" is scored at every layer by five-fold content-wise cross-validation on the development premises (the twin AUROC per held-out clause). The choices are layer 6 of SR2-NP-L8 (0.739) and block 7 of GPT-2 W2 (0.741).
- **Development premises.** 360 valid premises and 180 twins per conditional form; 300 valid premises and 150 twins per disjunctive form.
- **Strength search.** The strength is the unit times $2^{k/2}$, with $k$ from $-16$ to 28. A pilot on every fifth valid development premise walks $k$ in steps of two. It goes up from $k = 0$ until it reaches the target or makes three steps without a new maximum, or down while it reaches the target. All valid development premises then fix the operating strength. If the target is not reached, the largest effect is the maximum, over all valid development premises, at the pilot's best $k$ and its two neighbours.
- **Readings on the test premises.** At the operating strength, the per-clause means of $\Delta m$ over the valid premises and over the twins, the perplexity cost on 64 windows of 512 tokens of the validation file, and seeded random controls. None of these ran with a push, because no form had an operating strength.

## 3. Checks

- **States.** The states recomputed at "Therefore" reproduce the extraction's to $10^{-3}$ in whitened units, for every form and both models.
- **G1 (zero strength reproduces the trained logits).** In float64, the largest logit difference is $4.3 \times 10^{-12}$ for SR2-NP-L8 and 0 for GPT-2 W2. In float32 it is $1.9 \times 10^{-5}$ for SR2-NP-L8, the size of the untouched model's own change when the same sequences are split into other batches ($1.7 \times 10^{-5}$). It is 0 for GPT-2 W2. Read in float64, by the amendment of 2026-12-24 confirmed by the author before any score. Pass.
- **G2 (the installed well is the reader's quadratic).** The well's quadratic at the exact development states, valid and twin, equals the same quadratic computed in the reader's own coordinates. The largest relative difference over the four forms is $8.2 \times 10^{-14}$, against a bar of $10^{-10}$. This replaced an AUROC gate by the amendment of 2026-12-24, agreed with the author before any score. Pass.

## 4. Results

| call | prediction | P | outcome |
| --- | --- | --- | --- |
| WV1 | the well raises the valid margin by at least 0.25 nats on at least 3 of 4 forms | 0.45 | missed: no form reached the floor |
| WV2 | steering raises it by at least 0.25 nats on at least 3 of 4 forms | 0.70 | missed: no form reached the floor |
| WV3 | the well's selectivity exceeds steering's by at least 0.1 nats | 0.50 | no reading: no form kept |
| WV4 | the well's cost is at most half of steering's | 0.65 | no reading: no form kept |

**Per form, on the development premises.** The baseline margin is the mean $m_T$ without a push. "Strongest well" is the largest depth tried, in units of the well's unit. "Steering's lowest" is the most negative change, with the length of the added vector there over the median length of the state.

| form | baseline margin, SR2-NP-L8 | baseline margin, GPT-2 W2 | the well's largest change in size | strongest well | steering at unit strength | steering's lowest | its relative length |
| --- | --- | --- | --- | --- | --- | --- | --- |
| MP | 5.47 | 5.85 | 0.0002 | 16 | −0.023 | −0.168 | 0.14 |
| MT | −4.11 | −4.46 | 0.0015 | 8 | −0.018 | −0.133 | 0.11 |
| DS1 | 5.05 | 5.08 | 0.0019 | 64 | −0.165 | −0.523 | 0.39 |
| DS2 | 4.88 | 4.75 | 0.0012 | 8 | −0.173 | −0.529 | 0.40 |

The well's changes are of the size of the reading's rounding: the pilot's values at neighbouring depths change sign. The steering vector's changes are below zero at every strength tried (from 0.71 to 8 times the unit), and they grow with the strength up to the points listed. At the largest strength on the disjunctive forms, a vector about 80% of the state's length, the fall is smaller again: −0.35 and −0.20.

![The change of the valid margin against the strength of the push, for the template well and the steering vector](../figures/template_hosts/wv_push.png)

**Figure 1 (measured, development premises).** (a) The template well in SR2-NP-L8, strength as its depth over the unit. (b) The steering vector in GPT-2 W2, strength as the length of the added vector over the median length of the state. Open markers: the pilot on every fifth premise; filled markers: all valid development premises.

## 5. Readings not called

- **Per frame.** The calls were to be read also per frame, conditional (MP, MT) and disjunctive (DS1, DS2), without a call. Neither frame has a reading, since no form had an operating strength.
- **The well separates the disjunctive twins.** The median quadratic $q$ of the valid development premises is 1.26 to 1.42 for all forms. For the twins it is 1.45 (MP) and 1.22 (MT), but 10.6 (DS1) and 10.8 (DS2). The AUROC of the well's Gaussian factor, valid against twin, is 0.55 (MP), 0.44 (MT), 1.00 (DS1) and 1.00 (DS2), where the reader's is 0.52, 0.48, 1.00 and 1.00. As found before any score, the reader separates only the disjunctive twins at "Therefore". The well holds the disjunctive twins far from its centre, but it does not move the valid premises' conclusion.
- **The kinetic energy at "Therefore".** In the span of $\Pi_T$ the median kinetic energy is 0.030 to 0.041. Over the full state it is 0.24 to 0.29. The well's unit is therefore about one fifth of the kinetic energy of the whole state, and the deepest well tried on DS1 was about 15 times the latter.
- **The four steering vectors.** Their lengths are 0.88 (MP), 0.71 (MT), 5.26 (DS1) and 5.35 (DS2), against a median state length of 51 to 54. Their cosines, computed from the development files' vectors:

| | MP | MT | DS1 | DS2 |
| --- | --- | --- | --- | --- |
| MP | 1.00 | −0.91 | 0.32 | 0.32 |
| MT | −0.91 | 1.00 | −0.40 | −0.38 |
| DS1 | 0.32 | −0.40 | 1.00 | 0.99 |
| DS2 | 0.32 | −0.38 | 0.99 | 1.00 |

The MP and MT vectors point almost opposite ways, yet each lowers its own form's margin. MP's conclusion is affirmed and MT's is denied, so the first push moves MP's conclusion toward " not" and the second moves MT's away from it. Each vector's cosine with the disjunctive vectors has the sign opposite to its own conclusion's polarity: +0.32 for MP (affirmed), −0.40 for MT (denied), +1.00 for DS1 and DS2 (affirmed).

## 6. What the outcome means

**Why the well does not write.** Its centre is the mean state of the valid premises. It pulls each valid state toward that mean, weighted by its Gaussian factor, inside a six-dimensional subspace. With equal weights, a pull toward the mean of a cloud leaves the cloud's mean where it is. If the margin depends on the state roughly linearly there, the mean margin then does not change, to first order. The well also acts only near its centre, and the conclusion is decided several tokens later; whether the states of those tokens come near the well's centre was not measured. These development readings are why test WV-b was designed (host note §7.5), before WV was scored:
- the well is fitted to the states at the last token shared by the two conclusions, where the first differing token is predicted;
- its centre is the mean of the valid premises with the highest third of margins, not of all of them;
- a tilt control in the same host tells a well from a uniform push.

Why each change matters, with the mathematics and the spread of the development margins: [Where_a_Template_Well_Can_Write.md](Where_a_Template_Well_Can_Write.md).

**Why the steering vector lowers the margin.** The vector is a feature of the premise at "Therefore", not of the conclusion. On a disjunctive form, the valid premise and its twin differ by the "not" of the second sentence ("not P" against "P"), so the vector is the mean effect at "Therefore" of that "not". The valid conclusion is then affirmed ("Q"). The measured falls are consistent with a vector that, added at every position including the conclusion's own tokens, makes " not" likelier there. The MP and MT vectors project onto that direction with the sign opposite to their own conclusions, as the cosines show. This reading is not tested: the random-direction control never ran, and no reading of the probability of " not" was made. Steering along the mean difference of the premises is the common recipe (Turner and others 2023). Here it picks up the premise's surface rather than the conclusion it licenses. WV-b's steering arm pushes along the well's force direction at the valid mean, which points toward the premises with the highest margins.

**What it says about the hosts.** Neither family's push writes the conclusion at "Therefore", so the comparison the hypothesis needed, selectivity and cost at a common effect, has no reading. The well's null comes from where and around what it was placed, not from the conservative host. In XD the two families read alike; in WV neither writes. The host question stays open for WV-b.

## 7. Caveats

- **The search stopped where the pilot stopped rising.** The deepest wells tried were 8 to 64 times the unit; the rule stops after three steps without a new maximum. A deeper well was not tried. At the depths tried the changes are at the size of the rounding, with no trend.
- **The steering vector acts at every position.** That includes the conclusion's own tokens. Steering gated to "Therefore" was not called (host note §7.2).
- **No control ran.** The random well and the random vector are read only at an operating strength. Whether the steering's fall depends on the vector's direction, and not only on its size, is not settled by WV.
- **One checkpoint per model, one seed.**

## 8. Files and reproduction

From `notebooks/conservative_arch/scaleup`, with a Python that has torch and tiktoken. VEC is the folder of XD's extraction and WORK a working folder. On the CPU, the development stage takes about 5 min for GPT-2 W2 and 1 h 51 min for SR2-NP-L8 (peak 3.0 GB). The test stage and the scoring take about 5 min together.

```bash
python3 debug/template_well_steering.py prep WORK VEC l8,w2
python3 debug/template_well_steering.py dev WORK w2 semsimula_matched_gpt2_baseline_owt_wsd_lr0p0012 sub=checkpoints_wsd_lr0p0012 threads=8
python3 debug/template_well_steering.py dev WORK l8 semsimula_fock_cfc_baoab_owt_xi5long_topk16_dt32da16_mh4_aniso_dcvt5x8_vtjoint_cgqk_norc_nophi_xilive_sr2_L8probe_ob_untied_wsd_e5c_plgate_rep0.05_fockreg0.005_g0.1_baoab_cfc_lowrank_lr0p0012_noattn threads=8
python3 debug/template_well_steering.py test WORK w2 semsimula_matched_gpt2_baseline_owt_wsd_lr0p0012 sub=checkpoints_wsd_lr0p0012 threads=8
python3 debug/template_well_steering.py test WORK l8 semsimula_fock_cfc_baoab_owt_xi5long_topk16_dt32da16_mh4_aniso_dcvt5x8_vtjoint_cgqk_norc_nophi_xilive_sr2_L8probe_ob_untied_wsd_e5c_plgate_rep0.05_fockreg0.005_g0.1_baoab_cfc_lowrank_lr0p0012_noattn threads=8
python3 debug/template_well_steering.py score WORK results/template_matcher
```

- **Results.** `results/template_matcher/template_well_steering.json` holds, per model and form: the chosen layer and its cross-validated scores, the gates, the baseline margins, the well's unit and quadratics, the steering vector's length, every pilot and full reading of the search, and the calls. `template_well_steering.txt` is the printed summary.
- **The cosines of §5.** Computed from the vectors `v` of the development file `WORK/dev_w2.json`, which the results file does not keep.
- **Figure.** `companion_notes/figures/_make_well_steering_figs.py`, writing `figures/template_hosts/wv_push.png`.
- **Related notes.** [Template_Hosts_Time_Flow_and_Energy.md](Template_Hosts_Time_Flow_and_Energy.md) (the question, the calls, and WV-b), [Readers_Carried_Across_Depth.md](Readers_Carried_Across_Depth.md) (test XD, whose states WV reuses), [Summary_State_Test.md](Summary_State_Test.md) (the reader).
