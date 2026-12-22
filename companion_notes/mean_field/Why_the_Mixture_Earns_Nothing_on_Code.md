# Why the Mixture Earns Nothing on Code: Tests SG and KM-C

**What this note is.** On F3.1's recipe the router-free mixture pair force earns back 0.95 of what the routed force is worth. On FO-b-PM2-CODE's recipe, Python code, it earns none of it ([The_Mixture_Pair_Force_Arm.md](The_Mixture_Pair_Force_Arm.md), §7.1 and §7.2). This note sets out a reading of why and two CPU tests that can tell its explanations apart. Test SG asks where on the code tokens the routed force's gain over the twin trained without it lies. Test KM-C runs the kernel mean-field ladder of KM-R2 on the frozen code model. (Written 2026-12-20.)

**Status 2026-12-20: both tests run and scored ([§7](#7-results)).** SG: SG1, SG3 and SG4 hit; SG2 missed, the other way. KM-C: KC1 missed; KC2 and KC3 are not read, because the fit did not reach the layer-1 force. The tests support reading (b) in a broader form than stated: the routed force's gain on code lies in choosing particular earlier tokens, but mostly not the ones that carry the target. Reading (a), seed spread, is not tested by either. Follow-up tests are proposed in [§8](#8-what-follows); their calls are not written.

---

## Contents

1. [The question](#1-the-question)
2. [A reading](#2-a-reading)
3. [Test SG: where the routed force's gain lies](#3-test-sg-where-the-routed-forces-gain-lies)
4. [Test KM-C: the kernel ladder on the frozen code model](#4-test-km-c-the-kernel-ladder-on-the-frozen-code-model)
5. [How the two tests read together](#5-how-the-two-tests-read-together)
6. [Schedule and cost](#6-schedule-and-cost)
7. [Results](#7-results)
8. [What follows](#8-what-follows)

---

## 1. The question

The three code runs share the data, the schedule, the batches and the seed. They differ only in the pair force. Settled perplexities, the mean of the last three evaluations:

| run | pair force | settled perplexity |
| --- | --- | ---: |
| FO-b-PM2-CODE | routed: 16 earlier tokens picked by a score head | 5.621 |
| FO-b-PM2-CODE-NP | none | 5.678 |
| FO-b-PM2-CODE-mix | the mixture over every earlier token | 5.692 |

The routed force is worth 1.0% on code, and the mixture earns back $-0.24$ of that. On F3.1's recipe the routed force is worth 5.4%, and the mixture earns back 0.95. Why does the mixture carry the routed force's value on one recipe and none on the other?

## 2. A reading

This section is a reading, not a result: none of it has been tested as stated.

**F3.1 is the exception, not code.** Six recipes have a twin trained without the pair force ([The_Mixture_Pair_Force_Arm.md](The_Mixture_Pair_Force_Arm.md), §7.2). Only F3.1's shows a clear gain, 5.4%. SR2's is 0.3%, PMX-K16's none, and FO-b-PMX-K16's and SR2-T's twins train better. The code recipe's 1.0% sits with these, not with F3.1.

**Why F3.1 is the exception.** [VF0_F31_Without_Pair_Force.md](../depth_ladder/VF0_F31_Without_Pair_Force.md), §7.6, gives a reading. [Probe A](Probe_A_Field_Pair_Force.md) found that F3.1's pair force acts almost entirely as a fixed landscape in the token's own state. Under F3.1's split step a stiff $V_\theta$ is damped with an error that depends on the step, so the pair force carries landscape shape that $V_\theta$ cannot carry cheaply. Trained without it, VF0's $V_\theta$ is the stiffest of the four models of that section. A smooth landscape shape is what a mean field over every earlier token supplies, and that fits the mixture's 0.95 on F3.1. Under a step that integrates the stiff modes without that error, $V_\theta$ carries the shape itself, and little is left for the pair force: on the code recipe, 1.0%.

**Why the mixture earns none of the 1.0%.** Two explanations, which the runs so far cannot tell apart:

- **(a) The 1.0% is not real.** Every arm is one seed. Two seeds of F3.1's recipe differed by 0.016 nats at 2,000 steps, more than the 0.010 nats between the routed run and the twin. Pairing the runs on the same batches removes the noise of the evaluation, not the spread over training seeds.
- **(b) The 1.0% is value that a smooth field cannot carry: picking particular earlier tokens,** such as an earlier occurrence of the identifier about to be written. The routed force picks 16 sources by content; the mixture averages over all of them. Its narrow terms, the only ones that could come near a selection, are the ones its random features carry badly ([KM-R2](Random_Features_for_the_Kernel_Mean_Field_Mixture.md)), and training switched them off on both recipes. On code the widest term trained narrower than on OpenWebText: a narrowness of 2.33 at layer 0 against 0.61. And the routed run's gain over the twin opened only in the decay of the learning rate.

The earlier evidence on (b) is mixed. In FO-b-PMX-K16, on OpenWebText, the router selected the earlier occurrence of the target only 1.3 times as often as chance, and removing that one source cost 4% of what removing the whole pair force costs ([Pair_Force_Recall_Split_FO_b_PMX_K16.md](../productization/Pair_Force_Recall_Split_FO_b_PMX_K16.md)). In the two-layer code model SO-CODE the routers selected it two to three times as often as chance; in the eight-layer code model they avoid it ([Pair_Force_By_Layer_L8_CODE.md](Pair_Force_By_Layer_L8_CODE.md)).

**What a trained model leans on is not what training gains.** Switched off in the trained models, the routed force costs FO-b-PM2-CODE 8.5% and the mixture costs FO-b-PM2-CODE-mix 18.4%. Trained without either, the recipe loses 1.0%. A model trained with a pair force builds the rest of itself around it, so the cost of switching it off overstates what a model trained without it loses.

**The frozen-model evidence came from OpenWebText.** The tests that chose the mixture, [KM-A](Kernel_Mean_Field_Pair_Force.md), [KM-R](Repairing_the_Kernel_Mean_Field_Surrogate.md) and [KM-R2](Random_Features_for_the_Kernel_Mean_Field_Mixture.md), read F3.1 and FO-b-PMX-K16. No frozen code model was read, so the code call CX1 rested on evidence from the other corpus.

## 3. Test SG: where the routed force's gain lies

### 3.1 Definitions

- **Windows.** The windows of [`copy_split.py`](../../notebooks/conservative_arch/scaleup/debug/copy_split.py): 512 windows of 513 tokens, spaced evenly over the code validation set, 262,144 targets. Every model is read on the same targets.
- **Query and target.** The state at position $t$ predicts the token after it, the target $y_t = x_{t+1}$. The routed force on that state sums over the sources $s \lt t$.
- **Gain.** $g_t = \ell_t^{\mathrm{NP}} - \ell_t^{\mathrm{R}}$, the twin's loss on target $t$ less the routed model's, in nats. The mixture's gain is $g_t^{\mathrm{mix}} = \ell_t^{\mathrm{NP}} - \ell_t^{\mathrm{mix}}$.
- **Target classes** ([`copy_split.categories`](../../notebooks/conservative_arch/scaleup/debug/copy_split.py)): a first occurrence, if $y_t$ does not occur earlier in the window; a repeat, if it does; an induction target, if the pair $(x_t, y_t)$ does.
- **Selected (S) and unselected (U).** For a query whose target occurs among its sources: S if a source that the routed force selects, at layer 0 or layer 1, carries the token $y_t$; U if none does. These are read at positions 32 to 511, where 16 of at least 32 sources is a choice.
- **Distance.** The distance from the query to the target's last occurrence among the sources, in the bins 1, 2 to 4, 5 to 16, 17 to 64, 65 to 256 and 257 to 511.
- **Masked routing.** The routed model with every source that carries the target removed from each query's routing: the sources $s \lt t$ with $x_s = y_t$ leave both the top 16 and the router's soft weights, and the top 16 are picked from the rest. It is an intervention for the reading, not a model: it uses the target. Its cost on a target is its loss less the routed model's.
- **Chance.** The probability that 16 sources drawn at random from the $t$ sources include one of the $c$ that carry $y_t$: $1 - \prod_{j=0}^{15} \frac{t - c - j}{t - j}$.

### 3.2 Method

[`debug/selection_gain.py`](../../notebooks/conservative_arch/scaleup/debug/selection_gain.py) builds FO-b-PM2-CODE at its best checkpoint (step 18,000) from its folder's tag, as [Probe A](Probe_A_Field_Pair_Force.md) and KM-A build their models. It runs the routed force in closed form (`cfg.vphi_analytic_force`). For each batch of 4 windows it reads three things:

1. **The routed model.** The trained model, recording each layer's top 16 for every query from `_sparse_topk_indices`.
2. **The masked routing.** Passed as a per-window causal mask, which `_sparse_topk_indices` and the closed-form force accept.
3. **The pair force off.** The mechanism ablation, per target.

The twin's and the mixture's losses on the same windows come from `copy_split.py nll`, one model per process. The readings are means over targets, each with a 95% interval from 2,000 bootstrap draws over windows. Targets in one window are not independent; the windows are.

Why each step:

- The gain is the quantity the twin measured and the mixture failed to earn. The cost of switching the force off is reported beside it, but by §2 it overstates the gain.
- S against U asks whether the gain sits where the routed force had the target in hand. The distance matching removes the router's preference for near sources, which would otherwise make S stand for short distances.
- The masked routing asks whether those selected sources are what earns the gain there.

### 3.3 Checks, before any reading

- The closed-form force against the model as built: max |d logit| on one batch.
- One recorded selection per layer per forward.
- The masked run with an all-true per-window mask reproduces the routed model exactly.
- No selected source at or after its query.
- No selected source in the masked run carries the target.

A precondition, not a call: on these windows, the mean gain over every target has its 95% interval above 0. The settled values give 0.0101 nats. If the interval includes 0, the windows cannot locate the gain, and SG1 to SG4 are not read.

### 3.4 Calls

| call | prediction | basis | called |
| --- | --- | --- | ---: |
| SG1 | the mean gain on targets that occur earlier in the window (repeat or induction) exceeds that on first occurrences, the 95% interval of the difference above 0 | (b) puts the gain on copyable targets; under (a) it need not sit anywhere in particular | 45% |
| SG2 | at positions 32 to 511, the distance-matched gain on S exceeds that on U, the interval above 0 | (b) in its plain form; against it, the router fetched the earlier occurrence only 1.3 times as often as chance in FO-b-PMX-K16 | 30% |
| SG3 | on S at positions 32 to 511, the masked routing costs the routed model at least half of its gain there | if the selected sources that carry the target are what earns the gain; in FO-b-PMX-K16 removing the earlier occurrence cost 4% of the whole force's cost | 25% |
| SG4 | on S at positions 32 to 511, the mixture's gain over the twin is at most a quarter of the routed model's | the mixture tracks the twin at every evaluation from step 13,000 | 60% |

SG4 is scored only when the routed model's gain on S has its interval above 0.

**How the outcomes are read.**

- **SG2 and SG3 hit:** the routed force's gain on code lies, at least in part, in selecting earlier tokens that carry the target, reading (b). SG4 then says whether the mixture misses exactly that.
- **SG2 hits, SG3 misses:** the gain sits on targets the router had in hand, but the selected sources that carry the target are not what earns it.
- **SG1 and SG2 miss:** the gain does not sit on copyable targets or follow the selection. This leans to (a), or to value that these classes do not see.

### 3.5 Descriptive readings, without calls

- The gain of each model by target class, token class (identifier, number, indentation, punctuation), distance and position.
- The share of the total gain each carries.
- The cost of the pair force off and of the masked routing per class.
- The share of the targets among the sources whose token a selected source carries, per layer and against chance.

## 4. Test KM-C: the kernel ladder on the frozen code model

### 4.1 Definitions

- **Substitution and recovery.** As in [KM-A](Kernel_Mean_Field_Pair_Force.md): a field force, times a scale $\lambda_\ell$ fitted per layer to the model's own routed force, replaces the routed force in every layer of the frozen model. The recovery is $\rho = 1 - c / c_{\mathrm{off}}$. Here $c$ is the substitution's cost in nats per token against the trained model, and $c_{\mathrm{off}}$ is the cost of switching the pair force off. A field that does as well as the routed force has $\rho = 1$; one that does no better than no pair force has $\rho = 0$.
- **The ladder of fields** (`kernel_mean_field_features.py`, as run for KM-R2):
  - `kernel_t`: the router-free trained kernel. The model's own trained $V_\varphi$ is averaged over every earlier token, with the per-position scale $\min(t, 16)/16$. No router, nothing else changed.
  - `forceM_t`: the mixture of three Gaussian terms per head, fitted to `kernel_t`'s force and evaluated exactly, the distance on 32 principal directions.
  - `rffit_main`: the same mixture through one fixed draw of 256 random features per term, fitted through the draw, mean over three draws. This is the form the GPU arm trains.
  - Read without calls: the random features of `forceM_t` without the fit through the draw, the capped mixture `capM_t`, orthogonal features and 1,024 features per term.

### 4.2 Method

`debug/kernel_mean_field_features.py` on FO-b-PM2-CODE's best checkpoint, step 18,000, as in KM-R2 with one change, to the fit's starting values (below). It reads Probe A's 64 windows of 512 tokens, spaced evenly over the code validation set, and fits on 40 windows placed between them. It runs KM-R2's checks before any reading.

**The starting values.** The mixture's fit starts from KM-A's pair fit. It is a search over $\log c$ in $[10^{-6}, 10^{3}]$ that matches $e^{-cD}$ to the trained type factor $\Phi(D) = e^{-c_{\mathrm{net}}(D)\,D}$ on sampled pairs. Here $D$ is the squared type distance, and $c_{\mathrm{net}}$ is the head's small trained network. The four heads are shared by the two layers. On the code model, layer 1's median $D$ is about 100 against about 10 in layer 0, and head 2's factor falls to one half at $D \approx 0.54$. So at nearly every sampled pair of layer 1, $\Phi \approx 0$ for every $c$. The search then has nothing to choose by and ends at its upper bound. A term at $c = 10^{3}$ is zero at every pair, with no gradient in $c$, so the fit cannot leave it. The 8-window smoke run showed this at layer 1, head 2: the fit's held-out error stayed at 1.04. When the search ends at its upper bound, the fit now starts instead from the trained head's own $c_{\mathrm{net}}(0)$, 1.18 for head 2. The script reports each such case. The lower bound is kept: there $\Phi \approx 1$, and the gradient in $c$ is not zero. On the OpenWebText models no fitted term of KM-R2 sits at $c = 10^{3}$, as one started there would, so their numbers are unchanged.

Why this test: SG reads the trained models. KM-C asks what the frozen routed model takes from its force, and whether a field, with and without the router and through random features, can supply it on code. That is the question KM-A, KM-R and KM-R2 answered on OpenWebText.

### 4.3 Calls

| call | prediction | basis | called |
| --- | --- | --- | ---: |
| KC1 | `kernel_t` recovers at least 0.75 | 1.39 on F3.1 and 1.33 on FO-b-PMX-K16 (KM-R2) | 60% |
| KC2 | `forceM_t` recovers at least 0.75 | 1.19 and 1.02 | 50% |
| KC3 | `rffit_main` recovers at least 0.75 | 1.30 and 1.03 | 45% |

**How the outcomes are read.**

- **KC1 misses:** on the frozen code model the trained kernel without its router does not stand in for the routed force. The router's selection carries what the model uses the force for, which no dense kernel expresses: reading (b) on the frozen model.
- **KC1 hits, KC2 misses:** a dense kernel carries it, and the three-term Gaussian form does not.
- **KC1 and KC2 hit, KC3 misses:** the random features lose it, as they lost F3.1's in KM-R before the fit through the draw.
- **All three hit:** a smooth field supplies what the frozen code model takes from its routed force. The mixture arm's miss on code then lies in training, not in what the field can express.
- **The fit has to reach the force.** KC2 reads the form only where `forceM_t`'s held-out relative error of the force is at most 0.3 in both layers, and KC3 only where `rffit_main`'s is too, in the mean over its draws. KM-R2's fits on OpenWebText ended between 0.035 and 0.150. Where the error is higher, a miss reads that the fit from KM-R's start did not reach the code model's force, and what the form can express stays open. KC1 involves no fit and is read in every case. In a smoke run with 12 fit windows, the layer-1 fit went from 0.80 to 0.62 over 300 steps and was still falling.

KM-C reads what the frozen model leans on: switching its force off costs 8.5% on the ablation's tokens. By §2 most of that is made up elsewhere by a model trained without the force. So KM-C bounds what a field can express on code, not what training with it gains.

## 5. How the two tests read together

| SG | KM-C | reading |
| --- | --- | --- |
| SG2 and SG3 hit | KC1 misses | (b) on both counts: on code the routed force earns its gain by selection, which no dense kernel expresses |
| SG2 and SG3 hit | KC1 to KC3 hit | the frozen model's use of its force is smooth, but the gain over the twin sits in selection; the gain and the lean part company |
| SG1 and SG2 miss | KC1 to KC3 hit | (a), or a gain the classes do not see; a field can express what the model leans on, and the mixture's miss lies in training |
| SG1 and SG2 miss | KC1 misses | the frozen model needs selection, but its gain over the twin does not sit in it |

Each run is one seed. Neither test reads the seed spread, so neither can show by itself that the 1.0% is real. A second seed of the routed run and the twin, on the GPU, would.

## 6. Schedule and cost

On the eight-core laptop, one job at a time, each under the memory watchdog (40 GB), after FO-b-PM2-CODE-NP's causality, ablation and per-layer flow readings:

1. The twin's and the mixture's per-token losses (`copy_split.py nll`, 512 windows): about 10 minutes each.
2. SG (`selection_gain.py`, 512 windows): about an hour at about 11 GB (the 8-window smoke took 7 to 8 seconds a window and peaked at 10.7 GB).
3. KM-C (`kernel_mean_field_features.py`): about 2 hours at about 10 to 15 GB, as KM-R2 took on FO-b-PMX-K16.

Smoke runs of both scripts on 8 windows come before the calls are confirmed. No reading of them is a result. The calls above were written before the smoke runs.

## 7. Results

The runs of 2026-12-20, on the laptop, one at a time under the memory watchdog:

- the twin's and the mixture's per-token losses, 17:10 to 17:28;
- SG, 17:28 to 18:05 (2,246 s, peak 11.6 GB);
- KM-C, 18:05 to 19:37 (5,503 s, peak 10.2 GB).

Outputs: [SG](../../notebooks/conservative_arch/scaleup/results/cfc_baoab_code_xi5long_topk16_dt32da16_mh4_aniso_dcvt5x8_vtjoint_cgqk_norc_vplive_xilive_pm2_pmx16_sr2_fob_st16250_L2probe_ob_untied_wsd_e5c_plgate_rep0.05_fockreg0.005_g0.1_baoab_cfc_lowrank_idt4_lr0p0012_noattn/selection_gain_fobpm2code.txt) (with its `.json`, the per-target arrays in `.npz`, and the twin's and the mixture's per-token losses, `copy_split_nll_*_fobpm2code`), in the routed run's results folder; [KM-C](../../notebooks/conservative_arch/scaleup/results/mean_field_kernel/kernel_mean_field_features_fobpm2code_code.txt) (with its `.json` and fitted parameters), beside KM-R2's. The figures are drawn by [`_make_mixture_code_figs.py`](../figures/_make_mixture_code_figs.py).

### 7.1 Checks

**SG.** Every check of §3.3 passes:

- The closed-form routed force against the model as built: largest logit difference $1.05 \times 10^{-4}$.
- One recorded selection per layer per forward, in every batch.
- The masked run with an all-true mask reproduces the routed model exactly.
- No selected source lies at or after its query, and no selected source in the masked run carries the target.

**The precondition is met.** The routed model's mean gain over the twin on these windows is $+0.0116$ nats per target, with interval $[+0.0083, +0.0151]$; the settled values give $0.0102$. So SG1 to SG4 are read.

**KM-C.** Every check of KM-R2 passes:

- The fixed draw reproduces KM-R's draw exactly.
- An orthogonal draw's closed-form force agrees with autograd to $1.3 \times 10^{-7}$, and its rows are orthogonal to $2.5 \times 10^{-7}$.
- The cumulative mean of the features agrees with the dense sum to $1.8 \times 10^{-7}$.
- Causality is exact: perturbing positions 300 to 511 changes the force at 0 to 299 by 0.
- The fit-through gradient agrees with a finite difference to a relative $2.7 \times 10^{-4}$.
- The capped fit's largest narrowness is 2.000.

No search over $\log c$ ended at its upper bound, so the fallback of §4.2 was not used.

### 7.2 Scores

| call | prediction | result | score |
| --- | --- | --- | --- |
| SG1 | gain on copyable targets above that on first occurrences | +0.0141, interval [+0.0066, +0.0216] | hit |
| SG2 | distance-matched gain on S above that on U | -0.0083, interval [-0.0157, -0.0009] | miss, the other way |
| SG3 | masked routing costs at least half the gain on S | 0.78, interval [0.51, 1.56] | hit |
| SG4 | the mixture's gain on S at most a quarter of the routed model's | -0.56, interval [-1.86, -0.03] | hit |
| KC1 | `kernel_t` recovers at least 0.75 | 0.688 | miss |
| KC2 | `forceM_t` recovers at least 0.75 | 0.578; held-out error of the force 0.118 at layer 0, 0.728 at layer 1 | not read |
| KC3 | `rffit_main` recovers at least 0.75 | 0.547 (draws 0.542, 0.552, 0.547); held-out error 0.139 to 0.146 at layer 0, 0.721 to 0.750 at layer 1 | not read |

Three of the five calls read hit. KC2 and KC3 are not read under the rule of §4.3: the fits stopped far above the error of 0.3 at layer 1, so their misses say only that the fit from KM-R's start did not reach the code model's layer-1 force. The substitution costs are in nats per token against the trained model: `kernel_t` 0.0220 (standard error 0.0020), against 0.0706 (0.0077) for the pair force switched off.

### 7.3 What SG shows

![Test SG: the gain over the twin of the routed model and of the mixture, by target group and by distance](../figures/mean_field_kernel/sg_gain.png)

**Where the gain lies.** Half the targets are induction targets, whose pair of tokens occurred earlier in the window, and they carry 77.7% of the gain, $+0.0180$ per target. Repeats carry 19.0% ($+0.0099$). First occurrences carry 3.3%, and their gain, $+0.0014$, has an interval that includes 0. By token kind, identifier-like targets carry 72.6% of the gain; targets of indentation, newline and space lose ($-0.0045$). The gain grows with the distance to the target's last earlier occurrence: $+0.0088$ at distance 1 and $+0.0027$ at 5 to 16, then $+0.0135$ at 17 to 64 and $+0.0510$ at 65 to 256. That last bin holds 10.7% of the targets and 47.1% of the gain.

**The router does not pick the target's carriers.** Among queries at positions 32 to 511 whose target occurs among the sources, a selected source carries the target for 0.280 of them at layer 0, 0.366 at layer 1 and 0.402 at either. Sixteen sources drawn at random in one layer would carry it for 0.450. So the routers pick the carriers less often than chance, as in the eight-layer code model and unlike SO-CODE, two to three times chance, and FO-b-PMX-K16, 1.3 times (§2).

**Most of the gain is where the router did not pick them.** On U the gain is $+0.0214$, 77.3% of the whole on 41.9% of the targets; on S it is $+0.0085$, 20.6% on 28.2%. Matched in distance, U's gain exceeds S's by 0.0083, the miss of SG2. On S the picked carriers earn most of the gain there: removing them from the routing costs 0.78 of it (SG3). On U, removing the carriers from the router's soft weights and from the pool costs 0.0045, a fifth of the gain there, while switching the force off costs 0.139. The frozen model leans hard on its force on U, through sources that do not hold the target token.

**The force favours the context's tokens.** Switching the force off helps the targets that cannot be copied: it lowers the loss on first occurrences by 0.0373 and on targets not among the sources by 0.0428, while it raises the loss on induction targets by 0.151. Against the twin, the routed model neither gains nor loses on the first two (+0.0014 and +0.0018, intervals across 0): the twin, trained without the force, does as well on them.

**The mixture earns nothing where the routed gain lies:** $-0.0057$ on induction targets, $-0.0048$ on S and $+0.0006$ on U. It gains on numbers ($+0.0128$) and at distances 65 to 256 ($+0.0158$, a third of the routed gain there).

### 7.4 What KM-C shows

![Test KM-C against KM-R2: the recovery of each field in place of the routed force, on two OpenWebText models and on the code model](../figures/mean_field_kernel/kc_ladder.png)

**No dense kernel stands in on code (KC1).** The router-free trained kernel recovers 0.688 of what the frozen code model takes from its routed force. On OpenWebText the same construction recovered 1.39 and 1.33, more than the routed force itself. The shortfall is spread over positions: 0.57, 0.72 and 0.68 at 0 to 31, 32 to 127 and 128 to 511.

**On code the narrow terms carry value.** Capping the fitted terms' narrowness at 2 lowers the recovery by 0.109 (standard error 0.014), from 0.578 to 0.469. On OpenWebText the same cap raised it, by 0.155 (0.119) on F3.1 and 0.290 (0.045) on FO-b-PMX-K16: there the narrow terms carried the features' noise and none of the value (KM-R2). The narrow terms are still the ones random features carry worst: the rank correlation of narrowness with the features' error per term is 0.986, against 0.964 and 0.937 on OpenWebText. Both fits miss the layer-1 force (error 0.728 and 0.715), so this comparison holds at the level the fits reach.

**The layer-1 kernel is very narrow.** At layer 1 the median squared type distance between pairs is 92 to 124 per head, against 7 to 12 at layer 0, and the trained type factor of head 2 falls to one half at about 0.54. The force fit's layer-1 terms reach a narrowness of 175 (head 2) and 71 (head 0); at layer 0 the largest is 19. A three-term Gaussian fitted to a kernel that is almost zero away from nearly identical types is where the fit fails: held-out error 0.73, median cosine 0.70.

**The features.** Fitting through the draw adds 0.010 (0.010), which is not significant; orthogonal draws change the recovery by $-0.011$ (0.008); 1,024 features add 0.024 (0.009). Unlike F3.1's, the draws agree: spreads of 0.010 to 0.015.

### 7.5 What the two tests say together

**Reading (b), in a broader form than stated.** On code, the routed force's gain over the twin lies on copyable targets, mostly at long distance. Where the router picked the target's carriers, those carriers earn the gain (SG3), and the mixture earns none of it there (SG4). On the frozen model no dense kernel stands in for the routed force (KC1), and, unlike on OpenWebText, the narrow terms of a fitted kernel carry part of what the model uses. All of this is value from choosing particular earlier tokens, which a smooth field over every earlier token does not carry. The mixture arm fits that picture: training switched its narrow terms off and kept the widest, of narrowness 2.33 at layer 0 (§2), far from the 71 to 175 that the frozen routed model's layer-1 kernel fits to.

**But not in its plain form,** the router fetching the earlier occurrence of the target. The routers pick the target's carriers less often than chance, and three quarters of the gain lies on targets whose carriers they did not pick: SG2's miss, the other way. There the force works through sources that do not hold the target token. Which sources those are, and how they help, is open (§8).

**Reading (a) is not tested.** Both tests read one seed of each run, and their intervals are over windows. The gain's structure does not look like a seed difference spread evenly over tokens: it lies on induction targets and identifiers and grows with distance. But a seed can differ in exactly how well a model learns to copy, so the structure does not exclude (a). Only a second seed of the routed run and the twin can.

**Against §5's table.** The outcome has no row there: SG1, SG3 and SG4 hit, SG2 missed the other way, KC1 missed, KC2 and KC3 are not read. The nearest is the first row, with SG2 reversed.

**What stays open from KM-C:** whether a dense field with terms as narrow as the layer-1 kernel's could carry what the router does. The fits did not reach that force.

## 8. What follows

**The conjecture these would test.** The mixture earns nothing on code because what the routed force is worth there is the choice of particular earlier tokens, which code calls for and which no smooth field over every earlier token supplies. On OpenWebText what the force is worth is smooth, and the mixture carries it. SG and KM-C support this in the broader form of §7.5. It would be confirmed if four things hold:

- the router's choice, not merely having a force, carries the code model's gain (RT, item 1);
- choosing at random costs much on code and little on OpenWebText (items 4 and 5);
- the targets that carry code's gain are rarer in OpenWebText, or earn the force less there (item 5);
- a second seed keeps the code gap (reading (a)).

It would be refuted if random routing on code costs about as little as on OpenWebText, or if the 1.0% lies within the spread between seeds.

Queued 2026-12-22, to run after the route-3 work ([route3_design](../productization/route3_design/README.md)). Proposed, not confirmed: each test needs its calls written and confirmed before it runs.

1. **RT, the router's choice on the frozen code model.** Replace the trained selection per query with:
   - 16 sources drawn at random, in three draws;
   - the 16 most recent sources;
   - the trained selection with the target's carriers put in place of its lowest-scored sources, on U.

   Read the cost per target group and distance, on SG's windows. The question is whether the router's choice matters on U at all, and whether the model uses the carriers when it is given them. If random routing costs about what switching the force off costs on U, the value there lies in the choice; if it costs little, it lies in having a force at all. Built on `selection_gain.py`. The per-window mask is already there; random and recent routing need an override of the selected indices. About 40 minutes and 12 GB per variant.
2. **What the router picks on U**, read in the same pass, without an intervention:
   - each selected source's offset from the nearest carrier;
   - whether it holds the query's own token, the earlier occurrence that an induction step would anchor on;
   - its token kind;
   - the force's effect on the target's logit, split by source.
3. **KM-C2, KC2 and KC3 made readable.** Carry the layer-1 fit to the force: more steps and fit windows, and starting values as narrow as the kernel is. Read it by the rule of §4.3, and drop the narrow layer-1 terms one at a time. The question is whether a dense field with terms as narrow as the layer-1 kernel's can stand in for the routed force. About 2 hours at 10 GB.
4. **RT on F3.1,** where the mixture earns back 0.95. If random routing costs little there and much on code, the value of the choice is specific to code. About 2 hours.
5. **The OpenWebText control.** Two parts.
   - The corpora, a few minutes: the share of targets in each group of §3.1 (induction, repeat, first occurrence) and by distance to the last earlier occurrence, in code and in OpenWebText. On code, the targets 65 to 256 tokens from their last occurrence are 10.7% of the whole and carry 47.1% of the routed gain (§7.3).
   - SG's decomposition and RT's routings on a frozen OpenWebText model: the cost of switching the force off, and of random routing, by group and distance.

   The model needs choosing. F3.1 is not a clean control: its gain is landscape shape from its split step (§2). The code recipe's own counterpart on OpenWebText, FO-b-PM2-PMX16, has no twin without the pair force and no mixture arm. Reading its gain over a twin and the mixture's share of it would take those two runs on the GPU, 32,500 steps each. On an A100 80 GB the routed run took 11.0 hours, about 1.22 seconds a step with its evaluations. On code the twin ran at 0.64 of the routed run's time and the mixture at 0.70, so the two would take about 7 and 7.5 hours.

On the GPU, for reading (a): a second seed of FO-b-PM2-CODE and of FO-b-PM2-CODE-NP, 19,250 steps each; the first seeds took 6.3 and 4.0 hours on an A100 80 GB.
