# The Creation Readout's Underflow and the Non-Finite Gradient at Step 59,034

**What this note is.** The record of the one non-finite gradient of the SR2-NP-L8-2B trunk, at step 59,034 (session 3, 2026-12-06), and of its fix. A CPU replay of the step located the first NaN in the backward pass of the registers' creation readout. The readout's constant shift makes the prefix softmax underflow when every score of a prefix is very negative. The register state at such positions then collapses, the next layer's query normalisation amplifies the gradient by up to $10^{12}$, and the clamped prefix sum multiplies it by $10^{30}$, past the largest float32. The fix picks the shift per register row at the first position. It makes the readout exact, keeps it bit-exactly causal, and leaves every row the old readout computed correctly bit for bit as it was. It has been in the trunk since session 4. A second fix keeps a non-finite gradient norm out of the slow watchdog's average. Written 2026-12-07.

## Contents

- [1. The incident](#1-the-incident)
- [2. Definitions](#2-definitions)
- [3. The underflow](#3-the-underflow)
- [4. From the underflow to the NaN](#4-from-the-underflow-to-the-nan)
- [5. The fix: one shift per row](#5-the-fix-one-shift-per-row)
- [6. Checks](#6-checks)
- [7. The watchdog fix](#7-the-watchdog-fix)
- [8. What it means, and the limits](#8-what-it-means-and-the-limits)
- [9. Files](#9-files)

---

## 1. The incident

At step 59,034 the pre-clip gradient norm of the SR2-NP-L8-2B trunk was NaN, while the loss of the step was finite (3.8043). Cell 6 handled the step as designed: it saved the step's weights, micro-batches and random state as a spike bundle (`_step59034_spikebatch.pt`), skipped the optimizer update and went on. The non-finite gradients were in the token embedding `P`, the output matrix `E`, `raw_m_bias`, `raw_logfreq_alpha`, the register embedding and the potential's `depth_code`; the output head (`lm_head`, norm 0.15) and the output bias (0.01) stayed finite. It was the only skipped step of the run to step 89,600.

One side effect lasted: the slow watchdog's moving average of the gradient norm took the NaN in and stayed NaN, which switched the slow watchdog off for the rest of session 3 (§7).

The CPU replay rebuilds the model from the bundle's weights, checks them against the bundle (0 tensors differ) and recomputes the step one sequence at a time ([`replay_nonfinite_step.py`](../../notebooks/conservative_arch/scaleup/debug/replay_nonfinite_step.py), mode `scan`). The mean next-token loss over the 32 sequences equals the bundle's, 3.8043. One sequence of the 32 gives non-finite gradients, sequence 3 of micro-batch 0, in 33 parameter tensors. Its next-token loss is 1.006 nats against 3.8 for the batch: a page of highly repetitive text. Its logits are finite. The other 31 sequences give finite gradients.

## 2. Definitions

The arm has 32 registers per layer, no reverse channel and prefix-causal registers: every position $t$ carries its own register states, built from the tokens at positions $0$ to $t$ only. The code is `FockMultiXiPARFLM._fock_layer_step` ([`parf/model_fock_parf_multixi.py`](../../notebooks/conservative_arch/parf/model_fock_parf_multixi.py)) and `forward_prefix` of the creation gate ([`parf/model_fock_parf_v2.py`](../../notebooks/conservative_arch/parf/model_fock_parf_v2.py)).

**Definition 1 (scores).** At a layer, register $m$ at position $t$ has the state $r_t^m$, and the token there has the state $h_t$. The query, the key and the value are linear maps without bias, per register for the query and the key:

$$q_t^m = r_t^m W_Q^m, \qquad k_t^m = h_t W_K^m, \qquad v_t = h_t W_V.$$

With QK normalisation the score is a cosine times a learned scale capped at 100:

$$s_{m,t} = \sigma_m \frac{\langle q_t^m, k_t^m \rangle}{\max(\lVert q_t^m \rVert, \epsilon) \max(\lVert k_t^m \rVert, \epsilon)}, \qquad \sigma_m = \min(e^{\lambda_m}, 100), \qquad \epsilon = 10^{-12}.$$

So every score lies in $[-100, 100]$. The cap came from the register-temperature runaway ([Register_Temperature_Instability_in_the_Fock_Creation_Gate.md](Register_Temperature_Instability_in_the_Fock_Creation_Gate.md)). In this run the largest scale sits at the cap (`sig_max=100.000@r2` in the step lines), and the scales of the trained registers lie between about 45 and 100.

**Definition 2 (the prefix-causal readout).** The readout of register $m$ at position $t$ is the softmax mean of the values at positions $0$ to $t$, and its peak weight:

$$a_t^m = \frac{\sum_{u \le t} e^{s_{m,u}} v_u}{\sum_{u \le t} e^{s_{m,u}}}, \qquad \alpha_t^m = \frac{\max_{u \le t} e^{s_{m,u}}}{\sum_{u \le t} e^{s_{m,u}}}.$$

The code computes both with a shift $c$ that is constant along the sequence, and with a floor on the prefix sum:

$$Z_t = \max\Big(\sum_{u \le t} e^{s_{m,u} - c}, 10^{-30}\Big), \qquad a_t^m = \frac{1}{Z_t} \sum_{u \le t} e^{s_{m,u} - c} v_u, \qquad \alpha_t^m = \frac{1}{Z_t} \max_{u \le t} e^{s_{m,u} - c}.$$

The shift must not depend on later positions. The usual choice, the maximum over the whole row, cancels in exact arithmetic but makes the rounding at position $t$ depend on future scores, so the causality check would no longer read a literal zero. A constant shift keeps every output at $t$ a bit-exact function of positions up to $t$. The code ran in float32 whatever the model's dtype, and until session 4 it used $c = 40$, after clamping the scores at 40 from above.

**Definition 3 (the register update).** After the readout, the register state and its salience $\beta$ are updated position by position, with the salience decay $\delta = 0.5$:

$$r_t^m \leftarrow \beta_t^m r_t^m + (1 - \beta_t^m) a_t^m, \qquad \beta_t^m \leftarrow \delta \beta_t^m + (1 - \delta) \alpha_t^m.$$

A register is active at a position when its salience exceeds 0.005.

**Definition 4 (the repulsion penalty).** The registers enter the loss through one term only. At every layer, the penalty is the mean squared cosine between the states of distinct active registers at the last position; the loss adds 0.05 times its mean over the eight layers (`_dynamic_repulsion`, `REGISTER_REPULSION_COEFF = 0.05`, kind `gram`). Without a reverse channel nothing else reads the registers: the logits do not depend on them. Their gradient still reaches the whole model, because the keys and values that build the readout are functions of the token states.

## 3. The underflow

With $c = 40$ a term $e^{s - 40}$ falls below the floor $10^{-30}$ when

$$s \lt 40 + \ln 10^{-30} = -29.08.$$

At the first position the prefix has one term. The exact readout there is $a_0^m = v_0$ and the exact peak weight is $\alpha_0^m = 1$, whatever the score. When $s_{m,0} \lt -29.08$ the floor binds, and the code returns

$$a_0^m = e^{s_{m,0} + 29.08} v_0, \qquad \alpha_0^m = e^{s_{m,0} + 29.08},$$

both far below their exact values. Below $s_{m,0} = -63.9$ the term $e^{s - 40}$ is smaller than the smallest float32 subnormal and the code returns exactly 0. The same holds at every later position whose whole prefix stays below the threshold. Figure 1 shows the readout at the first position as a fraction of its exact value.

![The readout at the first position as a fraction of its exact value, against the first score of the row, in float32. With the single shift 40 the fraction falls exponentially below a first score of -29.08 and is exactly 0 below -63.9; with the per-row shift it is 1 everywhere.](../figures/creation_readout_underflow/cru_readout_at_t0.png)

Figure 1. The readout at the first position, relative to its exact value $v_0$, computed op for op in float32. Red: the single shift 40; green: the per-row shift of §5.

The condition is routine in this run. A score of $-29$ needs a cosine of about $-0.3$ at the largest scales, and the scores reach $-83$. On the replay, the floor binds at 6 to 138 of the 16,384 register-position entries of a layer on an ordinary sequence (0.04% to 0.8%), and at 21 to 64 on sequence 3 ([`creation_readout_diag.py`](../../notebooks/conservative_arch/scaleup/debug/creation_readout_diag.py), which swaps in an op-for-op copy of the readout with hooks; the loss stays bit-identical to the scan's). Of the rows the diagnostic lists, most lose only their first position; some lose long prefixes, 102 positions in one row of an ordinary sequence.

## 4. From the underflow to the NaN

**The collapse.** Where the readout comes out near zero, $\alpha$ comes out near zero too, so the salience halves at the next update and the blend gives more and more weight to a readout that is close to zero. The register state at that position shrinks from layer to layer, and the query, linear in it, shrinks with it. Figure 2 shows the smallest query norm per layer on the replay. On sequence 3 it falls from 6.1 to $1.6 \times 10^{-5}$ at layer 3, $2.5 \times 10^{-12}$ at layer 4 and $8.4 \times 10^{-16}$ at layer 5. On two ordinary sequences it falls too, to $4.3 \times 10^{-5}$ at layer 7.

![Smallest query norm per layer on the step-59,034 replay, before and after the fix, for the NaN sequence and two control sequences. Before the fix it falls to 8.4e-16 at layer 5 on the NaN sequence and to 4.3e-5 at layer 7 on the controls; after it, it stays between 6.1 and 6.6 in every layer on all three.](../figures/creation_readout_underflow/cru_query_norm_by_layer.png)

Figure 2. The smallest query norm per layer, over registers and positions, on three sequences of the step-59,034 batch, before the fix (solid) and after it (dashed; the three curves coincide). The dotted line is the normalisation floor $\epsilon$.

**The gain of the normalisation.** The normalised query $\hat{q} = q / \max(\lVert q \rVert, \epsilon)$ has the Jacobian $(I - \hat{q} \hat{q}^\top) / \lVert q \rVert$, of norm $1 / \lVert q \rVert$, capped at $1/\epsilon = 10^{12}$. The backward pass multiplies the gradient by that gain on its way from a score into the register state. On sequence 3 the gradient arriving at the query before its normalisation reaches $3.2 \times 10^{5}$ at layer 4 and $6.0 \times 10^{7}$ at layer 5, against about $3 \times 10^{-8}$ at most on an ordinary sequence (Figure 3, left).

**The floor of the prefix sum.** That gradient passes through the blend of Definition 3 into the readout of the layer below, where $\partial a_t / \partial (\text{numerator}) = 1/Z_t$. At a position where the floor binds this factor is exactly $10^{30}$. On ordinary sequences the incoming gradient is small enough that the product stays finite, although it reaches $3 \times 10^{21}$ at the weighted values $e^{s - c} v_u$ (Figure 3, right, blue). On sequence 3 it reaches $2.95 \times 10^{38}$ at layer 4, just below the largest float32, $3.40 \times 10^{38}$.

![Largest finite gradient per layer in the backward pass of the replay, for the NaN sequence and a control. Left, into the query before its normalisation: up to 6e7 at layer 5 on the NaN sequence, below 1e-7 on the control. Right, at the readout's weighted values: up to 2.95e38 at layer 4 on the NaN sequence, against the float32 maximum; NaN is present from layer 3 down.](../figures/creation_readout_underflow/cru_backward_by_layer.png)

Figure 3. The largest finite gradient per layer on sequence 3 (red) and on an ordinary sequence (blue). The backward pass runs from layer 7 down to layer 0. Crosses mark the layers where the gradient holds NaN.

**The NaN.** In anomaly mode the replay stops at the first operation whose backward returns NaN: the product `weighted_V = exp_s.unsqueeze(-1) * V.float().unsqueeze(1)` of the readout ([`replay_nonfinite_step.py`](../../notebooks/conservative_arch/scaleup/debug/replay_nonfinite_step.py), mode `locate`; `MulBackward0` returned NaN in its first output, the gradient with respect to the exponentials). The numbers fit an overflow in that product's backward at layer 4: the incoming gradient of $2.95 \times 10^{38}$ is multiplied by value entries of up to 7 in size, products of both signs overflow to infinity, and their sum over the value dimension is $\infty - \infty$. The NaN appears from there down: in the gradient into layer 4's queries and in every layer below (the crosses of Figure 3). From the readouts it flows into the keys and values, so into the token states, and from there into every parameter upstream of them. The output head and the output bias are not upstream of the token states in this path; only the next-token loss reaches them, and their gradients stayed finite.

**What the NaN came through.** The whole chain is the repulsion term's gradient: on sequence 3 the term adds $9.9 \times 10^{-5}$ to the loss (its weight 0.05 included), and the next-token loss does not pass through the registers at all. A loss term of order $10^{-4}$ produced the infinite gradient.

**A replay in float64 does not change it.** The step replayed with the model in float64 gives NaN too ([`replay_nonfinite_step.py`](../../notebooks/conservative_arch/scaleup/debug/replay_nonfinite_step.py), mode `f64`). The readout casts its inputs to float32 whatever the model's dtype, so that replay kept the underflow and the floor; it does not show that the cause lies elsewhere.

Why sequence 3 drives the query norms nine orders of magnitude lower than other sequences is not established. Repetitive text gives many nearly identical token states, which could hold a register's scores below the threshold over long prefixes; that is untested.

## 5. The fix: one shift per row

The readout now chooses its shift once per register row, at the first position (commit `9189484`):

$$c_m = \begin{cases} 40 & \text{if } s_{m,0} - 40 \ge \ln 10^{-30}, \\ -35 & \text{otherwise.} \end{cases}$$

The rest of the readout is unchanged. Four properties follow.

**Exact.** For a row with $c_m = 40$, the threshold gives $Z_t \ge e^{s_{m,0} - 40} \ge 10^{-30}$. For a row with $c_m = -35$, every score is at least $-100$, so $Z_t \ge e^{-65} = 5.9 \times 10^{-29}$. The floor never binds, and the readout and the peak weight are the exact prefix softmax up to float32 rounding.

**No overflow.** Scores are clamped at 40, so $s - c_m \le 75$ and every term is at most $e^{75} = 3.7 \times 10^{32}$. Over 512 positions the prefix sum stays below $1.9 \times 10^{35}$, and the weighted sum below $1.4 \times 10^{36}$ with the largest value entry measured on the replay, 7.4; the largest float32 is 240 times higher.

**Causal.** The shift depends on the score at position 0 only, and it is constant along the row. Every output at position $t$ remains a bit-exact function of positions $0$ to $t$.

**Unchanged where it was right.** A row with $c_m = 40$ runs the same operations with the same shift as before, so its outputs and their gradients are bit-identical to the old readout's. Rows the old readout computed correctly do not move, which is what allowed the fix into the running trunk at a session boundary. A single shift of $-35$ for every row would also have been exact, but it would have changed the rounding of every row of every layer.

The code is `_prefix_causal_creation_readout` in [`parf/model_fock_parf_v2.py`](../../notebooks/conservative_arch/parf/model_fock_parf_v2.py); its two callers and the register diagnostics script use it unchanged.

## 6. Checks

**Synthetic scores** ([`verify_creation_readout_shift.py`](../../notebooks/conservative_arch/scaleup/debug/verify_creation_readout_shift.py), CPU, seconds). Scores are drawn as cosines times scales between 45 and 100, with underflow prefixes planted in every third row and one row at $-100$ throughout ($B = 4$, 32 registers, $T = 256$, value width 64). All five checks pass:

| check | result |
| --- | --- |
| rows above the threshold (61 of 128), against the single shift | bit-identical |
| every row, against the exact prefix softmax in float64 | readout relative error 2.0e-6, peak weight 9.6e-7 (single shift: relative error 1.0) |
| against the variant tested on the replay | bit-identical |
| scores and values changed at positions from T/2 on | outputs before T/2 bit-identical |
| a row at -100 throughout | finite gradients (largest 3.2e-3) |

**The replay of step 59,034** ([`creation_readout_fix_test.py`](../../notebooks/conservative_arch/scaleup/debug/creation_readout_fix_test.py), run before the fix entered the model). It compares the old readout, a variant that recomputes only the underflowing positions with a second shift, and the per-row shift, on sequence 3 and on two ordinary sequences:

| sequence | non-finite tensors, before / after | next-token loss | gradient change, ordinary sequences | smallest query norm after |
| --- | --- | --- | --- | --- |
| micro-batch 0, sequence 3 | 33 / 0 | bit-identical | (not defined before) | 6.13 |
| micro-batch 0, sequence 0 | 0 / 0 | bit-identical | 1.6e-4 relative | 6.13 |
| micro-batch 1, sequence 0 | 0 / 0 | bit-identical | 3.0e-4 relative | 6.10 |

The two fixed variants agree to $5.4 \times 10^{-7}$ to $7.1 \times 10^{-7}$ in relative gradient; the per-row shift was adopted because it needs no host synchronisation and no data-dependent shapes. The repulsion penalty moves from $1.1 \times 10^{-6}$ to $2.0 \times 10^{-6}$ and from $6.8 \times 10^{-7}$ to $3.8 \times 10^{-6}$ on the ordinary sequences: the registers no longer collapse, so their states are less alike.

**Anomaly mode with the fix.** The backward pass of sequence 3 runs without a NaN (`locate_fixed_output.txt`, loss 1.0114).

**On the GPU.** Session 4 resumed the trunk from the step-88,843 autosave on an A100 with the fix, over the same batches as session 3 (the batch sampler's state is restored). The logged training losses from step 88,900 to 89,600 agree with session 3's within 0.0011 nats, and the evaluations at 89,000 and 89,500 read 47.60 and 47.25 against 47.62 and 47.26. That is what a change outside the logits should give: the forward of the tokens is the same, and only the registers' gradient differs.

## 7. The watchdog fix

Cell 6 keeps a slow watchdog: an exponential moving average of the pre-clip gradient norm, with weight 0.05, that reloads the best checkpoint after 200 consecutive steps above 50. Until session 4 the average took every step's norm. A NaN norm made the average NaN, every later comparison with the threshold false, and the slow watchdog silent for the rest of the process. The hard trigger, a single step above 500, compares the step's own norm and is not affected; it cannot fire on a NaN either, but a NaN step is skipped anyway. Since commit `e0640e9` the average skips non-finite norms.

## 8. What it means, and the limits

**For the trunk.** The readout was wrong at well under 1% of the register-position entries of each layer, the registers do not reach the logits in this arm, and the only cost was one skipped step and a distorted gradient of the repulsion term, which adds about $10^{-6}$ nats to the loss of an ordinary sequence. The training curve shows nothing of it. The fix leaves the trunk's forward and its next-token gradient as they were.

**For arms with a reverse channel.** The same readout feeds the token dynamics there, so the underflow entered the logits wherever the floor bound. How much it cost those arms has not been measured; it needs scales above about 30 and strongly negative cosines at the start of a row.

**Not bounded by the fix.** In a row just above the threshold the first prefix sum is close to $10^{-30}$, and the backward pass can still multiply an incoming gradient by up to $10^{30}$. The forward there is exact, so the register states do not collapse and the incoming gradients stay small (with the fix the smallest query norm is at least 6.1 on all three replayed sequences, a normalisation gain below 0.2). That is a measurement, not a bound. A larger normalisation floor, say $\epsilon = 10^{-6}$, would cap the normalisation gain at $10^{6}$; it is not applied.

**Not established.** Why sequence 3 collapses so much further than the others (§4).

## 9. Files

| what | where |
| --- | --- |
| replay of the step: scan, anomaly-mode locate, float64 | [`scaleup/debug/replay_nonfinite_step.py`](../../notebooks/conservative_arch/scaleup/debug/replay_nonfinite_step.py) |
| readout diagnostic with hooks | [`scaleup/debug/creation_readout_diag.py`](../../notebooks/conservative_arch/scaleup/debug/creation_readout_diag.py) |
| the two fixed variants on the replay | [`scaleup/debug/creation_readout_fix_test.py`](../../notebooks/conservative_arch/scaleup/debug/creation_readout_fix_test.py) |
| synthetic checks of the adopted readout | [`scaleup/debug/verify_creation_readout_shift.py`](../../notebooks/conservative_arch/scaleup/debug/verify_creation_readout_shift.py) |
| outputs and JSON of every run above | [`results/<2B trunk tag>/nan_replay_step59034/`](../../notebooks/conservative_arch/scaleup/results/cfc_baoab_owt_xi5long_topk16_dt32da16_mh4_aniso_dcvt5x8_vtjoint_cgqk_norc_nophi_xilive_sr2_st130000_L8probe_ob_untied_wsd_e5c_plgate_rep0.05_fockreg0.005_g0.1_baoab_cfc_lowrank_lr0p0012_noattn/nan_replay_step59034/) |
| figures | [`figures/_make_creation_readout_underflow_figs.py`](../figures/_make_creation_readout_underflow_figs.py) |
| the fix | commit `9189484`, `_prefix_causal_creation_readout` in `parf/model_fock_parf_v2.py` |
| the watchdog fix | commit `e0640e9`, Cell 6 of the ladder notebook |

Related: the register-temperature runaway that put the cap of 100 on the scale ([Register_Temperature_Instability_in_the_Fock_Creation_Gate.md](Register_Temperature_Instability_in_the_Fock_Creation_Gate.md)); the cost of the register path in memory and time ([deep_dives/layer_step_and_micro_batching/](../deep_dives/layer_step_and_micro_batching/README.md)); the trunk's plan ([depth_ladder/Conservative_Parity_at_2B_Plan.md](../depth_ladder/Conservative_Parity_at_2B_Plan.md)).
