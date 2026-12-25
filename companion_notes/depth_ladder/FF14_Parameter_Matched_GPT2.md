# FF14: the Parameter-Matched GPT-2 at Width 384

**Status (2026-11-29).** Trained on 2026-11-29 (A100 80 GB, 0.43 s per step, 3.9 h, all 32,500 steps). **Settled 44.07**, 8.9% below W2; SR2-NP-L8 is 1.118 times it, so **CP16 misses** (§6). Before the learning-rate decay SR2-NP-L8 was 7 to 10% below FF14; the transformer's lead is made in the decay. CP16 was proposed and not confirmed before the run. Published 2026-11-29 as a reference of the Gen 3 collection: [model card](https://huggingface.co/dimitarpg13/semsimula-ladder-owt-d384-gpt2-matched-ff14). It replaces W512 (width 512), which was dropped before it ran: the author ruled that the comparison keeps the semantic space at 384. Plan: [Conservative_Parity_at_2B_Plan.md](Conservative_Parity_at_2B_Plan.md), §4.1 and Appendix A. At 2.13B and 4.26B tokens (FF14-2B, FF14-4B) it settles at 37.22 and 35.41, and SR2-NP-L8 is 1.045 and 1.048 times it ([Conservative_Parity_at_2B_Plan.md](Conservative_Parity_at_2B_Plan.md), §4.3; [Eight_Layers_at_Four_Billion_Tokens.md](Eight_Layers_at_Four_Billion_Tokens.md)).

**In brief.**
- **The question.** Is SR2-NP-L8 (49.27 at 0.53B tokens) as good as a GPT-2 with the same width, the same depth and the same number of parameters?
- **The model.** GPT-2 at eight layers and width 384, with 6 heads of 64 and untied input and output embeddings, whose feed-forward layers are 5,376 wide (14 times the width) instead of 1,536 (4 times): 76,614,144 parameters, 1.0003 times SR2-NP-L8's 76,594,057.
- **Why first.** It takes a few GPU hours, needs no new code beyond a tag token, and its partner already exists. Its settled number also places the 2B calls CP14 and CP15 before the 2B runs land.

---

## Contents

1. [The design](#1-the-design)
2. [Configuration](#2-configuration)
3. [The build check](#3-the-build-check)
4. [The call](#4-the-call)
5. [Launch and cost](#5-launch-and-cost)
6. [Results](#6-results)

---

## 1. The design

| model | layers | width | feed-forward width | embeddings | parameters | settled at 0.53B |
| --- | ---: | ---: | ---: | --- | ---: | ---: |
| SR2-NP-L8 | 8 | 384 | — | untied | 76,594,057 | 49.27 |
| W2 | 8 | 384 | 1,536 | tied | 33,691,776 | 48.37 |
| **FF14** (this note) | 8 | 384 | 5,376 | untied | 76,614,144 | 44.07 |

- **Against SR2-NP-L8:** the same width (the semantic space of 384), the same depth, the same treatment of the embeddings and the same number of parameters to within 0.03%. At width 384 the two models' embedding matrices are the same size, so the parameters between the embedding and the head match too: 37.82M against 38.00M (FF14 counts its position embedding there; L8 has none).
- **Against W2:** W2's recipe with the feed-forward width raised from 1,536 to 5,376 and the embeddings untied, nothing else.
- **What differs is the shape.** A feed-forward 14 times the width is far from GPT-2's usual 4. At a fixed parameter count the shape of a transformer is generally found to matter much less than its size, but 14 lies outside the range usually studied. FF14 is a parameter control, not a tuned baseline.
- **Why not a wider GPT-2.** Raising the width to 512 (W512) matched the total but not the body; raising it to 640 (W640) matched the body but not the total. Both change the semantic space. FF14 matches both and keeps it.
- **The tied form, FF14-T** (57,315,456 parameters), matches the tied L8 (57,295,369) in the same way; it is proposed for 2B tokens, the author decides.

Settled perplexity is the mean of the last three evaluations (steps 31,500 to 32,500), at context 512, as for every ladder run and GPT-2 reference.

## 2. Configuration

Notebook `colab_matched_gpt2_baseline_openwebtext.ipynb`, Cell 0, against the published baseline:

| setting | published baseline | W2 | FF14 |
| --- | --- | --- | --- |
| `D_MODEL` | 384 | 384 | 384 |
| `N_HEADS` | 6 | 6 | 6 |
| `D_FF` | `4 * D_MODEL` (1,536) | 1,536 | 5,376 |
| `TIE_EMBEDDINGS` | True | True | False |
| `LR` | 6e-4 | 1.2e-3 | 1.2e-3 |
| `LR_SCHEDULE` | `'cosine'` | `'wsd'` | `'wsd'` |
| `TOTAL_STEPS` | 32,500 | 32,500 | 32,500 |

Everything else stays: 8 layers, context 512, batch 32 (16,384 tokens per step, as the ladder), `LR_MIN = 6e-5`, weight decay 0.1, clip 1.0, betas 0.9 and 0.95, warmup to step 1,625 and decay from step 21,125 (the ladder's WSD fractions 0.05 and 0.60), evaluation every 500 steps over 40 batches, seed 0. The training header prints `warmup=2000`: that is `WARMUP_STEPS`, which only the cosine schedule reads; the learning rates in the log follow the WSD fractions (1.18e-3 at step 1,600, the cosine under way at 21,800), as in W2's log.

**Tag:** `_d384_L8_h6_untied_ff5376_wsd_lr0p0012`, which gives the run its own checkpoint and results folders. The `_ff5376` token is new (2026-11-29): Cell 0 adds the feed-forward width to the tag when it is not 4 times the model width. Every existing tag is unchanged; the published baseline's is still empty.

**The learning rate.** 1.2e-3 is W2's peak, chosen by a sweep at the usual feed-forward width. It is kept so that FF14 differs from W2 only in the feed-forward width and the untied head. If FF14 trains unstably or settles above W2, the rate is the first suspect.

## 3. The build check

Run 2026-11-29 on the CPU: the notebook's own Cell 0 with the values of §2, and its Cell 3 model class, built at seed 0, one forward and backward on two random windows of 256 tokens, untied and tied.

| check | FF14 (untied) | FF14-T (tied) |
| --- | --- | --- |
| tag printed by Cell 0 | `_d384_L8_h6_untied_ff5376_wsd_lr0p0012` | `_d384_L8_h6_tied_ff5376_wsd_lr0p0012` |
| config printed | d=384, L=8, heads=6, d_ff=5376 | the same |
| parameters | 76,614,144 | 57,315,456 |
| the notebook's "non-embedding" count | 57,118,848 (it counts the output matrix there) | 37,820,160 |
| loss at initialisation | 10.90 (uniform 10.82) | 10.23 |
| gradients | all finite | all finite |

The published baseline's settings still give an empty tag.

## 4. The call

Proposed 2026-11-29, before the run; **not yet confirmed**. It carries over CP13, which was confirmed against W512 and withdrawn unscored when W512 was dropped.

| id | prediction | proposed |
| --- | --- | ---: |
| CP16 | at 0.53B tokens, SR2-NP-L8 (49.27) is at most 1.02 times FF14's settled perplexity | 25% |

**Reasoning.** SR2-NP-L8 is already 1.019 times W2. The call hits only if FF14 settles at 48.30 or above, at most 0.14% below W2, and a GPT-2 with 2.7 times W2's block parameters is expected to do better than that.

**How it reads.**
- **Hit:** at 0.5B tokens, the conservative model is at parity with a transformer of the same width, depth and parameter count.
- **Miss:** the parameter-matched transformer is ahead at 0.5B by more than 2%. The 2B runs then test whether L8's steeper gain with tokens closes that gap (CP14, CP15).
- **Either way**, FF14's settled number is the 0.5B point of its loss-against-tokens curve and places the 2B calls.

## 5. Launch and cost

Open `colab_matched_gpt2_baseline_openwebtext.ipynb` from GitHub after the tag change is pushed. In Cell 0 set:

```python
D_FF        = 5376
TIE_EMBEDDINGS = False
LR          = 1.2e-3
LR_SCHEDULE = 'wsd'
```

Run Cell 0 → 1 → 2 → 3 → 4 → 5 → 6. Before Cell 5, check that Cell 0 prints the tag of §2 and that Cell 4 reports 76,614,144 total parameters and batch 32 without a fallback warning.

**Expected time.** W2 took about 2.5 h for 32,500 steps. Per token, FF14 does about 1.7 times W2's matrix work (37.8M block and 19.3M output parameters, against 14.2M and 19.3M), so about 4 h, an estimate. Any A100 serves.

## 6. Results

Trained 2026-11-29 on an A100 80 GB from the published notebook with the settings of §2; Cell 0 printed the tag of §2 and Cell 4 reported 76,614,144 parameters and batch 32. 0.43 s per step, 3.9 hours for 32,500 steps; gradient norm at most 0.74 in the logged steps; no warnings. Log: [`matched_gpt_ff5376_0.5B_OWT_32500steps_output.txt`](../../notebooks/conservative_arch/scaleup/results/gpt2_baseline_d384_L8_h6_untied_ff5376_wsd_lr0p0012/matched_gpt_ff5376_0.5B_OWT_32500steps_output.txt).

### 6.1 The settled result and the call

Settled perplexity 44.07 (the evaluations at steps 31,500, 32,000 and 32,500: 44.35, 44.04 and 43.83). The best evaluation is the last, 43.83.

| model | settled | against FF14 |
| --- | ---: | ---: |
| FF14 | 44.07 | 1.000 |
| W2 | 48.37 | 1.098 |
| SR2-NP-L8 | 49.27 | 1.118 |

**CP16 misses:** SR2-NP-L8 is 1.118 times FF14, against the call's 1.02. At 0.53B tokens the transformer of the same width, depth and parameter count is 10.6% ahead.

**Against W2.** Widening the feed-forward layers from 1,536 to 5,376 and untying the head takes GPT-2 from 48.37 to 44.07, 8.9%. The learning rate tuned for W2 serves FF14 without instability.

### 6.2 Where the lead is made: the learning-rate decay

Evaluations by step; the decay starts at step 21,125 in all three runs.

| step | SR2-NP-L8 | W2 | FF14 | SR2-NP-L8 against FF14 |
| ---: | ---: | ---: | ---: | ---: |
| 5,000 | 94.44 | 88.16 | 88.83 | 1.063 |
| 10,000 | 70.30 | 74.30 | 72.01 | 0.976 |
| 15,000 | 63.50 | 70.94 | 67.50 | 0.941 |
| 20,000 | 58.76 | 67.94 | 64.93 | 0.905 |
| 24,000 | 57.21 | 64.33 | 60.73 | 0.942 |
| 26,000 | 52.92 | 60.10 | 55.76 | 0.949 |
| 28,000 | 51.05 | 54.93 | 50.39 | 1.013 |
| 30,000 | 49.34 | 50.67 | 46.29 | 1.066 |
| 32,500 | 49.19 | 48.14 | 43.83 | 1.122 |

The decay gain is the mean log-perplexity over the evaluations from step 19,000 to 21,000 minus the settled log-perplexity, in nats (definition of [SR2_L1_and_Decay_Noise.md](SR2_L1_and_Decay_Noise.md), §1):

| model | perplexity before the decay | settled | decay gain (nats) |
| --- | ---: | ---: | ---: |
| SR2-NP-L8 | 59.21 | 49.27 | 0.184 |
| W2 | 68.01 | 48.37 | 0.341 |
| FF14 | 64.52 | 44.07 | 0.381 |

- **Before the decay the conservative model leads.** At the peak learning rate SR2-NP-L8 is 7 to 10% below FF14 from step 15,000 to the decay start (mean ratio 0.928 from 15,000 to 21,500), and 12% below W2.
- **The decay reverses the order.** The transformers gain about twice as much from it, 0.34 and 0.38 nats against 0.18. SR2-NP-L8 is flat over its last five evaluations (49.34 to 49.19 from step 30,000); FF14 is still improving at the last step.
- **This is the pattern the decay-noise reading predicts.** The decay drains the excess loss that AdamW's gradient noise holds at the peak rate, and the predicted gain grows with the noise the optimizer stores ([SR2_L1_and_Decay_Noise.md](SR2_L1_and_Decay_Noise.md), §5). The wide feed-forward matrices add to that store; the conservative model stores less. The run saved a full checkpoint at step 25,000, in the decay at 75% of the peak rate, and `debug/adam_noise_decay_gain.py` reads its AdamW state ([output](../../notebooks/conservative_arch/scaleup/results/decay_noise/ff14/adam_noise_decay_gain.txt)). The predicted gain is $G_{\mathrm{pred}} = \frac{\eta_{\mathrm{peak}}}{4} \sum_i \sqrt{v_i}$, with $v_i$ the second moment of coordinate $i$ (note §5):

| checkpoint | rate at the checkpoint | sum of square roots of the second moments | predicted gain | measured gain | measured over predicted |
| --- | --- | ---: | ---: | ---: | ---: |
| SR2-NP-L8, step 22,500 | 97% of peak | 831.7 | 0.250 | 0.184 | 0.74 |
| FF14, step 25,000 | 75% of peak | 1,797.6 | 0.539 | 0.381 | 0.71 |
| GPT-2-2B, step 100,000 (note §5) | 75% of peak | 1,861.3 | 0.558 | 0.368 | 0.66 |

FF14 stores 2.2 times SR2-NP-L8's noise (2.2 times outside the vocabulary-sized matrices too: 882.5 against 392.7, of which the two feed-forward matrices carry 632.6) and drains 2.1 times as much. Measured over predicted is 0.71, at the band of 0.72 to 0.74 found before the decay in three models; GPT-2-2B read at the same point of its decay gave 0.66, so a pre-decay reading of FF14 would probably lie a little higher. The noise reading accounts for FF14's larger decay gain: the transformer stores more rate-driven excess at the peak rate, and the decay drains it. The checkpoints stay in the author's download folder.

**For the 2B runs.** At 2B tokens the constant-rate phase is four times longer and the decay is drained once, at the end. The comparison that matters is then the size of the decay gain at each budget as much as the stable-phase level. CP14 and CP15 (FF14 at 2B) stand as proposed; the branch checkpoints of the plan's §4.2 give the stable-phase and decayed values at the same budgets for both models.

