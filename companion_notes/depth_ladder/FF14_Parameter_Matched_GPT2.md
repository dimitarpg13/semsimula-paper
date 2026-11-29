# FF14: the Parameter-Matched GPT-2 at Width 384

**Status (2026-11-29).** Set up; CPU build check passed (§3); the next GPU run, after PMX-K16-NP. **Call CP16 (§4) is proposed and not yet confirmed.** It replaces W512 (width 512), which was dropped before it ran: the author ruled that the comparison keeps the semantic space at 384. Plan: [Conservative_Parity_at_2B_Plan.md](Conservative_Parity_at_2B_Plan.md), §4.1 and Appendix A.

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

---

## 1. The design

| model | layers | width | feed-forward width | embeddings | parameters | settled at 0.53B |
| --- | ---: | ---: | ---: | --- | ---: | ---: |
| SR2-NP-L8 | 8 | 384 | — | untied | 76,594,057 | 49.27 |
| W2 | 8 | 384 | 1,536 | tied | 33,691,776 | 48.37 |
| **FF14** (this note) | 8 | 384 | 5,376 | untied | 76,614,144 | to run |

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

Everything else stays: 8 layers, context 512, batch 32 (16,384 tokens per step, as the ladder), `LR_MIN = 6e-5`, weight decay 0.1, clip 1.0, betas 0.9 and 0.95, warmup to step 1,625 and decay from step 21,125 (the ladder's WSD fractions 0.05 and 0.60), evaluation every 500 steps over 40 batches, seed 0.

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
