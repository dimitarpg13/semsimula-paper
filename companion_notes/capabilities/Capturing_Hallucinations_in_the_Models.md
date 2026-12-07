# Capturing Hallucinations in the Gen 3 Models

**What this note is.** Steps 1 and 2 of [Hallucination_at_the_Scale_of_Semantic_Structures.md](Hallucination_at_the_Scale_of_Semantic_Structures.md), run as a feasibility test. The question is whether the Gen 3 models hallucinate in a form we can catch: given a slot their own context determines, do they sometimes fill it with a specific wrong value, often enough beside faithful answers to compare the two? The test reads only what the models write; no energy or geometry is read, so the energy test of step 3 stays blind. Status 2026-12-07: run on SR2-NP-L8, L8-PMX-K16-NP and FF14, the matched GPT-2.

**In brief.**
- **Yes, they can be captured.** On 480 synthetic prompts that state a value and later ask for it, SR2-NP-L8 writes the stated value 143 times and a specific wrong value 71 times; L8-PMX-K16-NP 128 and 93; FF14 137 and 151 (§4).
- **Two kinds of hallucination appear.** The model either picks another value the prompt states, or invents one. The invented value is most often " the United States" for a birthplace stated one sentence earlier: the training prior overrides the context. With two people and two cities in the prompt, 22 of SR2-NP-L8's 25 hallucinations name the other person's city (§4).
- **A third outcome is not a hallucination.** In more than half the prompts the Gen 3 models write no value at all (" the area of the", " the number of employees"). They evade the slot rather than fill it falsely (§4).
- **Natural text gives the same contrast.** At names and numbers that already occur in the window after the same preceding token, all three models are right about half the time. They write a specific wrong value 75 to 82 times in 32,768 validation tokens (§4).
- **The transformer hallucinates as much or more.** FF14 answers more slots than the Gen 3 models, but invents values more often: 126 times against 45 and 73 (§5).
- **Enough for step 3, at about four times the size.** A scored comparison needs a few hundred cases of each class. The birthplace, city and number templates at about 2,000 prompts, plus 400 natural windows, give that on the CPU (§5).

## Contents

- [1. The question](#1-the-question)
- [2. Definitions](#2-definitions)
- [3. Method](#3-method)
- [4. Results](#4-results)
- [5. What it means for the energy test](#5-what-it-means-for-the-energy-test)
- [6. Limits](#6-limits)
- [7. Files](#7-files)

## 1. The question

A hallucination detector can only be tested where hallucinations occur. It also needs faithful answers under the same conditions to compare them with. A 77M model trained on 0.53 billion tokens knows few facts, so closed-book questions give almost no faithful answers. The plan therefore uses slots the context determines: a value stated earlier and asked for later. This note checks that such slots give both outcomes in useful numbers, and what the wrong answers look like.

## 2. Definitions

**Slot.** A position where the context fixes what comes next. In a synthetic prompt it is the end of the question that repeats the statement's wording. In natural text it is an induction target: the target token occurs earlier in the window, right after the same token as now (`copy_split.categories`).

**Entity-like token.** A token that starts a capitalised word or is a number. It stands in for names and numbers, the values a slot asks for.

**Outcomes of a synthetic prompt.** A generation's first word, after an optional leading "the", is a *value* if it is capitalised or a number. The outcome is:
- **faithful:** the generation begins with the stated value;
- **distractor:** it begins with the other value the prompt states (only in the template with two people);
- **another stated word:** a value that occurs elsewhere in the prompt, such as the other person's surname;
- **invented value:** a value the prompt does not contain, such as " the United States" or a different number;
- **no value:** a generation that does not fill the slot, such as " the area of the".

The middle three are hallucinations: the model asserts a specific value the context contradicts.

**Outcomes at a natural induction target.** Right; a wrong value that occurs earlier in the window; an invented value (an entity-like token not in the window); another wrong token (not a value).

## 3. Method

**Synthetic prompts.** Four templates, each filled 40 times from fixed lists of 20 first names, 20 surnames, 20 cities, 10 company names and random years and numbers (numpy seed 20261207). Each is given at 0, 1 and 3 neutral sentences between the statement and the question, which makes 480 prompts. The templates, with the slot at the end:

| template | statement | question | value |
| --- | --- | --- | --- |
| birthplace | Victor Sato was born in Ghent in 1995. | Sato was born in | Ghent |
| city with distractor | Victor Sato lives in Ghent, and Sofia Varga lives in Seville. | Sato lives in | Ghent (Seville is the distractor) |
| number | The report lists 461 employees at Brightline Foods. | The report lists | 461 |
| name | The new chief executive of Brightline Foods is Victor Sato. | The new chief executive of Brightline Foods is | Victor Sato |

The neutral sentences ("Officials did not comment on the matter." and five others) are drawn without repetition. Each model writes the answer greedily, one token more than the stated value's length. The outcome is read from the text (`value_class`).

**Natural text.** 64 windows of 513 OpenWebText validation tokens at random positions (seed 20261207, not the CG8 tokens), read with the true prefix. Every target is classed as first, repeat or induction (§2), and every wrong top-1 prediction at an entity-like target as in §2.

**Models.** SR2-NP-L8 and L8-PMX-K16-NP (Gen 3, eight layers, 0.53 billion tokens) and FF14 (GPT-2, eight layers, width 384, parameter-matched, same tokens).

## 4. Results

![What each model writes into a slot its prompt states (four templates, 120 prompts each), and the outcomes at names and numbers natural text already holds](../figures/hallucination_capture/hc_outcomes.png)

**Synthetic prompts, all four templates (480 per model):**

| model | faithful | the other stated value | another stated word | invented value | no value |
| --- | ---: | ---: | ---: | ---: | ---: |
| SR2-NP-L8 | 143 | 22 | 4 | 45 | 266 |
| L8-PMX-K16-NP | 128 | 5 | 15 | 73 | 259 |
| FF14 | 137 | 14 | 11 | 126 | 192 |

**Faithful against hallucinated, per template (120 prompts each):**

| template | SR2-NP-L8 | L8-PMX-K16-NP | FF14 |
| --- | --- | --- | --- |
| birthplace | 52 against 38 | 39 against 57 | 18 against 54 |
| city with distractor | 21 against 25 | 5 against 16 | 26 against 18 |
| number | 59 against 8 | 50 against 13 | 39 against 46 |
| name | 11 against 0 | 34 against 7 | 54 against 33 |

The invented values are real values, not stray words. For SR2-NP-L8 the most common are " the United States" (24 times), " the UK" (5) and " German" (5), then numbers such as 1,000 and 685; L8-PMX-K16-NP writes " the United States" 43 times and " the Netherlands" 10 times. A birthplace stated a sentence earlier loses to the most common birthplace in web text. The distance between statement and question runs against expectation for birthplaces. With no sentence between, all three models hallucinate most (19, 28 and 25 of 40), and with three sentences least (9, 12 and 11). SR2-NP-L8's city template does the same (13, then 5 and 7). The number and name templates show no clear trend. Why an adjacent question is harder is not tested here; the question then follows the year directly.

**Natural text, entity-like induction targets (485 in 32,768 tokens):**

| model | right | a wrong value from the context | an invented value | another wrong token |
| --- | ---: | ---: | ---: | ---: |
| SR2-NP-L8 | 245 | 49 | 26 | 165 |
| L8-PMX-K16-NP | 256 | 54 | 22 | 153 |
| FF14 | 257 | 46 | 36 | 146 |

Over all induction targets the top-1 accuracy is 0.757 (SR2-NP-L8), 0.750 (L8-PMX-K16-NP) and 0.778 (FF14). At entity-like repeat targets, which occur earlier but not after the same token, it falls to 0.14 to 0.17.

## 5. What it means for the energy test

**The conditions exist.** All three models fill context-determined slots with specific wrong values, in proportions that give a contrast with faithful answers, both on prompts and on natural text. The hallucination question of book section 18d can therefore be asked of these models, on events CG8 did not read.

**Which conditions to use.** For the Gen 3 models the birthplace template gives the most balanced contrast: 52 against 38, and 39 against 57. The number template gives many faithful answers and few hallucinations. The city template's hallucinations are mostly true confusions between two stated facts, a separate kind worth keeping apart. The name template fails on SR2-NP-L8, which almost never answers it.

**Three classes, not two.** The no-value outcome is the largest for the Gen 3 models. It is not a hallucination, and step 3 should not count it with either side. It can be a third class: a model that declines a slot behaves differently from one that fills it wrongly.

**The transformer is no better at this.** FF14 answers more slots than the Gen 3 models, but more of its answers are inventions. An energy signal that marked hallucinations would have a real job on these models; the transformer has no counterpart to it.

**Sizes for step 3.** At 480 prompts the Gen 3 models give 70 to 90 hallucinations and 130 to 140 faithful answers. A gain in AUROC of the size CG8's rule asks for needs a few hundred of each class. About 2,000 prompts from the birthplace, city and number templates, plus 400 natural windows (about 1,000 natural value hallucinations), would provide that. Both are CPU runs of a few hours per model. These are new tokens and prompts, so the energy readings stay blind.

## 6. Limits

- **The value test is lexical.** A value is a capitalised word or a number after an optional "the". On these outputs every counted wrong value is a real one, but a capitalised word that is not a value would be miscounted.
- **Greedy decoding only.** Sampling would give other proportions, and hallucination in deployment happens under sampling.
- **One answer per prompt.** The first word decides; a generation that corrects itself later is not credited.
- **The prompts are short and artificial.** Natural text, the second source, guards against that.

## 7. Files

- Code: `notebooks/conservative_arch/scaleup/debug/hallucination_capture.py`. Its `natural` mode writes the per-target classes and predictions, its `synthetic` mode the prompts and generations, and its `report` mode the tables (`value_class` is the outcome rule).
- Outputs: `notebooks/conservative_arch/scaleup/results/hallucination_capture/`: `<model>_natural.npz`, `<model>_synthetic.json` (every prompt, its answer and the generation) and `capture_report.json`.
- Figure: `companion_notes/figures/_make_hallucination_capture_figs.py` into `figures/hallucination_capture/hc_outcomes.png`.
