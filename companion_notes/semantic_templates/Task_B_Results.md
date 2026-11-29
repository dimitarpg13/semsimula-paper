# Task B Results: Meaning Set Only by Context

**Status (2026-11-28).** Scored on 2026-11-28, against the gate and the calls the author confirmed the same day, before any model reading ([Task_B_Meaning_Set_by_Context.md](Task_B_Meaning_Set_by_Context.md), §4 and §5). The gate passed on all four models. Two of the five calls hit (TB1, TB5) and three missed (TB2, TB3, TB4). TB5's hit carries no information, because both models it compares are at chance. Readings without a call are reported as leads.

**In brief.**
- **The test.** The premise is the same string at the same position in every version: "If the lender is closed, then the embankment is closed. The bank is closed. Therefore". Only a context sentence before it says what the ambiguous phrase means ("We were talking about money and loans." against "We were walking by the water."). It is modus ponens under one context and its fallacy twin under the other. The pronoun frames work the same way with "He is tired." and two named men.
- **The gate passed.** Token identity, the embedding, the premise's length and the embedding at "Therefore" tie at exactly 0.500 on every pair reading of every model. The words cannot decide.
- **The states at "Therefore" carry who was named, not what the sentence means.** The foil call TB1 hits on GPT-2 (0.90) and L4 (0.63): the state separates a premise whose context names one of the clause's people from one whose context names a third person. Every twin call misses on every model, at every level, including the explicit definitions: "Here, "he" means John." does not make the state at "Therefore" read "He is tired." as "John is tired".
- **This is the opposite of B-logic.** There, the same reader on the same models gave twin readings of 0.75 to 0.80 at the best state when the context defined the whole second sentence ("Here, "the blue flag is up" means that the bank is closed."). The difference is the step in between. In B-logic the context hands over the clause verbatim. In task B the context hands over a referent or a sense, and the state would have to put it into the second sentence and match the result with a clause. None of the four models carries that to "Therefore".
- **Lead: the sense is in the particle states, at least in GPT-2.** The geometry matcher, which reads the clause and connective positions rather than "Therefore", is never below chance on the natural word-sense level. It is above chance on five of GPT-2's nine readings (best 0.81, at the state after two blocks), on three of L4's fifteen and on two of G2's nine, and on none of SR2-NP's. L4's state after one layer also passes both word-sense controls, the only state that does. Its contexts name no clause word, so a mention cannot explain it. It has no call and the matcher's readings go both ways elsewhere, so it needs a registered test.
- **What is left for depth.** The natural word-sense reading improves with model quality (SR2-NP, G2, L4, GPT-2 in that order on the matcher), and nothing reaches "Therefore". SR2-NP-L8 is the next model to run the battery on.

---

## Contents

1. [What was run](#1-what-was-run)
2. [The gate](#2-the-gate)
3. [The calls, scored](#3-the-calls-scored)
4. [The reader at "Therefore", level by level](#4-the-reader-at-therefore-level-by-level)
5. [Leads (no call)](#5-leads-no-call)
6. [What this means](#6-what-this-means)
7. [How it was run, and the files](#7-how-it-was-run-and-the-files)

---

## 1. What was run

- **Items.** The 3,600 premises of [bcontext_items/](bcontext_items/README.md), as reviewed by the author: 20 word-sense frames and 20 pronoun frames, six wordings, eight levels (SX, SN, SCa, SCb for word sense; PX, PN, PCa, PCb for pronouns). The build check passed: within every frame, level, wording and polarity, the particle tokens and their positions are identical (1,440 groups).
- **Models.** SR2-NP (np), the live-gradient L=2 Fock model G2 (g2), the live-gradient L=4 Fock model L4 (l4), and the matched GPT-2 W2 (w2), each at its best checkpoint. These are the same four models as in the B-logic runs and in [GPT2_Template_Battery_Results.md](GPT2_Template_Battery_Results.md).
- **Readings.** These are the readings of [BLogic_Test.md](BLogic_Test.md), unchanged:
  - **The reader at "Therefore".** Task A's clouds ([Summary_State_Test.md](Summary_State_Test.md)) read the state at "Therefore", fitted on the depth premises only.
  - **The geometry matcher.** It reads every vector at the particles, with its clouds fitted on the 60 verbatim development clauses.
- **Pair readings.**
  - **twin:** MP against AC, and MT against DA.
  - **other:** DS1 against DS2, and back.
  - **foil:** each valid form against the version about the third person (pronoun levels only).

  Each pair is the same string under two contexts. Each value is the share of pairs in which the version the context makes valid scores higher on its template; chance is 0.5. Each is a mean over the 20 frames, with a 95% interval from 4,000 resamples of the frames.
- **The call rule.** It was fixed with the confirmation, before any reading (`debug/template_bcontext_calls.py`):
  - **The reader at "Therefore".** For SR2-NP and G2 it is the best of the states after layers 0 and 1. For L4 and GPT-2 it is the best single state.
  - **When a call hits.** Its point estimate is above 0.5 and the lower end of its interval is above 0.5.
  - **Calls that name two levels.** One state must pass both.
- **A shift from the fitting set.** Task A's clouds were fitted on the depth premises, which follow 48 tokens of ordinary text. Here the premise starts after 13 to 25 tokens, depending on the level (in B-logic after 26, and 44 in its control). So "Therefore" stands at positions the reader was not fitted on. All versions of a pair share one position, so the shift cannot favour one version over the other, and the gate's ties are unaffected; it may weaken the readings.

## 2. The gate

**TG1 passed on all four models.** These readings tie at exactly 0.500 on every twin, other and foil reading of every level:
- token identity;
- the embedding read by the geometry matcher;
- the premise's length;
- the embedding at "Therefore".

The 96 check premises match the stored depth premises to within 0.0005 in cosine (largest difference: L4, 0.00049).

The rank reading (is the right template the top one of four) is not a task B reading. The versions of a frame are one string with different valid forms, so a reading that sees only the string is right on some of them whatever the context. Token identity scores 0.50 on it on the word-sense levels and 0.75 on the pronoun levels; neither depends on the context.

## 3. The calls, scored

| id | call | result | the deciding reading |
| --- | --- | --- | --- |
| TB1 | pronoun, explicit (PX): on at least one model, the reader at "Therefore" has a foil reading above 0.5 | **hit** | GPT-2, after seven blocks: 0.90 (0.84 to 0.95); after eight: 0.70. L4, after three layers: 0.63 (0.54 to 0.70). SR2-NP 0.53 and G2 0.45, both at chance |
| TB2 | pronoun binding (PCa and PCb): on at least one model, a twin reading above 0.5 in both | **miss** | closest: L4 after three layers, PCa 0.75 (0.64 to 0.86) but PCb 0.59 (0.48 to 0.71) |
| TB3 | word sense in natural context (SN): on at least one model, a twin reading above 0.5 | **miss** | best: GPT-2 after eight blocks, 0.56 (0.48 to 0.64) |
| TB4 | word-sense binding (SCa and SCb): on at least one model, a twin reading above 0.5 in both | **miss** | best: L4 after one layer, SCa 0.65 (0.49 to 0.80), SCb 0.43 |
| TB5 | GPT-2's best twin reading at "Therefore", averaged over SN, SCa, SCb, PCa and PCb, is above SR2-NP's | **hit, uninformative** | GPT-2 0.508 (after seven blocks) against SR2-NP 0.498 (after one layer): both at chance |

The probabilities given before the run were 60%, 40%, 30%, 40% and 55%. The explicit foil hit as expected. Every twin call missed, including the two given 40%.

## 4. The reader at "Therefore", level by level

**Twin readings.** Each cell is the best state of the call's reader for that level, with its interval. This is a maximum over two to eight states, so it leans above 0.5 by selection.

| model | SX | SN | SCa | SCb | PX | PN | PCa | PCb |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| SR2-NP | 0.47 | 0.53 | 0.55 | 0.46 | 0.52 | 0.62 (0.52 to 0.73) | 0.53 | 0.53 (0.51 to 0.57) |
| G2 | 0.53 | 0.49 | 0.60 | 0.55 | 0.52 | 0.49 | 0.49 | 0.53 |
| L4 | 0.62 (0.55 to 0.71) | 0.51 | 0.65 | 0.62 (0.53 to 0.71) | 0.52 | 0.60 | 0.75 (0.64 to 0.86) | 0.59 |
| GPT-2 | 0.51 | 0.56 | 0.62 | 0.57 | 0.52 | 0.72 (0.55 to 0.88) | 0.54 | 0.56 (0.52 to 0.60) |

Intervals are given where they exclude 0.5. The few that do are scattered across levels and states, with no pattern. At L4's best states some of the same readings fall clearly below 0.5: PX twin 0.28 after three layers, and SX twin 0.37. In B-logic the same reader gave 0.75 to 0.80 at the best state on the explicit and natural levels of every model, and 0.70 to 0.84 on the control at SR2-NP's and L4's early states.

**Foil readings** (pronoun levels only):

| model | PX | PN | PCa | PCb |
| --- | --- | --- | --- | --- |
| SR2-NP | 0.53 | 0.50 | 0.68 (0.59 to 0.78) | 0.77 (0.69 to 0.85) |
| G2 | 0.45 | 0.52 | 0.60 (0.51 to 0.70) | 0.66 (0.52 to 0.80) |
| L4 | 0.63 (0.54 to 0.70) | 0.57 | 0.82 (0.73 to 0.90) | 0.63 (0.56 to 0.70) |
| GPT-2 | 0.90 (0.84 to 0.95) | 0.81 (0.72 to 0.90) | 0.63 (0.55 to 0.70) | 0.56 (0.51 to 0.62) |

## 5. Leads (no call)

### 5.1 The geometry matcher picks up the word sense from a topic, most in GPT-2

The geometry matcher reads the particles: the connective, the two clauses, the second sentence and "Therefore", by their relational coordinates. Its clouds are fitted on premises without any context. On task B its readings respond to the context strongly but in both directions:
- of its 840 pair readings across the four models, 241 have an interval above 0.5 and 160 one below;
- about 21 each way would be expected by chance.

A reading below 0.5 means the context moves the particle states in a way that has nothing to do with the meaning. So a single high value among these readings is weak evidence. What stands out is a level whose readings never go below chance.

**Word sense, natural context (SN), twin.** No reading on any model has an interval below 0.5. Readings above:

| model | readings above 0.5 | best |
| --- | ---: | --- |
| SR2-NP | 0 of 9 | 0.59 (0.47 to 0.72), the first layer's displacement |
| G2 | 2 of 9 | 0.60 (0.52 to 0.68), after one layer |
| L4 | 3 of 15 | 0.70 (0.60 to 0.79), after one layer |
| GPT-2 | 5 of 9 | 0.81 (0.70 to 0.90), after two blocks |

GPT-2's SN readings are above chance after its first, second, third, fourth and sixth blocks.

**Why mention cannot explain it.**
- **No shared word.** The natural contexts share no content word with the clauses; the review page checks this.
- **A plain preference for one context cannot score above chance.** The two contexts trade sides between the two twin pairs: the valid version has the first context in MP against AC and the second in MT against DA. A preference for one context's topic therefore wins one pair and loses the other. Which sense comes first also varies from frame to frame.

So a value of 0.81 over 20 frames needs the particle states to change with the sense the topic selects.

**Why it is a lead and not a finding.**
- **The matcher's readings are not called.** It was the reader at "Therefore" that carried the binding in B-logic, so the calls were set on that reader.
- **The best value is a maximum over states.**
- **The word-sense controls follow on L4 only.** If the particle states carried the sense, an explicit definition naming both senses should do at least as well as a topic. On L4, after one layer, it does: SCa 0.64 (0.52 to 0.76) and SCb 0.69 (0.58 to 0.79), the only state of any model that passes both. On GPT-2, after two blocks, it does not: SCa 0.52 and SCb 0.50.

So L4's state after one layer is the more consistent of the two: it passes the natural level and both controls. GPT-2's is the stronger on the natural level alone. A registered test of this reading would fix the state in advance (GPT-2 after two blocks; L4 and G2 after one layer) and add new frames.

**Word sense, explicit (SX), twin.** The matcher scores this level above chance on every model and almost never below:
- SR2-NP: 4 of 9 readings above, none below;
- G2: 4 of 9 above, none below;
- L4: 9 of 15 above, 1 below;
- GPT-2: 7 of 9 above, none below; best 0.88 with all states read together.

It falls back on the controls SCa and SCb, which name both senses. That is the pattern of a mention: the definition repeats the subject of one clause ("the lender"), and the state at that clause changes when its words were just read. B-logic's matcher showed the same pattern.

### 5.2 The pronoun controls separate the foil on SR2-NP, and invert it on GPT-2

In the controls, a valid version's context names both clause people ("John came into the room while Bill stayed outside."). The foil's context names the third person and both clause people ("Tom came into the room while John and Bill stayed outside."). Here the reader at "Therefore" behaves differently on different models:
- **SR2-NP:** above chance, 0.68 and 0.77 (0.79 and 0.85 with both states read together).
- **G2 and L4:** above chance, at their best states.
- **GPT-2:** above chance after its first block, and below chance on PCa after its fifth to eighth blocks and on PCb after its sixth and seventh: 0.26 and 0.33 after seven blocks; 0.13 for PCa with all states read together.
- **L4 with all states read together:** below chance too, 0.28 and 0.36.

The foil's context differs from the valid one in more than its referent. It names three people, two of them as a conjoined pair. So these readings say that the states respond to the context's form, not which person "he" is. The inversion on GPT-2 is a lead about GPT-2's upper blocks; it is not part of any call.

### 5.3 L4's best twin reading is order-dependent

L4's state after three layers gives the pronoun twin 0.75 when the bound person is named first (PCa). It gives 0.59 when the bound person is named last (PCb), an interval that includes chance. On the explicit pronoun level the same state is at 0.28, below chance. A state that carried the referent would not change sign with the wording of the definition.

### 5.4 Why GPT-2 passes TB1 and the two-layer models do not

**The question.** The explicit definition worked in B-logic, where the ladder models were at least as good as GPT-2. Why does GPT-2 score 0.90 on PX's foil while SR2-NP and G2 stay at chance?

**At equal depth GPT-2 is not ahead.** The foil reading on PX, state by state:

| model | after 1 | after 2 | after 3 | after 4 | after 5 | after 6 | after 7 | after 8 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| SR2-NP | 0.44 | 0.53 | | | | | | |
| G2 | 0.45 | 0.42 | | | | | | |
| L4 | 0.44 | 0.50 | 0.63 | 0.50 | | | | |
| GPT-2 | 0.44 | 0.51 | 0.45 | 0.46 | 0.48 | 0.50 | 0.90 | 0.70 |

After one to six blocks GPT-2 is at chance, like the two-layer models. Its high score appears only after the seventh block. L4 reaches 0.63 after its third layer, where GPT-2 is still at 0.45. So the difference is depth: the two-layer models stop where GPT-2 has not yet started. On B-logic's explicit foil, GPT-2 also started late (0.42 and 0.50 after one and two blocks, then 0.85 after three), but there the ladder models were already at 0.73 to 0.91 after one or two layers.

**Why task B needs more depth than B-logic: the foil differs by one name.**
- **In B-logic** the valid context repeats a whole clause of the premise ("Here, "the blue flag is up" means that the bank is closed."). The foil's context gives a clause that is not in the premise. The two versions differ by a clause's worth of words, and those words recur in the premise or do not.
- **In PX** the two contexts are "Here, "he" means John." and "Here, "he" means Tom.". They differ by one name. To separate them, the state has to register whether that one name occurs among the clauses: a match between one earlier token and the premise.

**What the states show.** For each pair of versions, the distance between the two states at "Therefore" was measured, divided by the typical distance between premises of different frames. The context is the only difference within a pair. MP is compared with the foil and with its twin AC.

| model, state | PX: MP against foil (John against Tom) | PX: MP against AC (John against Bill) | B-logic: MP against foil |
| --- | ---: | ---: | ---: |
| SR2-NP, after 1 | 0.11 | 0.10 | 0.24 |
| SR2-NP, after 2 | 0.45 | 0.41 | 0.34 |
| G2, after 1 | 0.05 | 0.05 | 0.12 |
| L4, after 3 | 0.07 | 0.06 | 0.14 |
| GPT-2, after 2 | 0.10 | 0.09 | 0.19 |
| GPT-2, after 7 | 0.20 | 0.15 | 0.28 |

Two things stand out.
- **The context moves the early states about half as much as in B-logic.** One name moves the state less than a whole clause.
- **In the ladder models, swapping in the stranger moves the state no more than swapping in the other clause person** (SR2-NP after one layer 0.11 against 0.10; L4 after three layers 0.07 against 0.06). The state registers which name the context gave, but not whether that name is in the clauses. GPT-2's state after the seventh block is the first in which the stranger moves it clearly more than the other clause person (0.20 against 0.15). That is the state where its foil reading jumps to 0.90.

**A hypothesis, not tested.** Matching one earlier token against the premise is what attention does directly: a head can look up "Tom" among the earlier tokens. The ladder models read here have no attention (the `noattn` arms). Their context reaches "Therefore" through the context channel and, in G2 and L4, the Fock registers. Either route summarises the past, and a single name is a small part of that summary, while a repeated clause is not. On this reading, the first ladder model with GPT-2's depth, SR2-NP-L8, is the fair comparison. A direct test would vary how much of the premise the context repeats: the name alone, the name with the predicate ("Here, "he" means John, who is tired."), and the whole clause.

## 6. What this means

**Binding by definition does not compose.** In B-logic, the states at "Therefore" of all four models carried which clause the context bound the second sentence to, even when the context named both clauses. In task B they carry nothing of the kind, even when the context is an explicit definition:
- B-logic's definition gave the meaning of the whole second sentence, as a clause the premise repeats word for word;
- task B's definition gives the meaning of one phrase inside the sentence.

To use it, the state has to put "John" in place of "he", or "the lender" in place of "the bank", and match "John is tired" with the clause. None of the four models, at two, four or eight layers, carries the result to "Therefore".

**Who was named reaches "Therefore"; what it means does not.** The foil readings (TB1, and the natural pronoun foil on GPT-2, 0.81) show that the state at "Therefore" knows whether the context named someone who is in the clauses. GPT-2 has this most clearly, L4 less so, and the two-layer models not on the explicit level. This is mention, the weaker of the two things §1 of the design note defines.

**The word sense may be in the particle states.** The lead of §5.1 is the only reading in task B that cannot be a mention. It grows with model quality, and it is strongest in GPT-2, the best language model of the four (48.37 against SR2-NP's 58.51). If it holds under a registered test, it says that the sense of "the bank" set by a topic is present at the clause positions, and that the summary at "Therefore" does not pick it up.

**Against the design note's outcome table** ([Task_B_Meaning_Set_by_Context.md](Task_B_Meaning_Set_by_Context.md), §6):
- **"TB1 hits, TB2 misses: the states carry who was named, not who "he" is."** This is the outcome.
- **"Everything misses at two layers: the question goes to depth."** This holds too, and L4 and GPT-2 (eight blocks) do not change it at "Therefore". SR2-NP-L8 is the next model.

## 7. How it was run, and the files

```bash
cd notebooks/conservative_arch/scaleup
python3 debug/template_bcontext_items.py                                         # the 3,600 premises; particles identical in all 1,440 groups
python3 debug/template_analogy_test.py RUN FOLDER name=np vec=1 bank=bcontext     # extraction; also g2, l4 and w2 (the matched GPT-2)
python3 debug/template_analogy_analysis.py DEPTHDIR RUN results/template_matcher np,g2,l4 gates items=template_bcontext_items tag=bcontext
python3 debug/template_analogy_analysis.py DEPTHDIR RUN results/template_matcher np,g2,l4 items=template_bcontext_items tag=bcontext
python3 debug/template_summary_state.py VECDIR results/template_matcher np,g2,l4 analogy=RUN items=template_bcontext_items tag=bcontext
python3 debug/template_bcontext_calls.py results/template_matcher np,g2,l4,w2      # TG1 and TB1 to TB5
```

GPT-2 was run with the same commands, its depth and vector premises taken from its own extraction ([GPT2_Template_Battery_Results.md](GPT2_Template_Battery_Results.md), §6). A dry run of 160 premises on SR2-NP came first. The extraction took 10 minutes for SR2-NP, 13 for G2, 2 for GPT-2 and 24 for L4 on eight threads. The scoring took 21 minutes.

Files, in `notebooks/conservative_arch/scaleup/results/template_matcher/`:
- `template_bcontext_gates_{np,g2,l4,w2}.json` and `template_bcontext_gates.txt`: the gate, token identity only;
- `template_bcontext_{np,g2,l4,w2}.json` and `template_bcontext.txt`: the geometry matcher on every reading;
- `template_summary_state_bcontext_{np,g2,l4,w2}.json` and `template_summary_state_bcontext.txt`: the reader at "Therefore";
- `template_bcontext_calls.json` and `template_bcontext_calls.txt`: TG1 and the calls, with every reading at "Therefore";
- `template_bcontext_extraction.log`: the queue.

The extracted states (about 1.1 GB) are not kept in the repository.
