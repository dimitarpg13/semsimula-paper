# Local Edits by Inserting Wells

**What this note is.** A proposal: change what a trained conservative model completes in one region of its state space by inserting a well, so that the edit's effect decays with distance from that region. What it rests on, what in the Gen 3 design complicates it, and the test that decides it. Status 2026-12-04: proposal; it depends on the bank-as-memory test (FO-b-K2-R6), which has not run.

## 1. The capability

A fact or a behaviour is edited by adding a Gaussian well to a layer's potential: a centre at the hidden state the edited context produces, a depth that sets how strongly it redirects, and a precision that sets how far its influence reaches. Outside a few widths of the centre the well's force is exponentially small, so tokens whose states lie elsewhere are not affected. The edit is one added term, readable and removable.

Edits to a transformer (ROME, MEMIT) change MLP weights that every token passes through; their side effects are measured after the fact, not bounded by construction.

## 2. What it rests on

- **The bank is local.** From layer 1 on, the four strongest of the eight wells carry each token's whole curvature, and with the exact solve at layer 0 and those four at the other layers the model is unchanged ([05_Route_2_Dominant_Wells.md](../productization/eigensolves_optimization/05_Route_2_Dominant_Wells.md)).
- **The potential is explicit.** Each well's force and potential are closed-form, so an inserted well enters the step exactly as a trained one does.

## 3. What the Gen 3 design complicates

- **The wells are generated, not stored.** In Gen 3 each token's wells are computed from its own context by the well generator and rebuilt at every layer. There is no fixed list of wells to append to. An edit is either a fixed well, the same for every token, placed where the edited contexts' states go, or a well gated on a feature of the context.
- **The well frame does not read meaning.** The coordinates of a token relative to its wells read logical form at chance ([Why_the_Well_Frame_Does_Not_Read_Meaning.md](../semantic_templates/Why_the_Well_Frame_Does_Not_Read_Meaning.md)), so a region of state space is not known to correspond to a fact. Whether the bank holds content at all is what the bank-as-memory test asks.

## 4. The test that decides it

After FO-b-K2-R6: on a set of edits fixed in advance (a context and the completion to impose), insert one well per edit and measure the edit's success (the probability of the imposed completion), its locality (the change of perplexity on unrelated validation text and on paraphrases and near neighbours of the edited context), and the same two for a ROME-style edit of GPT-2 W2. The capability is real if, at equal success, the well edit changes unrelated text less. Calls to set before the edits are read.
