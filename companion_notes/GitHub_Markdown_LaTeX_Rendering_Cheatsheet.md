# GitHub Markdown Rendering Cheatsheet (KaTeX + Mermaid)

<!-- lint-disable §18a -->
<!-- This document is *about* the entity rules, so it must quote the
     broken forms verbatim. §18a is suppressed here and nowhere else;
     see §18a below for what it checks. -->


A reference for writing LaTeX math **and** Mermaid diagrams in Markdown files that render correctly on GitHub (and similar renderers). Every rule here was confirmed by observing an actual rendering failure on `github.com`.

The cheatsheet has two parts:

- **Part I — KaTeX math rendering** (rules §1–§13, §19, §25–§35): inline math and display `$$...$$` math. Inline is `$...$` on GitHub but **must** be `\\( ... \\)` on Hugging Face — see §5b before writing a model card.
- **Part II — Mermaid diagram rendering** (rules §14–§18, §20–§24, including §22a): ` ```mermaid ` fenced blocks.

---

# Part I — KaTeX math

---

## 1. Spacing commands render as punctuation — remove them

| Do not use | Renders as | Use instead |
| ---------- | ---------- | ----------- |
| `\;` | `;` (semicolon) | nothing, or `\quad` for large gaps |
| `\,` | `,` (comma) | nothing (operators carry their own spacing) |

**Rule:** never use `\;` or `\,` as spacing modifiers around operators in display or inline math. Math-mode operators (`=`, `\le`, `\ge`, `\approx`, `\sim`, `-`, `+`, etc.) carry correct spacing automatically.

```latex
% Bad
I(s_0; s_\ell) \;\le\; \dim M \cdot \log_2(L_M/\epsilon) \;-\; \frac{\ell \cdot \gamma}{\ln 2}

% Good
I(s_0; s_\ell) \le \dim M \cdot \log_2(L_M/\epsilon) - \frac{\ell \cdot \gamma}{\ln 2}
```

---

## 2. `\operatorname` is blocked — use alternatives

`\operatorname{...}` is explicitly disallowed by this renderer and produces a pink error block.

| Do not use | Use instead |
| ---------- | ----------- |
| `\operatorname{div} F` | `\nabla \cdot F` (physics notation) |
| `\operatorname{tr} A` | `\mathrm{tr}(A)` (parens provide visual separation) |
| `\operatorname{diam}(K)` | `\text{diam}(K)` |
| `\operatorname{grad} f` | `\nabla f` |

**Rule:** use `\nabla \cdot`, `\nabla`, `\mathrm{...}(...)`, or `\text{...}` as replacements. Always use explicit parentheses around the argument when using `\mathrm` or `\text` so there is no ambiguity about spacing.

```latex
% Bad
\operatorname{div} F = -\dim M \cdot \gamma

% Good
\nabla \cdot F = -\dim M \cdot \gamma
```

---

## 3. `$\sim$100%` and similar in table cells — the digit after the closing `$` breaks it, not the table

Observed first in a table: `$\sim$100%` in a cell printed as source, dollar signs included. Probed through the Markdown API on 2026-12-30, the failure is §35's, not the table's. A digit straight after the closing `$` leaves the span as source in a paragraph too, and with a space after the `$` the span renders in a cell too:

| Source | In a paragraph | In a table cell |
| ------ | -------------- | --------------- |
| `$\sim$100%` | source | source |
| `$\sim$ 100%` | math | math |
| `$\approx$50` | source | source |
| `$\approx$ 50` | math | math |

The same probe rendered every short span tried in a cell: `$\le$`, `$K$`, `$\lambda_t / (1 - \alpha_j)$`, two spans in one cell (`$\alpha_j^{t+1}$ and $\lambda_t$`), and a symbol under a header word, `gain<br>$\lambda_t$`. A table row is one source line, so §5's underscore count and §12's pairing run across all the cells of a row.

**Rule:** in a cell, as in a paragraph, put a space or punctuation after the closing `$` (`$\sim$ 100%`), or use plain text (`~100%`). Keep cells to short symbols; a long formula reads better in display math outside the table. `_ghlint.py` reports every span in a cell as **R3**, a prompt to check the row against §5, §12, §34 and §35, and the glued digit as **Rglue**.

---

## 4. Inline math inside italic spans breaks — remove the italic wrapper

GitHub's Markdown parser resolves `*...*` italic spans **before** handing text to the math renderer. Any `$...$` expression inside an italic span is therefore processed as Markdown first; the resulting mangled text is then passed to KaTeX, which cannot parse it. The math silently renders as raw literal text (e.g., `$h_t$` appears verbatim).

This applies at **both levels**:

- **Paragraph-level italic:** a whole paragraph wrapped in `*...*`.
- **Inline italic clause:** a phrase or sentence wrapped in `*...*` inside an otherwise normal paragraph. This is the most common silent failure — the clause looks fine in the source but the math inside it is not rendered.

```markdown
<!-- Bad: entire paragraph italic -->
*Companion to `docs/foo.md`. Derives $D^\ast$ in closed form.*

<!-- Good: plain text, no italic wrapper -->
Companion to `docs/foo.md`. Derives $D^\ast$ in closed form.
```

```markdown
<!-- Bad: inline italic clause containing math -->
The test asks: *is $h_t$ alone sufficient for predicting $h_{t+1}$?*

<!-- Good: remove the italic markers; the question reads clearly in plain text -->
The test asks: is $h_t$ alone sufficient for predicting $h_{t+1}$?
```

**Rule:** never wrap a clause or sentence in `*...*` (or `_..._`) if it contains `$...$` math expressions or backtick code spans. Use plain text. If emphasis is needed, restructure the sentence so the emphasised fragment contains no math (e.g., use **bold** for a keyword before or after the math).

---

## 5. Multiple underscores in one inline `$...$` expression — break it up

GitHub's Markdown parser pairs `_` characters as italic delimiters *before* the math renderer processes the expression. A long inline expression like `$s_\ell = (x_\ell, \dot x_\ell, \xi_\ell, \mathfrak{m}_\ell, \theta_\ell)$` has five underscores; the parser may pair the 4th and 5th as `_italic_`, stripping both subscripts.

**Symptoms:** subscripts disappear from the rendered output mid-expression.

**Fix options (in order of preference):**

1. Break into several shorter expressions, each with ≤ 2 underscores:
```markdown
<!-- Bad -->
The state $s_\ell = (x_\ell, \dot x_\ell, \xi_\ell, \mathfrak{m}_\ell, \theta_\ell)$ lives in...

<!-- Good -->
The state $s_\ell$ — with components position $x_\ell$, velocity $\dot{x}_\ell$,
context $\xi_\ell$, mass $\mathfrak{m}_\ell$, and parameters $\theta_\ell$ — lives in...
```

2. Move the expression to a display block `$$...$$` where the parser is less aggressive.

3. Replace complex subscript notation with plain-text description and a reference to the EOM document.

---

## 5a. A lone `*` (superscript/optimality star) inside math — use `\ast` instead

The same pre-processing GitHub applies for `_` (rule 5, rule 12) also applies to a literal `*`: GitHub's Markdown parser pairs single `*` characters as italic delimiters **before** KaTeX ever sees the content, and it does this across the whole paragraph, not just within one `$...$`/`$$...$$` span. A pattern like `R^{*}` used twice in nearby text or equations — e.g. once in `$$R^{*} = \arg\min_{R \in O(d)} \dots$$` and again a few lines later in `$x_C = R^{*} x_P$` — gives the parser two lone `*` characters to pair as an italic open/close span. Everything between them (including the intervening display equation) gets swallowed by the emphasis pass, and KaTeX receives mangled/truncated input, typically failing with:

> **Extra close brace or missing open brace**

**Symptom:** the equation renders as a pink error box, and the "raw" fallback text GitHub shows underneath has the `*` characters silently replaced by `_` (a visible fingerprint that the Markdown emphasis pass — not KaTeX — is what actually broke the input).

```latex
% Bad — two lone "*" characters (one per R^{*}) let the Markdown parser
% pair them as italic delimiters across the whole span between them
$$
R^{*} = \arg\min_{R \in O(d)} \lVert R E_P - E_C\rVert_F = U V^\top,
\qquad
x_C = R^{*} x_P.
$$

% Good — \ast is a first-class KaTeX command, renders identically,
% and contains no literal "*" for the Markdown parser to pair
$$
R^{\ast} = \arg\min_{R \in O(d)} \lVert R E_P - E_C\rVert_F = U V^\top,
\qquad
x_C = R^{\ast} x_P.
$$
```

**Rule:** never use a bare `*` inside `$...$` or `$$...$$` math (common in optimality notation like `R^*`, `w^*`, `\theta^*`, or swept-value notation like `\gamma^*`). Always write `\ast` (or `\star` if the five-pointed-star glyph is intended instead of the asterisk glyph). This is safe even when only one `*` appears in the whole document, but it is *mandatory* whenever the same starred symbol is reused more than once, since a single unpaired `*` will happily pair with any other lone `*` anywhere later in the rendered page.

---

## 5b. Hugging Face model cards do not render `$...$` inline math — use `\\( ... \\)`

GitHub renders inline math written as `$x$`. **Hugging Face does not.** On a
model card the single-dollar delimiters are not recognised at all: the card
prints the dollar signs and the LaTeX source verbatim, in body text. Display
math `$$...$$` renders on both, which is what makes this hard to spot — an
equation block above a paragraph renders perfectly while every inline span in
the paragraph beneath it comes out as source.

**Symptom:** a paragraph reads `$V_\theta$ is the pointwise scalar potential,
$V_\phi$ the pairwise one` in the rendered page, dollar signs and all, with
the `$$...$$` equation directly above it rendered correctly.

**This is not rule 5 or rule 12.** Those describe the Markdown emphasis pass
mangling underscores, and they leave the delimiters consumed and the *math*
broken. Here the delimiters themselves survive into the output, and spans
with no underscore at all — `$h$` — fail identically. Underscore count is
irrelevant; the delimiter is the whole story.

```markdown
<!-- Bad: renders verbatim on Hugging Face -->
$V_\theta$ is the pointwise scalar potential and $h$ the token state.

<!-- Good: renders on Hugging Face and on GitHub -->
\\(V_\theta\\) is the pointwise scalar potential and \\(h\\) the token state.
```

Note the **doubled** backslash. The Markdown escape pass consumes one, so
`\\(` in the source reaches KaTeX as `\(`. A single `\(` is eaten and the
math disappears.

**Rule:** in any file destined for a Hugging Face model card or collection,
write inline math as `\\( ... \\)` and reserve `$$ ... $$` for display
blocks. Never use `$...$`. `\\( ... \\)` is also accepted by GitHub, so a
document that must render in both places should use it throughout.

**Confirmed in the wild.** The gamma-sweep cards (118 inline spans, all
`\\( ... \\)`) have always rendered correctly. The ladder cards shipped
2026-09-27 with eight `$...$` spans per card and every one printed as source;
converting the delimiters, changing nothing else, fixed all five.
`_ladder/build_cards.py` now refuses to write a card containing single-`$`
inline math, so the generator cannot regress.

---

## 6. `\|...\|` (double-bar norm) inside inline math — avoid in prose

`\|` in Markdown source looks like `\|` to the Markdown parser. Even in prose (not tables), a `\|...\|` norm like `\|x - x_{c,k}\|^2` can break the math context because `\` escapes the `|` character, making the math parser see unbalanced delimiters.

```latex
% Bad (in inline prose math)
$\sum_k V_k \cdot (1 - e^{-\kappa_k^2 \|x - x_{c,k}\|^2})$

% Good options:
$\sum_k V_k \cdot (1 - e^{-\kappa_k^2 \lVert x - x_{c,k} \rVert^2})$  % use \lVert / \rVert
% or just describe in prose and put the full formula in a display block
```

**Rule:** prefer `\lVert ... \rVert` over `\|...\|` in inline math. For complex norms with subscripted arguments, move to a display block.

---

## 7. Display math lines starting with `-`, `+`, or `*` become list items

Inside a `$$...$$` block, if any line starts with `- ` (hyphen + space), GitHub's Markdown parser converts it to a bullet list item, breaking the equation. **The same is true of `+ ` and `* `** — CommonMark defines all three characters as equally valid unordered-list bullet markers, and a bullet list is allowed to interrupt an open paragraph without a preceding blank line. This means the failure is not specific to `-`; a multi-term sum spread across lines with each continuation line starting `+ ...` breaks exactly the same way.

Confirmed reproduction (this exact pattern rendered as a bulleted list of raw LaTeX source, with the leading `+` swallowed as a bullet marker, on a real document):

```latex
% Bad — the "+ \big\lVert ..." and second "+ \left(..." lines both start with "+"
$$
\Delta_i^2 = \big\lVert P_i^{1/2}(\mu_1 - \mu_2) \big\rVert^2
+ \big\lVert P_i^{-1/2}(P_1 - P_2) P_i^{-1/2} \big\rVert_F^2
+ \left(\frac{w_1 - w_2}{w_i}\right)^2 ,
$$

% Good — collapse to one line (or carry the "+" to the end of the previous line)
$$
\Delta_i^2 = \big\lVert P_i^{1/2}(\mu_1 - \mu_2) \big\rVert^2 + \big\lVert P_i^{-1/2}(P_1 - P_2) P_i^{-1/2} \big\rVert_F^2 + \left(\frac{w_1 - w_2}{w_i}\right)^2 ,
$$
```

```latex
% Bad — the "- \frac{...}" line starts with "-"
$$
\boxed{
D^\ast \le \frac{A}{\log_2 n}
= \frac{B}{\log_2 n}
- \frac{C}{\ln 2 \cdot \log_2 n}
}
$$

% Good — collapse to one line (or restructure to avoid leading "-")
$$
\boxed{ D^\ast \le \frac{A}{\log_2 n} = \frac{B}{\log_2 n} - \frac{C}{\ln 2 \cdot \log_2 n} }
$$
```

**Indentation caveat.** CommonMark only recognises a bullet marker as list-starting when it has **at most 3 leading spaces**; 4 or more spaces of indentation makes the line ordinary (safe) paragraph-continuation text instead. A continuation line indented 4+ spaces before its leading `+` or `-` is therefore not at risk from this rule — but relying on that margin is fragile across renderers, so collapsing to one line remains the more robust fix whenever the expression is short enough.

**Rule:** never let a display-math continuation line begin with `- `, `+ `, or `* ` at 0-3 spaces of indentation. Either put the whole expression on one line, or restructure so the leading operator is not the first character on the line (e.g. carry it to the end of the previous line instead).

---

## 8. Thousands separators — prefer plain numbers

`4{,}600` (the LaTeX idiom for comma-separated thousands) sometimes renders correctly and sometimes produces `4,600` with extra space depending on the KaTeX version. In any case, the result is the same digit string. For clarity and compatibility, just write `4600` in rendered documents.

---

## 9. `\ddot x` vs `\ddot{x}` — always use braces

Without braces, some renderers apply `\ddot` only to the next character and the subscript may attach unexpectedly.

```latex
% Safer
\ddot{x}_\ell    % double-dot over x, subscript ell on x
\dot{x}_\ell     % single dot over x, subscript ell on x
```

---

## 10. `\tag{...}` in display blocks causes vertical rendering — remove it

Inside a `$$...$$` block, `\tag{n}` tells KaTeX to number the equation. On GitHub's specific renderer the `\tag` mechanism forces the equation into an internal "AMS-style" layout that stacks the content vertically rather than displaying it on a single horizontal line.

```latex
% Bad — causes the whole equation to display vertically
$$w_t \ddot{h}_t + \gamma(h_t) \dot{h}_t = -\nabla V(h_t) \tag{67}$$

% Good — number the equation in surrounding prose instead
The full dissipation-adjusted Euler–Lagrange equation (Eq. 67) is:

$$w_t \ddot{h}_t + \gamma(h_t) \dot{h}_t = -\nabla V(h_t)$$
```

**Rule:** never use `\tag{...}` inside `$$...$$` blocks in GitHub Markdown. Reference equation numbers in the preceding or following sentence instead.

---

## 11. `\!` (negative thin space) inside display or inline math — remove it

`\!` is a negative thin space in LaTeX. It is supported by KaTeX in principle but can interact badly with `\left(` and other delimiters, producing parse failures or broken layout in some GitHub renderer versions.

```latex
% Bad
F_{\text{diff}}\!\left(x_i, \{x_j\}_{j \neq i}\right)

% Good — just remove \! (the spacing is fine without it)
F_{\text{diff}}\left(x_i, \{x_j\}_{j \neq i}\right)
```

**Rule:** never use `\!` in GitHub Markdown math. Remove it; the visual difference is imperceptible in rendered HTML.

---

## 12. `}_x` subscripts inside inline math trigger italic — escape as `\_`

When an inline `$...$` expression contains a subscript of the form `\cmd{arg}_x` (closing brace `}` immediately followed by `_`), GitHub's Markdown parser treats the `_` as a potential italic delimiter. The `}` is punctuation (not alphanumeric), so the parser considers `_x` a valid left-flanking italic opener. When two such `}_x` patterns appear on the same line — in the same or different `$...$` spans — the parser pairs them as italic open/close markers, which:

- breaks the math expression (subscripts become plain text or disappear), and
- causes all text after the first matched `_` to render in italic until the paired closing `_` is found elsewhere on the line or page.

**Symptom:** text after an expression like `$\ddot{h}_t + \dot{h}_t$` suddenly renders in italic; the rendered math shows `\dot{h}t` with `_` and everything after in italic.

**Mechanism:** `\_` is a Markdown-level escape. The `\` is consumed by GitHub's Markdown processor, preventing `_` from acting as an italic delimiter. KaTeX then receives the bare `_` and interprets it correctly as a subscript operator.

```markdown
<!-- Bad: two }_t patterns on one line — the parser pairs them as italic -->
$w_t\ddot{h}_t + \gamma(h_t)\dot{h}_t = -\nabla V(h_t)$

<!-- Good: escape the _ that follows } -->
$w_t\ddot{h}\_t + \gamma(h_t)\dot{h}\_t = -\nabla V(h_t)$
```

**Rule:** whenever an inline `$...$` expression (or a line containing multiple such spans) has two or more `}_[alphanumeric]` subscript patterns, change each `}_x` to `}\_x`. This applies to common patterns like `\ddot{h}\_t`, `\dot{h}\_t`, `\vec{d}\_1`, `\mathfrak{m}\_i`, `\bar{R}\_1`, `\mathrm{Dyck}\_n`, etc. Alternatively, move such expressions to a display block `$$...$$` where the Markdown parser is less aggressive.

---

## 12a. `\_` inside `\text{...}` breaks — it is a math-mode-only command

Rule 12's `\_` escape is for a bare underscore acting as a **subscript operator** directly in math mode, such as `\dot{h}_t`. It must never be applied to an underscore that is already sitting inside a text-mode font command — for example writing a code-like identifier such as `refute_tol` as `\text{refute\_tol}`. GitHub's KaTeX defines `\_` as a command that requires math mode, and every command in this family switches into text mode internally, so the two are incompatible regardless of whether the surrounding expression is inline `$...$` or display `$$...$$`.

**The full family, all equally affected:** `\text`, `\mathrm`, `\mathbf`, `\mathit`, `\mathsf`, `\mathtt`, `\textrm`, `\textbf`, `\textit`, `\textsf`, `\textsl`, `\textup`, `\emph`. **`\texttt` deserves special mention** — it is the one most likely to be reached for specifically *because* the argument is a code-like identifier (`\texttt{precision\_lr\_max}`, meant to typeset a real Python variable name in monospace), which is exactly the content most likely to contain the underscores that trigger this rule. Confirmed in the wild on `$\sqrt{\texttt{precision\_lr\_max}}$` (2026-09-11) — same pink box, same fix.

**Symptom:** a pink error box reading exactly

> **'\_' allowed only in math mode**

appearing in place of the whole equation, anywhere a `\text{...}` (or similar) argument contains a backslash-escaped underscore.

**Mechanism:** an author sees an underscore near math and reflexively applies the rule 12 fix to every occurrence, without checking whether that particular underscore is already inside a text-mode command. Inside `\text{...}`, the underscore is already inert — text mode does not parse `_` as a subscript operator at all, so it needs no escaping — and escaping it anyway introduces a command (`\_`) that is only defined for math mode, which is exactly the mode `\text{...}` just switched out of.

```latex
% Bad — \_ is math-mode-only; \texttt{...} is text mode, so this fails with
% "'_' allowed only in math mode", in both inline and display math
$$
b = \sqrt{\texttt{precision\_lr\_max}}
$$

% Also bad — swapping the underscores for hyphens fixes the RENDER but
% silently misrepresents the actual identifier: the real config value is
% `precision_lr_max`, not `precision-lr-max`. Never rename an identifier
% to work around a rendering bug.
$$
b = \sqrt{\texttt{precision-lr-max}}
$$

% Good — state the identifier once in prose with a plain backtick code
% span (immune to this failure AND to rule 5's markdown-pairing risk,
% since CommonMark code spans are never subject to emphasis parsing) and
% keep the equation itself identifier-free
$b$ is the square root of `precision_lr_max`:
$$
\lVert B_k \rVert_F \leftarrow b \tanh(\lVert B_k^{\mathrm{raw}} \rVert_F / b)
$$
```

**Rule:** never write `\_` inside `\text{...}`, `\texttt{...}`, or any other text-mode command (full list above). Do not "fix" the render by swapping the underscore for a hyphen or space if the argument names a real, underscored code identifier — that trades a rendering bug for a factual error in the documentation. The recommended default is to state the identifier once in surrounding prose with backticks (`` `precision_lr_max` ``) and keep the equation itself identifier-free, exactly as shown above. Reserve `\text{refute-tol}`-style hyphenation for cases where the math-mode label is not a real, externally-meaningful identifier and a small cosmetic change is harmless. A bare, unescaped `_` inside a text-mode command is technically safe too since text mode does not treat it as an operator, but only rely on that inside a display `$$...$$` block per rule 5's mitigation; inside inline `$...$` math, GitHub's Markdown emphasis pass still runs on the raw source before KaTeX does and can still mis-pair a bare `_` there independently of which TeX mode it will end up in.

---

## 13. `<` and `>` inside math — replace with `\lt` and `\gt`

GitHub's Markdown pipeline runs an **HTML sanitiser before KaTeX**. Whenever it sees `<` followed by an alphabetic character (e.g., `<k`, `<n`, `<j`), it treats the substring as the start of an HTML tag and consumes everything up to the next `>` — even if both characters live inside `$...$` or `$$...$$`.

The consumed text is silently stripped, leaving KaTeX with truncated input and unbalanced braces. The resulting render error is the cryptic pink box:

> **Extra open brace or missing close brace**

**Symptom:** A display equation that contains `<X` (alphabetic) and a later `>` on the same line (typical: `\xi^{<k}\_t` together with `h\_{>t}`) fails to render with the brace-mismatch error, even though the source is balanced.

**Mechanism:** `<k}\_t; h\_{>` matches the HTML pattern `<tagname...>`, so the sanitiser eats it as if it were a malformed tag. KaTeX then sees a fragment with one `^{` left dangling.

```markdown
<!-- Bad: HTML preprocessor eats the substring between <k and the next > -->
$$
I(\xi\_t; h\_{>t}) = \sum\_{k=1}^{K} I(\xi^k\_t; h\_{>t} \mid \xi^{<k}\_t).
$$

<!-- Good: \lt and \gt bypass the HTML sanitiser entirely -->
$$
I(\xi\_t; h\_{\gt t}) = \sum\_{k=1}^{K} I(\xi^k\_t; h\_{\gt t} \mid \xi^{\lt k}\_t).
$$
```

**Rule:** inside any `$...$` or `$$...$$` block, replace literal `<` with `\lt` and literal `>` with `\gt`. Both are first-class KaTeX commands and render identically to the literal characters. Standalone `>` (not preceded by a `<X` pattern earlier on the line) is usually safe, but using `\gt` everywhere is the robust default.

**Scope:** this rule applies only inside math. In prose, the literal `<` is fine when followed by whitespace or digits (e.g., "`< 1024 tokens`"), since the HTML sanitiser only opens a tag context on `<` followed by an alphabetic character.

---

## 19. `\left\{ ... \middle| ... \right\}` and `\left\lVert ... \right\rVert` fail on GitHub — use plain delimiters

GitHub's KaTeX rejects several `\left ... \right`-paired constructs that are valid in standard KaTeX, with a misleading error:

> **Missing or unrecognized delimiter for \left**

The error is *always* reported on `\left`, but the actual cascade originates from one of:

- **`\middle|` between `\left\{ ... \right\}`** in a set-builder (the most common failure).
- **`\left\lVert ... \right\rVert`** when the content spans many tokens or contains nested `\left/\right`.
- **`\left\{ ... \right\}` nested inside `\underbrace{ ... }`** (the inner `\left/\right` pair confuses the renderer).

Confirmed reproduction: a clean source line like

```latex
\mathcal{F}_S = \left\{ F : \mathbb{R}^d \to \mathbb{R}^d \middle| F = -\nabla V \right\}
```

renders correctly under standalone KaTeX and inside LaTeX, but fails on GitHub with the error above. Replacing `\left/\middle/\right` with plain delimiters renders correctly.

**Mechanism (best guess):** GitHub's KaTeX is configured with a stricter delimiter pairing pass that does not handle `\middle` reliably, and that bails out on `\left` when the matching `\right` is separated from it by a nested `\left/\right` pair (which is exactly what `\underbrace{\left{...}\right}` looks like to the parser). Standalone, fixed-size delimiters never trigger this code path.

| Pattern | Bad (GitHub fails) | Good (renders everywhere) |
| ------- | ------------------ | ------------------------- |
| Set-builder | `\left\{ X \middle\| Y \right\}` | `\lbrace X \mid Y \rbrace` |
| Single-line braced group | `\left\{ X \right\}` | `\lbrace X \rbrace` |
| Braced group inside `\underbrace` | `\underbrace{\left\{ X \right\}}_{\dots}` | `\underbrace{\lbrace X \rbrace}_{\dots}` |
| Long norm | `\left\lVert \text{long} \right\rVert` | `\Big\lVert \text{long} \Big\rVert` or plain `\lVert \text{long} \rVert` |
| Short norm needing big braces | `\left\lVert h \right\rVert^2` | `\lVert h \rVert^2` (height matches naturally) |

```latex
% Bad — set-builder with \left/\middle/\right
$$
\mathcal{F}_A = \left\{ F_\ell(h) = -\nabla V_\ell(h) + \Omega_\ell(h)\dot h \middle| V_\ell(h) = \dots \right\}
$$

% Good — plain \lbrace ... \mid ... \rbrace
$$
\mathcal{F}_A = \lbrace F_\ell(h) = -\nabla V_\ell(h) + \Omega_\ell(h)\dot h \mid V_\ell(h) = \dots \rbrace
$$
```

```latex
% Bad — \underbrace wrapping \left\{ ... \right\}
$$
\underbrace{\left\{ m\ddot h = -\nabla V_\theta(h;\xi) \right\}}_{\text{Class A}} \circ \dots
$$

% Good — \underbrace wrapping plain \lbrace ... \rbrace
$$
\underbrace{\lbrace m\ddot h = -\nabla V_\theta(h;\xi) \rbrace}_{\text{Class A}} \circ \dots
$$
```

```latex
% Bad — \left\lVert wrapping a long expression
$$
\mathcal{L} = \sum_{\ell,t} \left\lVert h^{(\ell+1)}_t - \alpha_\ell h^{(\ell)}_t + \dots \right\rVert^2
$$

% Good — \Big\lVert (or plain \lVert) gives the same visual at no parsing cost
$$
\mathcal{L} = \sum_{\ell,t} \Big\lVert h^{(\ell+1)}_t - \alpha_\ell h^{(\ell)}_t + \dots \Big\rVert^2
$$
```

**Rule:** never use `\left/\middle/\right` in GitHub Markdown for set-builders, braced groups inside `\underbrace`, or norm displays whose content spans more than a few tokens. Use:

- `\lbrace ... \mid ... \rbrace` for set-builders (universal, no sizing needed for one-line definitions).
- `\Big\lVert ... \Big\rVert` (or `\bigg\lVert ... \bigg\rVert`) for norms of multi-token expressions.
- Plain `\lVert ... \rVert` when the content already has natural delimiter height (subscripts, simple variables).

Reserve `\left ... \right` for short, simple parenthetical groups like `\left( \frac{a}{b} \right)` where automatic sizing is genuinely useful and the content is small enough not to trip the parser.

---

## 25. `\\[Npt]` custom row spacing inside matrices — use plain `\\`

Standard KaTeX supports an optional bracketed argument on the row-break command inside `pmatrix`/`bmatrix`/`array`/`aligned` environments, e.g. `\\[6pt]`, to add extra vertical padding between rows. On GitHub's renderer this bracketed argument is not reliably consumed as part of the row-break command — instead of producing a new row with extra spacing, the literal text `[Npt]` can leak into the preceding cell, and the matrix collapses onto a single malformed row.

Confirmed reproduction:

```latex
% Bad — \\[4pt] leaks a literal "[4pt]" into the top-right cell instead of starting a new row
$$
\Phi(\Delta t) = \begin{pmatrix}\cos(\omega t) & \frac{\sin(\omega t)}{\omega}\\[4pt] -\omega \sin(\omega t) & \cos(\omega t)\end{pmatrix}
$$

% Good — plain \\ starts a new row with no leaked text
$$
\Phi(\Delta t) = \begin{pmatrix}\cos(\omega t) & \frac{\sin(\omega t)}{\omega}\\ -\omega \sin(\omega t) & \cos(\omega t)\end{pmatrix}
$$
```

**Symptom:** the rendered matrix shows a stray `\[Npt]` (or `[Npt]`) token sitting inside a cell where a row break should have occurred, and the intended second row is missing or merged into the first.

**Mechanism (best guess):** the same family of bracket-swallowing issues documented elsewhere in this cheatsheet (rules 13, 14, 15) — GitHub's Markdown/KaTeX pipeline does not reliably thread an optional `[...]` argument through a double-backslash command inside a math environment, and the bracket content is instead treated as literal text.

**Rule:** never use `\\[Npt]` (or any other bracketed spacing argument after `\\`) inside a matrix or array environment in GitHub Markdown. Use a bare `\\` for every row break. The lost vertical padding between rows is imperceptible in the rendered output, and it avoids the leaked-literal-text failure entirely.

---

## 26. A bare `=` (or `-`) line inside a multiline `$$...$$` block — CommonMark reads it as a Setext heading

A common way to lay out a display equation like $A = BC$ across several
physical lines, for readability, is to put the left side, a lone `=`, and the
right side on their own lines:

```latex
$$
\begin{pmatrix} h_{n+1} \\ h_n \end{pmatrix}
=
\begin{pmatrix} 2-\theta & -1 \\ 1 & 0 \end{pmatrix}
\begin{pmatrix} h_n \\ h_{n-1} \end{pmatrix}
$$
```

GitHub's Markdown pass runs **before** the math renderer and does not treat
`$$...$$` interiors as a protected/verbatim region for block-level
constructs. CommonMark's **Setext heading** rule says: a line consisting
*only* of `=` characters (or only `-` characters), with no blank line
before it, converts the immediately preceding paragraph line into an
`<h1>` (`=`) or `<h2>` (`-`). The lone `=` line above is exactly such a
line. The renderer therefore does not see one four-line TeX expression; it
sees a paragraph `\begin{pmatrix} h_{n+1} \\ h_n \end{pmatrix}` immediately
followed by a Setext underline, and converts that paragraph into a giant
bold heading — the `=` itself is consumed as heading-underline syntax and
never reaches KaTeX at all. The remaining lines then form a second,
ordinary paragraph that is not recognised as math either, since its
opening `$$` was left behind in the (now-consumed) first line.

**Symptom:** the left-hand side of the equation renders as a huge bold
heading (with the `$$` and `\begin{pmatrix}...` visible as its literal
text), the `=` sign disappears, and the right-hand side renders as a plain
paragraph of raw TeX below it. Neighbouring display equations that do not
contain a bare `=`/`-` line render fine, which makes this easy to
misattribute to the matrix environment or to `\\` instead of to the lone
`=` line — do not spend time on those before checking for this first.

**Rule:** never let a line consist *solely* of `=` or `-` (or `==`, `--`,
etc.) directly under a math/text line with no blank line separating them —
anywhere in the document, not just inside `$$...$$`. For a multi-line
display equation, keep the `=` on the same physical line as adjacent
content instead of isolating it:

```latex
% Good — "=" is embedded in a line, never alone on its own line
$$
\begin{pmatrix} h_{n+1} \\ h_n \end{pmatrix} = \begin{pmatrix} 2-\theta & -1 \\ 1 & 0 \end{pmatrix} \begin{pmatrix} h_n \\ h_{n-1} \end{pmatrix}
$$
```

Collapsing the whole display onto one physical source line (as done
throughout this cheatsheet's other matrix examples) is the simplest fix,
since it makes an isolated `=`/`-` line structurally impossible. This is
unrelated to rule 25 (`\\[Npt]` row spacing) and to whether row breaks use
`\\` or `\cr` — `\\` mid-line is fine once the bare `=`/`-` line is
removed.

---

## 27. Two bare `~` on the same line — GitHub reads the pair as strikethrough

Rule 3 above recommends writing `~5%` instead of `$\sim$5%` for a lone
"approximately" sign outside math, since the KaTeX `$\sim$` command does
not render inside a table cell. That fix is correct for a single `~` — but
it silently breaks if the **same line or paragraph** contains a **second**
bare `~` later on, e.g. two different approximate quantities compared in
one sentence:

```markdown
<!-- Bad — the two single tildes pair up as a strikethrough delimiter -->
...threshold (~5%) from the earlier analysis. The other sweep's margin (~10-11%) is comfortably wider.
```

GitHub's renderer supports GFM's `~~text~~` strikethrough, but — like many
Markdown-it/marked-based renderers — it also accepts the **single**-tilde
form `~text~` as a (non-standard, permissive) strikethrough delimiter. Two
unrelated bare tildes anywhere in the same paragraph are read as an
opening and closing delimiter pair, and **everything between them**
(`5%) from the earlier analysis. The other sweep's margin (~10-11` in the
example above) renders struck through, even though neither tilde was
intended as strikethrough syntax and the two quantities are not adjacent.

**Symptom:** a run of text in the middle of an otherwise normal sentence
renders with a strikethrough line through it, with no `~~` anywhere in the
source — easy to miss on a quick read since the sentence still looks
superficially correct in the raw Markdown.

**Rule:** never let a paragraph contain two or more bare (non-`~~`) `~`
characters. If you need more than one "approximately" sign in the same
sentence or paragraph, use the Unicode `≈` character (copy-paste it) for
at least all but one of them instead of `~`:

```markdown
<!-- Good — no bare-tilde pair left to misfire -->
...threshold (≈5%) from the earlier analysis. The other sweep's margin (≈10-11%) is comfortably wider.
```

This is unrelated to rule 3, which is still correct for the single-tilde,
single-occurrence-per-paragraph case; it only becomes a problem once a
second bare tilde appears anywhere later in the same paragraph.

---

## 28. `\#` inside math — the Markdown escape pass strips the backslash

**Symptom:** a pink error box reading exactly

> **You can't use 'macro parameter character #' in math mode**

with the whole `$$...$$` block dumped below it as literal source.

Confirmed on `$$\#\lbrace \text{constraints} \rbrace = \frac{d(d-1)}{2}$$`
(2026-09-19), where `\#` was reached for as the cardinality operator.

**Mechanism.** This is rule 12's mechanism with the opposite outcome. `#` is
one of CommonMark's escapable characters, so GitHub's Markdown pass — which
runs *before* KaTeX and does not treat `$...$` interiors as protected —
consumes the backslash of `\#` and emits a bare `#`. For `_` that is exactly
what you want (rule 12: the bare `_` reaches KaTeX and becomes a subscript
operator). For `#` it is fatal: a bare `#` in TeX is the macro parameter
character, legal only inside a macro definition, and KaTeX rejects it in
math mode.

Escaping harder does not help, because the problem is that the escape
*works*: there is no spelling of `#` that survives the Markdown pass and is
still legal in math mode.

```latex
% Bad — the backslash is eaten by Markdown; KaTeX sees a bare #
$$\#\lbrace \text{constraints} \rbrace = \frac{d(d-1)}{2}$$

% Good — name the quantity instead
$$N_{\text{constraints}} = \frac{d(d-1)}{2}$$

% Also good — cardinality bars, which have no escaping problem
$$\lvert S \rvert = \frac{d(d-1)}{2}$$
```

**Rule:** never write `#` inside `$...$` or `$$...$$`, escaped or not. For
cardinality use `\lvert S \rvert`, or name the quantity and define it in
prose. Note that `\operatorname{card}` is not an alternative — rule 2 blocks
it.

---

## 29. `\xrightarrow[below]{above}` and other bracketed optional arguments

The same bracket-swallowing family as rules 13, 14, 15 and 25. A command
taking an optional `[...]` argument inside math is not reliably threaded
through GitHub's pipeline; the bracket content can be treated as literal
text or break the parse.

```latex
% Risky — optional bracket argument inside math
$$\frac{d-1}{2d} \xrightarrow[d \to \infty]{} \frac{1}{2}$$

% Safe — plain arrow, limit stated alongside
$$\frac{d-1}{2d} \longrightarrow \frac{1}{2} \quad (d \to \infty)$$
```

**Rule:** prefer `\longrightarrow` or `\to` with the limit written as an
adjacent parenthetical. Reserve bracketed optional arguments for local TeX
builds, where they are fine.

## 30. A `$$...$$` block glued to a list item — set it off with blank lines

Observed 2026-10-15 in `Spontaneous_Synchronization_and_Semantic_Binding_Test_Programme.md` §3.4. A display block written directly under a bullet's text, with no blank line before the opening `$$` or after the closing one, renders as raw LaTeX inside the bullet: `$$ a_{ts} = f_{ts}^{\top} \frac{...}{...}, \qquad ... $$` appears verbatim. CommonMark reads the `$$` lines as *lazy continuation lines* of the list item's paragraph, so the block is never recognised as display math. The same note had a formula of the same shape a few lines earlier, set off by blank lines, and it rendered correctly; the blank lines are the only difference.

```markdown
<!-- Broken: raw LaTeX inside the bullet -->
- **V_φ, pair by pair.** For each token, the pair's radial force
$$
a_{ts} = f_{ts}^{\top} u_{ts},
$$
  positive when the pair attracts.

<!-- Safe: blank line before and after; the continuation indented to the item's content column -->
- **V_φ, pair by pair.** For each token, the pair's radial force

$$
a_{ts} = f_{ts}^{\top} u_{ts},
$$

  positive when the pair attracts.
```

**Rule:** inside a list item, always put a blank line before the opening `$$` and after the closing `$$`, and indent the text that continues the item to the item's content column (two spaces for `- `). Outside lists the blank lines are required as well (§31). `_ghlint.py` reports violations inside list items as **R30**.

## 31. A `$$...$$` block glued to paragraph text — set it off with blank lines everywhere

Observed 2026-12-04 in `productization/eigensolves_optimization/02_Where_the_Training_Step_Goes.md` §2.2. A display block written between two lines of a paragraph, with no blank line before the opening `$$` or after the closing one, rendered as raw LaTeX in the middle of the paragraph: `$$ t = \max\left( \frac{F}{R}, \frac{b}{W}, t_{0} \right), $$` appeared verbatim. Without the blank lines the `$$` lines are part of the paragraph, so GitHub's Markdown pass runs over the formula together with the text around it. Here the subscript `t_{0}` in the display and `$t_0 = 4$` in the next line gave two underscores in one paragraph, and the parser paired them as an italic span before KaTeX saw the math (the mechanism of §5 and §12, across lines). A glued block renders only as long as nothing in the joined paragraph trips the Markdown pass, which is why the failure is intermittent.

```markdown
<!-- Broken: the $$ lines join the paragraph; t_{0} pairs with the _ in $t_0$ -->
Each kernel's time is the largest of three bounds,
$$
t = \max\left( \frac{F}{R}, \frac{b}{W}, t_{0} \right),
$$
with $t_0 = 4$ µs a floor per kernel.

<!-- Safe: blank line before and after -->
Each kernel's time is the largest of three bounds,

$$
t = \max\left( \frac{F}{R}, \frac{b}{W}, t_{0} \right),
$$

with $t_0 = 4$ µs a floor per kernel.
```

**Rule:** always put a blank line before the opening `$$` and after the closing `$$`, inside lists (§30) and outside them, for multi-line blocks and for one-line `$$...$$` displays alike. The sentence may run on after the block; starting the next line with a lowercase "with" or "so" is fine. `_ghlint.py` reports violations outside list items as **R31**.

## 32. A tab or control character in the text — a script ate a backslash

Observed 2026-12-04 in `productization/eigensolves_optimization/README.md`: `$32 \times 32$` rendered as "32 imes 32". The line had been written from a Python string that was not raw, so `\t` in `\times` became a tab character. The same happens to `\f` (`\frac`, `\forall`), `\b` (`\beta`, `\bar`), `\r` (`\rho`, `\right`), `\a` (`\alpha`) and `\v` (`\vec`), each turning into an invisible control character.

**Rule:** write Markdown from a script only through raw strings (`r"..."`) or with every backslash doubled, and never leave a tab or control character outside a fenced code block. `_ghlint.py` reports them as **R32**.

## 33. A `$$...$$` display inside a list item — take it out of the list

Observed 2026-12-27 in `Context_Mixing_Mechanisms_in_the_Conservative_Framework.md` §8.2, and probed through GitHub's Markdown API (`gh api markdown`, mode `gfm`), which returns the HTML before the math is typeset: a display comes back as `<math-renderer class="js-display-math">`, inline math as `js-inline-math`. A derivation was written as a numbered list, with a one-line `$$...$$` display under three of its items, each indented to the item's content column and set off by blank lines as §30 asks. None rendered as display math. Two came back as inline math: small, left-aligned, a sum with its limits beside it. The third, which held `\mathrm{softmax}_{s \le t}` twice, never reached the math renderer: the Markdown pass paired its two `}_` as an italic run (the mechanism of §5 and §12), and the formula printed as source.

Probes of the same shapes found no rule that holds inside a list. A one-line `$$a = b$$` under an item came back inline; the same line holding two `}_{` came back as display; a multi-line block indented under an item came back as display with `a = b` in it and as source with an italic run when it held two `}_{`. Every display at top level came back as display, and so does a `$$` block at column 0 after a bullet, because it ends the list.

```markdown
<!-- Broken: displays under list items, inline at best -->
1. The normaliser is

   $$Z_t = \sum_{r \le t} e^{\ell(t,r)}.$$

2. Substitute both into the ratio:

   $$W[t,s] = \mathrm{softmax}_{s \le t}\big[\ell(t,s)\big] = \mathrm{softmax}_{s \le t}\big[(t-s)\ln\alpha\big].$$

<!-- Safe: bold-lead paragraphs, displays at top level -->
**Step 1.** The normaliser is

$$Z_t = \sum_{r \le t} e^{\ell(t,r)}.$$

**Step 2.** Substitute both into the ratio:

$$W[t,s] = \mathrm{softmax}_{s \le t}\big[\ell(t,s)\big] = \mathrm{softmax}_{s \le t}\big[(t-s)\ln\alpha\big].$$
```

**Rule:** never put a `$$...$$` display inside a list item. Write the steps as paragraphs led by a bold label, with the displays between them at top level, or end the list before the display. §30's safe form works for this reason: its `$$` lines at column 0 end the list, and the text after the block is a new paragraph, not part of the item. `_ghlint.py` reports a display indented under a list item as **R33**.

## 34. The same punctuation mark on both sides of a closing `$` — the span prints as source

Observed 2026-12-27 in `Context_Mixing_Mechanisms_in_the_Conservative_Framework.md` (`dense ($O(T^2)$) or`, `if $\psi(h_s) \approx \psi(h_{s'})$).`, `computed from $\xi$ or $h.detach()$)`, `where $\alpha \propto \exp(q_t^\top k_s / \sqrt{d})$)`) and in `Multi-Head_Attention_in_Transformer_Block.md` (`token $t'$'s key`), each printed as source, dollar signs included. Probed through the Markdown API: a span fails when its last character and the character after its closing `$` are the same mark, one of `)`, `]`, `}`, `"`, `'`. `$x)$)`, `$f'$'`, `$f]$]` and `$f"$"` fail; `$f'$)`, `$f)$'`, `($a$)`, `$f(x)$,` and `$t$'s` render.

```markdown
<!-- Broken: ")$)" and "'$'" -->
evaluated in either dense ($O(T^2)$) or gathered form.
the affinity between token $t'$'s key and ...

<!-- Safe: the mark is not repeated across the closing $ -->
evaluated in either dense form, at cost $O(T^2)$, or gathered form.
the affinity between the key of token $t'$ and ...
```

**Rule:** never put the same mark on both sides of a closing `$`. Rephrase so the parenthesis or possessive is not needed, or end the span on another character. Code such as `h.detach()` goes in a code span, not in math. `_ghlint.py` reports the pattern as **R34**.

## 35. What may touch an inline `$` — open after a space or `(`

Observed 2026-12-27 in `Multi-Head_Attention_in_Transformer_Block.md`: `the "$-\infty$" is realized` printed as source, quotes and dollar signs included. Probed through the Markdown API, one character at a time:

- **Before an opening `$`** only whitespace, the start of the line, `(`, the closing backtick of a code span, bold `**`, a table pipe and an HTML `<br>` tag (probed 2026-12-30: `gain<br>$\lambda_t$` renders) let the span open. Every other character tried leaves it as source: a letter, a digit, `-`, `—`, `"`, `'`, `“`, `[`, `{`, `/`, a single `*`, `_`, `:`, `,`, `.`, `=`, `<`, `>`, `|` outside a table, `!`, `?`, `+`, `~`, `≈`, `&`, `%`, `#`, `@`. So `top-$k$`, `"$x$"`, `[$x$](#a)`, `—$x$—` and `~$x$` all fail, and so does italic `*$x$*` (§4).
- **After a closing `$`** whitespace and punctuation are fine, including `)`, `]`, `}`, `"`, `'`, `-`, `:`, `/`, `*`, `?`, `%` and `|`, except as in §34. A letter, a digit or `_` straight after it leaves the span as source: `$\sim 124$M`, `$x$_1`.

```markdown
<!-- Broken -->
the "$-\infty$" is realized ... in a depth-$L$ model ... about $\sim 124$M parameters

<!-- Safe -->
the $-\infty$ is realized ... in a model of depth $L$ ... about 124M parameters
```

**Rule:** start an inline span after a space or `(`, and end it before a space or punctuation. Drop quotes around math, write `a model of depth $L$` for `depth-$L$` and `top $k$` for `top-$k$`, and put units outside math with plain words (`about 124M`). `_ghlint.py` reports both sides as **Rglue**.

---

# Part II — Mermaid diagrams

The symptom of a violated rule below is almost always the same red box from GitHub:

> Unable to render rich display
> Cannot read properties of undefined (reading 'render')

This message means the parser succeeded but the renderer rejected the AST. There is no per-line diagnostic; you have to know the failure modes.

---

## 14. `{...}` braces inside quoted node labels — escape or rephrase

Mermaid reserves `{...}` for the rhombus (decision-diamond) shape: `Node{label}`. Even *inside* a quoted label `["..."]`, the lexer can choke on `{` / `}`. Common offenders are LaTeX-style subscripts like `{l+1}` or `R^{4d}`.

```text
%% Bad — "{l+1}" inside a quoted label
Update["v_{l+1} = (v_l + dt·f/m)/(1+dt·γ)"]
V9["V_θ : R^{2d} → R"]
```

```text
%% Good — replace {l+1} with (l+1) or "l plus 1"; spell exponents out
Update["v_new = v_l plus dt f over m / 1 plus dt gamma"]
V9["V_theta : R^2d -> R"]
```

**Rule:** never put a `{` or `}` inside a mermaid node label, even when the label is quoted. Replace `_{x}` subscripts with `_x` or words; replace `^{2d}` with `^2d` or `power 2d`. If you really need a brace character, use the HTML entity `&#123;` / `&#125;`.

---

## 14a. `*` inside quoted node labels — the `&#95;`/`&#123;` entity trick does NOT extend to it

The numeric-entity workaround for braces (§14) and underscores (§18/§21) both rely on decoding happening *after* Mermaid's lexer has already run, so the literal glyph only appears once parsing is finished. It is tempting to assume the same trick extends to any problem character — in particular `*`, using `&#42;` to represent an asterisk inside a label, e.g. a glob pattern like `*_spikebatch.pt`. **This is not a confirmed-safe pattern**, and it is not the same failure `&#95;`/`&#123;` fix: those two are explicitly documented here; `&#42;` never was.

Confirmed broken in the wild (2026-09-12): `B1["&#42;&#95;spikebatch.pt<br>batch + RNG + weights"]` produced the standard "Cannot read properties of undefined (reading 'render')" failure, in a label where the underscore entity on its own was already known to be fine.

```text
%% Bad — &#42; is not a documented-safe entity; confirmed to break
B1["&#42;&#95;spikebatch.pt<br>batch + RNG + weights"]

%% Good — drop the asterisk. A glob-prefix's wildcard meaning is rarely
%% load-bearing in a diagram label, and the underscore entity on its own
%% (already confirmed safe) still works
B1["&#95;spikebatch.pt bundle<br>batch + RNG + weights"]
```

**Rule:** only `&#95;` (underscore) and `&#123;`/`&#125;` (braces) are confirmed-safe numeric-entity substitutions for Mermaid node labels. Do not extend the pattern to other punctuation on the assumption that "entities work around this class of bug" — `&#42;` (asterisk) in particular is confirmed broken. If a label needs to convey a glob pattern or wildcard, spell it out in words ("any spikebatch file") or drop the wildcard character; the diagram rarely needs the literal glyph.

---

## 15. `[...]` square brackets inside quoted node labels — replace with parens

Mermaid uses `[...]` to delimit the *label itself* of a rectangular node: `Node[Label here]`. When the label is quoted (`Node["..."]`) the parser is *supposed* to treat `[` and `]` inside the quotes as literal text, but in practice GitHub's Mermaid version regularly fails on patterns like `["E[x_t]"]` or `["[ξ^1, ξ^2]"]`.

```text
%% Bad — nested [...] inside a quoted label
Embed["E[x_t] + P[t]<br/>(token + position embedding)"]
xi11["[ξ^1, ξ^2, ξ^3, ξ^4]<br/>∈ R^{4d}"]
```

```text
%% Good — use parentheses or just spaces
Embed["E of x_t plus P of t (embedding)"]
xi11["xi_1 xi_2 xi_3 xi_4 in R^4d"]
```

**Rule:** never nest `[...]` inside a `["..."]` label. Use parentheses or plain space-separated tokens.

---

## 16. `subgraph ID ["Title"]` — drop the quotes

The legacy form `subgraph ID [Plain Title]` and the modern form `subgraph "Title"` both work. The mixed form `subgraph ID ["Title"]` (quotes *inside* the brackets) is not part of the Mermaid grammar and is a confirmed failure mode on GitHub.

```text
%% Bad
subgraph LayerStep ["One layer-step (damped Euler)"]
    H_in["h_l"] --> Xi["xi_l"]
end
```

```text
%% Good — drop the quotes, drop the inner parentheses if you can
subgraph LayerStep [One layer-step - damped Euler]
    H_in["h_l"] --> Xi["xi_l"]
end
```

**Rule:** for subgraphs use `subgraph ID [Plain Title]` (no quotes, minimal punctuation). If you need richer text, use the bare `subgraph "Title"` form (no ID) — but never combine the two.

---

## 17. Dotted edge with label — use pipe syntax when the label contains a dot

Mermaid supports a *dotted* edge with optional label, but the label form is strict: there must be **a space on each side of the label**, and the arrow must close with `.->` (or `.-` for no arrowhead). The compact form `-.text.-` (no spaces, no arrowhead) is non-standard and triggers a render failure.

**Additional pitfall:** if the label text itself contains a `.` (e.g. `loss.backward`), the inline form `-. loss.backward .->` fails because the parser reads the `.` inside the label as the closing delimiter. Use the **pipe-based label syntax** `-.->|text|` instead, which is immune to dots in the label.

```text
%% Bad — non-standard dotted edge label form
MultiXi -.contrasts with.- FullAttn["Full attention"]

%% Bad — dot inside label breaks the inline form
Loss -. loss.backward .-> Logits
```

```text
%% Good — space-bounded label, .-> closing (when label has no dots)
MultiXi -. contrasts with .-> FullAttn["Full attention"]

%% Good — pipe-based label (safe for any label text, including dots)
Loss -.->|loss backward| Logits
```

**Rule:** dotted edges with labels must be written as `A -. text .-> B` (or `A -. text .- B` for no arrowhead) with spaces around the label. If the label contains a `.` character, switch to the pipe form `A -.->|text| B` to avoid a lexical error.

---

## 18. Cautionary cleanups (not always required, but recommended)

These are not confirmed-fatal on every GitHub Mermaid version, but each one has been observed contributing to instability and removing them never breaks anything that worked before:

| Pattern | Replace with | Why |
| ------- | ------------ | --- |
| `<br/>` (self-closing XHTML) | `<br>` | older Mermaid lexers occasionally trip on `/` inside the tag; `<br>` is universally accepted |
| `?` inside any label, e.g. `Xi["ξ_l = ?"]` | drop it, or use `unknown`, or use a word | the question mark interacts badly with some grammar rules in older parser versions |
| `..` inside any label, e.g. `A["xi 1..K"]` | spell out as words, e.g. `A["xi K"]` | the double-dot sequence is tokenised as a range operator in GitHub's Mermaid version and triggers a silent render failure |
| hyphen (`-`) immediately followed by a letter inside a label, e.g. `A["top-k"]` | replace with a space, e.g. `A["top k"]` | the `-letter` pattern resembles the start of a dotted edge and can corrupt tokenisation |
| `=` inside labels, e.g. `A["f = grad V"]` | replace with a word, e.g. `A["f neg grad V"]` | `=` is safe in most renderers but triggers crashes in GitHub's stricter parser when combined with certain label content |
| `_` inside quoted node labels, e.g. `A["h_t"]` | `&#95;` HTML entity, e.g. `A["h&#95;t"]` (or a space if the underscore is not load-bearing) | even inside `["..."]`, GitHub's Mermaid lexer can treat a literal `_` as a Markdown italic delimiter, corrupting the label and crashing the diagram. A backslash `\_` does **not** work: Markdown may consume the `\`, and what remains is still a `_`. The numeric entity `&#95;` is decoded only after the lexer has finished, so the glyph renders as `_` with no italic pairing. Same idea as `&#123;` / `&#125;` for braces in §14. |
| Unicode operators in labels (`−`, `∇`, `Σ`, `∈`, `→`, `≈`, `∞`) | ASCII spell-out (`-`, `grad`, `sum`, `in`, `->`, `approx`, `infty`) | confirmed-safe in 100 % of GitHub Mermaid versions; Unicode works on most but not all |
| Greek letters in labels (`α`, `β`, `γ`, `θ`, `ξ`) | ASCII spell-out (`alpha`, `beta`, `gamma`, `theta`, `xi`) | same as above; also makes the source readable in non-Unicode terminals |

**Rule:** when your KaTeX-rich document also contains Mermaid diagrams, prefer ASCII inside the diagram labels and keep the Greek / unicode in the surrounding KaTeX prose. The diagram is for structure; the math beside it is for symbols.

### 18a. `&#95;` is a **Mermaid-label** fix, not a general underscore escape

Observed 2026-09-22, in a hand-written table that rendered as literal
`WSD&#95;STABLE&#95;FRAC` across ten rows.

The entity works in a Mermaid label because Mermaid decodes it *after* its
lexer has run. **Markdown code spans decode nothing** — text between
backticks is taken literally, so an entity written there survives to the page
as the seven characters `&#95;`:

| context | write | renders |
| --- | --- | --- |
| Mermaid quoted label | `A["h&#95;t"]` | `h_t` — correct, this is §18's rule |
| Markdown code span | `` `WSD&#95;STABLE&#95;FRAC` `` | **`WSD&#95;STABLE&#95;FRAC`** — broken |
| Markdown code span | `` `WSD_STABLE_FRAC` `` | `WSD_STABLE_FRAC` — correct |
| Markdown prose, no backticks | `V&#95;theta` | `V_theta` — correct, and needed |

**Rule:** inside backticks, underscores are already literal — write them
plainly and escape nothing. Reach for `&#95;` only in a Mermaid node label,
or in unbackticked prose where a pair of underscores would otherwise be read
as emphasis. Table cells are not themselves special; what matters is whether
the underscore sits inside a code span.

**The linter now catches this** (`§18a`, added 2026-09-25 with 17 tests). It
exempts the three forms that legitimately *show* markup — a span quoted with
double backticks, a span whose whole content is one entity, and a span holding
Mermaid `["..."]` syntax — and a file that is irreducibly about the rule can
opt out with `<!-- lint-disable §18a -->`, as this one does at the top.

To sweep a file by hand anyway:

```bash
python3 - FILE.md <<'EOF'
import sys
fence = False
for n, l in enumerate(open(sys.argv[1]), 1):
    if l.lstrip().startswith('```'): fence = not fence; continue
    if fence or '&#95;' not in l: continue
    # odd-indexed backtick segments are inside code spans
    if any('&#95;' in seg for i, seg in enumerate(l.split('`')) if i % 2):
        print(f'{n}: {l.rstrip()}')
EOF
```

**Underscores that must stay visible** (filenames, identifiers). Do not write a literal `_` and do not write `\_`. Use the HTML numeric entity, which GitHub's Mermaid decodes after the label has been lexed:

```text
%% Bad — literal underscore; GitHub may italic-pair it and crash the diagram
A["cfc_baoab.py"]
A["cfc\_baoab.py"]

%% Good — entity renders as an underscore, lexer never sees "_"
A["cfc&#95;baoab.py"]
A["&#95;layer&#95;step"]
```

---

## 20. Advanced Mermaid node shapes — avoid `(("text"))` and `[/"text"/]`

GitHub's Mermaid renderer does **not** reliably support several advanced node shapes introduced in newer Mermaid versions:

| Shape syntax | Intended shape | Problem |
| ------------ | -------------- | ------- |
| `(("text"))` | double circle | parser crashes: "Cannot read properties of undefined (reading 'render')" |
| `[/"text"/]` | parallelogram (lean-right) | same crash — the `/` inside brackets is mis-parsed |
| `[\"text"\]` | parallelogram (lean-left) | same crash |
| `{{"text"}}` | hexagon | intermittent failures when combined with quotes |

**Fix:** replace with a universally supported shape:

```
# Instead of double-circle:
mul(("x"))          -->   mul("x")       # rounded rectangle (stadium)

# Instead of parallelogram:
h_t[/"h_t (query)"/]  -->   h_t["h_t (query)"]   # plain rectangle
```

Supported shapes on GitHub Mermaid: `[text]` (rectangle), `["text"]` (rectangle, quoted), `(text)` / `("text")` (rounded/stadium), `{text}` (rhombus), `>text]` (asymmetric).

---

## 21. `--` inside unquoted Mermaid node labels — always quote

A double-dash `--` inside an unquoted `[...]` node label is parsed as an edge connector, not as text. This corrupts the graph definition and produces the same "Cannot read properties of undefined (reading 'render')" crash.

```
# Broken — Mermaid sees "Lever 3" as text, then "--" as a new edge:
D1[Lever 3 -- competitive Phi]

# Fixed — quoted label treats everything as a literal string:
D1["Lever 3 -- competitive Phi"]
```

**Rule:** any node label that contains `--`, `---`, `-->`, or `-.` must be wrapped in double quotes inside its shape delimiters: `["text with -- in it"]`.

---

## 22. `$$...$$` math delimiters inside Mermaid node labels — use plain ASCII text

GitHub's Mermaid renderer attempts to parse `$$...$$` inside node labels as KaTeX math, but the interaction between the Mermaid lexer and KaTeX's parser is unreliable. The typical failure message is:

> **KaTeX parse error: Can't use function '$' in math mode at position 13: \gamma \to 0$$**

The closing `$$` is mis-parsed: once KaTeX enters math mode at the opening `$$`, it interprets the second `$` of the closing delimiter as an attempt to invoke the TeX `$` command inside an already-open math context.

```
# Broken — $$...$$ inside node label:
A["$$\\gamma \\to 0$$\nHamiltonian\nConservative\n$$\\nabla \\cdot F = 0$$"]

# Fixed — plain ASCII, no math delimiters:
A["gamma -> 0\nHamiltonian\nConservative\ndiv F = 0"]
```

**Rule:** never use `$$...$$` (or `$...$`) math delimiters inside Mermaid node labels. Replace math symbols with their ASCII equivalents (e.g., `gamma` for $\gamma$, `->` for $\to$, `infty` for $\infty$, `div F` for $\nabla \cdot F$, `grad V` for $\nabla V$). Keep the real LaTeX math in the surrounding prose where KaTeX renders it correctly.

---

## 22a. ASCII-ified math renders perfectly and communicates nothing — say it in words

Every other rule in this cheatsheet catches a **render** failure: something goes pink, or vanishes, or the diagram refuses to draw. This one is different and there is no error message. The label renders exactly as written, and a reader still cannot tell what the box is.

The cause is following §22 too literally. §22 says to replace math symbols with ASCII equivalents, and the natural reflex is to transliterate the expression symbol by symbol. The result is a string that is a faithful encoding of the formula and unreadable as English. Observed in this repository:

```
# Renders fine. Means nothing to a reader.
A["semantic space Sigma, R to the L<br>Euclidean metric d Sigma"]
B["ORDER GAP L times s bar times A over m times gamma eff cubed"]
C["overlap identity G is 1 minus V over m upsilon squared"]
D["Boltzmann Gibbs: p proportional to exp neg E over tau"]

# Same content, said in words.
A["semantic space<br>L dimensional real space with Euclidean distance"]
C["overlap identity<br>one minus the normalised well potential"]
```

"R to the L" and "d Sigma" are each a correct transliteration of $\mathbb{R}^L$ and $d_\Sigma$, and neither is a phrase anyone recognises. §22's own worked fix, `A["gamma -> 0\nHamiltonian\nConservative\ndiv F = 0"]`, shows the same trap: it clears the render error and leaves a label that reads as code.

**Two cases, and only one of them is a problem.**

- A symbol used as a **proper noun** is fine. `V phi`, `tau`, `xi` are how the project names those objects in prose, so a node saying `BAOAB B kick beside V phi` reads correctly. Keep it.
- A transliterated **expression** is the problem — and the giveaway is not the arithmetic word itself but what it operates on. `one minus the normalised well potential` names its operand and reads as English; `one minus V over m upsilon squared` spells the operand out symbol by symbol and does not. Arithmetic words (`equals`, `times`, `over`, `to the`, `squared`, `proportional to`) are a warning sign worth checking, not an automatic fault: ask whether a reader could restate the label without decoding it.

**Two repair patterns.** Either name the thing in words, as above, or — better where the formula is genuinely the point — name the object and let the numbered equation carry the mathematics:

```
# Good: names the object, defers the formula to the text
P["occupations phi at token t<br>leaky sum over earlier tokens, eq 1.2"]
```

**Rule:** a Mermaid node label names an object or a step; it never spells out an equation. Write it so that it reads as English to someone who has not seen the formulas. Symbol names used as the project's own names for things are fine, and so is arithmetic over named concepts; what fails is arithmetic over transliterated symbols. The check is not whether it renders — it always will — but whether a reader who has only the diagram can say what the box is.

---

## 23. Chained arrows and inline-defined targets of dotted edges — declare every node on its own line

Two patterns are **valid in upstream Mermaid** but **trigger the generic "Cannot read properties of undefined (reading 'render')" crash** on GitHub:

**Pattern A — chained arrows on a single line.** A chain of four or more nodes connected by repeated `-->` on the same source line tokenises ambiguously in GitHub's parser, particularly in `flowchart LR` layouts. The diagram silently fails with the standard render-undefined error.

```text
%% Bad — chained arrows of length >= 4
Hop1982 --> HopCont --> DenseHop --> Attn --> Transformer --> SemSimula
```

**Pattern B — inline node definition as the target of a dotted-edge label.** When a dotted edge of the form `A -. text .-> B` is closed by a target node whose label is being defined inline on the same line (`B["label text"]`), the parser tries to match `.->` against the inline label content and gets confused once the target's label brackets appear. The same diagram crashes.

```text
%% Bad — Lyap is defined inline at the end of a dotted edge with an inline label
Hop1982 -. derives from energy .-> Lyap["Lyapunov function E"]
```

**Mechanism (best guess):** GitHub's Mermaid version uses a parser that:

- treats each line as a single statement and tokenises it greedily; long arrow chains and dotted-edge labels both push it into a code path that fails when the line is "too rich",
- builds the node table from declarations encountered in lexical order, so an inline label declaration appearing after a dotted-edge label on the same line is not registered correctly.

**Fix — the robust pattern:**

1. **Declare every node on its own line first** at the top of the diagram. Each declaration is `NodeId["label"]` (or `NodeId(("label"))`, etc.) on a line by itself.
2. **Write one edge per line.** Never chain `A --> B --> C` on a single line.
3. **Use pipe-form labels for all dotted edges**: `A -.->|text| B` instead of `A -. text .-> B`. The pipe form is immune to label content (it already handles dots in labels per §17) and to the inline-target-definition failure mode of this rule.
4. **Subgraphs reference pre-declared nodes** — they should not define nodes inline. Move every `NodeId["label"]` outside the `subgraph ... end` block; inside the subgraph, list only the bare `NodeId`.

```text
%% Good — pre-declare nodes, one edge per line, pipe-form dotted edges
flowchart LR
    Hop1982["Classical Hopfield 1982<br>binary states<br>Hebbian weights"]
    HopCont["Continuous Hopfield 1984<br>tanh neurons"]
    DenseHop["Dense Hopfield 2020<br>logsumexp energy"]
    Attn["Scaled dot product attention"]
    Transformer["Transformer block"]
    SemSimula["SemSimula trajectory dynamics"]
    Lyap["Lyapunov function E"]

    Hop1982 --> HopCont
    HopCont --> DenseHop
    DenseHop --> Attn
    Attn --> Transformer
    Transformer --> SemSimula
    Hop1982 -.->|derives from energy| Lyap
    DenseHop -.->|derives from energy| Lyap
    SemSimula -.->|derives from energy| Lyap
```

```text
%% Good — subgraph with pre-declared nodes (declarations outside, references inside)
flowchart TB
    H["Hopfield network"]
    R["Restricted Boltzmann Machine"]
    DH["Dense Hopfield 2020"]
    AT["Scaled dot product attention"]

    subgraph CLAS [Classical energy based models]
        H
        R
    end
    subgraph DENSE [Modern dense Hopfield]
        DH
        AT
    end

    H -->|adds hidden layer| R
    H --> DH
    DH --> AT
```

**Rule:** for any non-trivial flowchart (≥ 4 nodes, or any subgraph, or any dotted edge), apply all four parts of the robust pattern above. The cost is a slightly longer source listing; the benefit is that the diagram renders on every GitHub version observed to date. The patterns this rule replaces (chained arrows, inline-target dotted edges, subgraphs with inline node definitions) work fine in standalone Mermaid editors and in some older GitHub renderer versions, but are not robust across the versions GitHub currently serves.

---

## 24. `(...)` (and other brackets) inside pipe-form edge labels — remove them

Parentheses behave *asymmetrically* between node labels and edge labels, which makes this an easy trap:

- Inside a **quoted node label** `Node["... (text) ..."]`, parentheses are literal text and render fine.
- Inside a **pipe-form edge label** `A -->|... (text) ...| B` (or the dotted form `A -.->|...(text)...| B`), an opening `(` is **confirmed-fatal** on GitHub. The pipe label is *not* a quoted string, so the lexer tries to parse `(` as the start of a rounded-node shape and aborts.

The failure surfaces as a `Parse error on line N` pointing at the edge, with an `Expecting 'SQE', 'DOUBLECIRCLEEND', 'PE', ... got 'PS'` message (`PS` is the `(` token).

```text
%% Bad — parentheses inside a pipe-form edge label
Fut -.->|direct NDE (should be zero)| Logit

%% Good — drop the parentheses (rephrase as plain words)
Fut -.->|direct NDE should be zero| Logit
```

The same applies to `[`, `]`, `{`, `}` inside pipe labels — none are quoted, so all are parsed as shape / grammar tokens.

**Rule:** edge labels (both `-->|text|` and `-.->|text|`) must contain **plain words only** — no `(`, `)`, `[`, `]`, `{`, `}`. If you need to qualify a label, use a comma or a dash-with-space (`direct NDE, zero` or `direct NDE - zero`), or move the parenthetical into the surrounding prose. Parentheses are only safe inside *quoted node* labels (§20 lists the node shapes that accept them).

---

## 25. `\boldsymbol` without braces — always brace the argument

Observed 2026-10-05 in `Single_Particle_Hilbert_Space_in_Semantic_Simulation.md` §1.3: the
span rendered as raw literal text while four other spans on the same line rendered
correctly. The cause is not the `$...$` pairing (the line had an even count) but a KaTeX
parse failure inside one span, after which GitHub falls back to printing the source.

`\boldsymbol` is a font-switch macro and wants an explicit group. The single-token form
`\boldsymbol\theta` is accepted by LaTeX proper but not reliably by the KaTeX build GitHub
runs; accents such as `\vec`, `\tilde`, `\hat` and `\bar` are *not* affected and take a
single token happily.

```latex
% Bad — single-token argument, whole span falls back to literal text
$A = (\vec r, l, \boldsymbol\theta)$

% Good — braced argument
$A = (\vec r, l, \boldsymbol{\theta})$
```

**Rule:** always write `\boldsymbol{...}` with braces, even for a single symbol. The same
caution applies to the other font-switch macros (`\mathbf`, `\mathcal`, `\mathfrak`,
`\mathrm`, `\operatorname`): brace the argument. Note the diagnostic signature — if one
inline span prints as source while its neighbours on the same line render, suspect a parse
failure inside that span, not a delimiter-pairing problem.

---

## Quick reference card

### KaTeX (Part I)

| Problem | Symptom | Fix |
| ------- | ------- | --- |
| `\;` in math | renders as `;` | remove it |
| `\,` in math | renders as `,` | remove it |
| `\operatorname{foo}` | pink error block | use `\text{foo}`, `\mathrm{foo}(...)`, or physics notation |
| `$\sim$100%`, a digit right after the closing `$`, in a cell or a paragraph | shows raw `$\sim$100%` | add a space, `$\sim$ 100%`, or write `~100%` (§3, §35) |
| Italic block or inline `*clause*` + math | math renders as raw literal text | remove `*...*`; use plain text or bold for emphasis |
| Many `_` in one `$...$` | subscripts disappear | break into shorter expressions |
| Lone `*` in math (e.g. `R^{*}`), reused later in the doc | "Extra close brace or missing open brace"; fallback text shows `_` where `*` was | use `\ast` (or `\star`) instead of a literal `*` |
| `\|...\|` in inline math | math context broken | use `\lVert...\rVert` or display block |
| `\boldsymbol\theta` (no braces) | that one span prints as raw source, neighbours render fine | brace it: `\boldsymbol{\theta}` |
| Display line starts with `- `, `+ `, or `* ` (0-3 spaces indent) | becomes bullet point | collapse to one line, or carry the operator to the end of the previous line |
| `\boxed{...}` multiline with `-` or `+` | bullet inside box | single-line `\boxed{...}` |
| `\tag{n}` in `$$...$$` | equation renders vertically | remove `\tag`, number in prose |
| `\!` near `\left(` | parse failure or broken layout | remove `\!` entirely |
| `}_x` in inline math (2+ on same line) | italic bleeds; subscript disappears | change `}_x` to `}\_x` |
| `\_` inside `\text{...}` (or `\texttt`/`\mathrm`/`\mathbf`/etc. — the whole text-mode family) | "'\_' allowed only in math mode" pink error box | prefer stating the identifier once in prose with backtick code and keeping the equation identifier-free; use a hyphen/space only if the label is not a real identifier |
| Two bare `~` in one paragraph (e.g. `~5%` ... `~10%`) | text between them renders struck through | use `≈` for at least one of them |
| `\#` anywhere in math | pink box: "You can't use 'macro parameter character #' in math mode" | Markdown eats the backslash and KaTeX gets a bare `#`. Never use `#` in math at all; use `\lvert S \rvert` or name the quantity |
| `\xrightarrow[x]{y}` or any bracketed optional argument in math | bracket content leaks as literal text, or the parse breaks | use `\longrightarrow` and put the limit in an adjacent parenthetical |
| `<X` (alphabetic) in math, with later `>` on same line | "Extra open brace or missing close brace"; HTML sanitiser eats text | replace `<` with `\lt`, `>` with `\gt` |
| `\left\{ ... \middle\| ... \right\}` set-builder | "Missing or unrecognized delimiter for \left" | use `\lbrace ... \mid ... \rbrace` |
| `\left\lVert ... \right\rVert` over a long expression | same error | use `\Big\lVert ... \Big\rVert` or plain `\lVert ... \rVert` |
| `\underbrace{\left\{ X \right\}}_{...}` | same error | use `\underbrace{\lbrace X \rbrace}_{...}` |
| `\\[Npt]` row spacing in a matrix/array | stray `[Npt]` text leaks into a cell; row break lost | use plain `\\` for row breaks, drop the bracketed argument |
| `\\` row break in a **multiline** `$$` matrix | KaTeX fails; raw `\begin{pmatrix}...` dumps as large bold text | collapse the display to one source line and write every row break as `\cr` |
| `$$...$$` block directly under a bullet's text, no blank lines around it | raw LaTeX shows inside the bullet | blank line before the opening `$$` and after the closing one; indent the continuation two spaces (§30) |
| `$$...$$` block glued to paragraph text, no blank lines around it | raw LaTeX in the paragraph, often only when an underscore pairs across it | blank line before the opening `$$` and after the closing one, everywhere (§31) |
| tab or control character from a non-raw script string (`\t` in `\times`, `\f` in `\frac`) | "32 imes 32", missing commands | write Markdown through raw strings; no tab or control character outside code fences (§32) |
| `$$...$$` display indented under a list item | renders as small inline math, or as source with an italic run when it holds two `}_` | take it out of the list: bold-lead paragraphs, displays at top level (§33) |
| the same mark on both sides of a closing `$`, e.g. `($O(T^2)$)`, `$t'$'s` | the span prints as source, dollar signs included | rephrase so the mark is not repeated; code goes in a code span (§34) |
| an opening `$` after anything but a space, `(`, a backtick, `**`, a table pipe or `<br>`, e.g. `"$x$"`, `top-$k$`; a letter, digit or `_` after a closing `$`, e.g. `$\sim 124$M` | the span prints as source | open after a space or `(`; units in words outside math (§35) |

### Mermaid (Part II)

| Problem | Symptom | Fix |
| ------- | ------- | --- |
| `{...}` inside a quoted node label, e.g. `["v_{l+1}"]` | "Cannot read properties of undefined (reading 'render')" | remove braces; rephrase as `(l+1)` or words |
| `&#42;` (asterisk entity) inside a quoted node label, e.g. `["&#42;&#95;file.pt"]` | same render error | drop the asterisk / wildcard character; only `&#95;` and `&#123;`/`&#125;` are confirmed-safe entities, not `&#42;` |
| `[...]` nested inside a quoted node label, e.g. `["E[x_t]"]` | same render error | replace nested brackets with parens or spaces |
| `subgraph ID ["Title"]` (quotes inside brackets) | same render error | use `subgraph ID [Plain Title]` (no quotes) |
| `-.text.-` dotted-edge label | same render error | use `-. text .->` (spaces around label, `.->` closing); if label contains `.`, use `-.->|text|` pipe form |
| `<br/>` (self-closing) in label | intermittent render error | use `<br>` |
| `?` in label | intermittent render error | drop it or replace with a word |
| `..` in label, e.g. `"xi 1..K"` | silent render failure | spell out as words, e.g. `"xi K"` |
| `-letter` in label, e.g. `"top-k"` | silent render failure | replace hyphen with space: `"top k"` |
| `=` in label, e.g. `"f = grad V"` | silent render failure | replace with a word: `"f neg grad V"` |
| `_` in quoted label, e.g. `["h_t"]` | silent render failure (Markdown italic pairing) | `["h&#95;t"]` (HTML entity; `\_` does not work). A space is fine if the underscore is not load-bearing |
| Unicode / Greek in label | intermittent render error on some versions | spell out as ASCII (`alpha`, `xi`, `grad`, `->`, `approx`, ...) |
| `(("text"))` double-circle or `[/"text"/]` parallelogram | "Cannot read properties of undefined (reading 'render')" | use `("text")` (stadium) or `["text"]` (rectangle) instead |
| `--` inside unquoted node label, e.g. `[Lever 3 -- X]` | same render error — `--` parsed as edge | quote the label: `["Lever 3 -- X"]` |
| `(` / `[` / `{` inside a pipe-form edge label, e.g. `A -->\|f (x)\| B` | `Parse error ... got 'PS'` (the `(` token) | remove the bracket — edge labels aren't quoted; use plain words (`A -->\|f of x\| B`). Parens are only safe in quoted *node* labels |
| `$$...$$` or `$...$` math inside node label | "KaTeX parse error: Can't use function '$' in math mode" | remove math delimiters; use ASCII (`gamma`, `->`, `div F`, `grad V`) |
| Transliterated expression in a label, e.g. `"R to the L"`, `"V over m upsilon squared"` | renders fine; reader cannot tell what the node is | say it in words, or name the object and cite the equation number (§22a) |
| Chained arrows ≥ 4 on one line, e.g. `A --> B --> C --> D --> E` | "Cannot read properties of undefined (reading 'render')" | one edge per line |
| Inline node definition as target of dotted-edge label, e.g. `A -. text .-> B["label"]` | same render error | pre-declare `B["label"]` on its own line; use pipe form `A -.->\|text\| B` |
| Subgraph with inline node definitions inside the block | intermittent render error | declare nodes outside the `subgraph ... end` block; reference bare `NodeId` inside |
