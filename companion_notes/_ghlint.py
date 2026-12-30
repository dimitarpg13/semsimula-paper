#!/usr/bin/env python3
"""Lint markdown against GitHub_Markdown_LaTeX_Rendering_Cheatsheet.md.

    python3 _ghlint.py FILE.md [FILE.md ...]

Read-only. Reports rule hits with line numbers. Rule ids match the
cheatsheet's section numbers; `Rglue` (cheatsheet §35) checks for an inline `$`
touching a character next to which GitHub does not open or close the span.

The `_` analysis implements CommonMark's flanking rules, so it flags a line
only when one underscore can genuinely OPEN an emphasis run and another can
CLOSE it -- counting underscores alone over-fires badly on intraword
subscripts like `h_t`.
"""
import re, sys
import re
PUNCT = set("!\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~–—‘’“”")
def _cls(ch):
    if ch is None or ch.isspace(): return 'space'
    if ch in PUNCT: return 'punct'
    return 'alnum'
def underscore_pair_exists(line):
    """CommonMark: can any `_` open an emphasis run that another `_` closes?"""
    masked = re.sub(r'`[^`]*`', lambda m: ' '*len(m.group(0)), line)
    runs = [m for m in re.finditer(r'(?<![_\\])_+(?!_)', masked)]  # \_ is a Markdown escape (rule 12)
    openers, closers = [], []
    for m in runs:
        b = _cls(masked[m.start()-1] if m.start() else None)
        a = _cls(masked[m.end()] if m.end() < len(masked) else None)
        left  = a != 'space' and not (a == 'punct' and b not in ('space','punct'))
        right = b != 'space' and not (b == 'punct' and a not in ('space','punct'))
        # for `_`, opening also requires: not right-flanking, or preceded by punct
        can_open  = left  and ((not right) or b == 'punct')
        can_close = right and ((not left)  or a == 'punct')
        if can_open:  openers.append(m.start())
        if can_close: closers.append(m.start())
    return any(c > o for o in openers for c in closers)



def italic_spans(line):
    """[(open_pos, close_pos)] for single-`*` emphasis spans, CommonMark flanking.

    Only runs of exactly one `*` are considered: a run of two is strong
    emphasis (`**bold**`), which does not trigger rule 4. Code spans are
    masked first. The opener/closer pairing is a left-to-right stack match,
    which is CommonMark's shape without its "rule of three" refinements --
    enough for a linter, and it errs toward reporting.
    """
    masked = re.sub(r'`[^`]*`', lambda m: ' ' * len(m.group(0)), line)
    runs = [m for m in re.finditer(r'(?<![*\\])\*+(?!\*)', masked)
            if len(m.group(0)) == 1]
    stack, spans = [], []
    for m in runs:
        b = _cls(masked[m.start()-1] if m.start() else None)
        a = _cls(masked[m.end()] if m.end() < len(masked) else None)
        left  = a != 'space' and not (a == 'punct' and b not in ('space', 'punct'))
        right = b != 'space' and not (b == 'punct' and a not in ('space', 'punct'))
        # `*` permits intraword emphasis, so opening/closing are just the
        # flanking conditions -- unlike `_` in underscore_pair_exists above.
        if right and stack:
            spans.append((stack.pop(), m.start()))
        elif left:
            stack.append(m.start())
    return spans


def inline_spans(line):
    """[(start, end, body)] for $...$ spans, skipping $$ and code spans."""
    # blank out inline code first
    masked = re.sub(r'`[^`]*`', lambda m: ' ' * len(m.group(0)), line)
    out = []
    for m in re.finditer(r'(?<!\$)\$(?!\$)([^$\n]+?)\$(?!\$)', masked):
        out.append((m.start(), m.end(), m.group(1)))
    return out

def _in_list_item(lines, j):
    """Is 0-based line j inside a list item's paragraph (walking back to the paragraph start)?"""
    while j >= 0 and lines[j].strip() != '':
        if re.match(r'^\s*([-*+]|\d+\.)\s', lines[j]):
            return True
        j -= 1
    return False

def _under_list_item(lines, j, indent):
    """Does an indented line (0-based index j + 1, leading spaces `indent`) belong to a list item?

    Walk back over blank lines and lines indented at least as far; the first line indented less
    decides: a list marker means the line is part of that item.
    """
    while j >= 0:
        prev = lines[j]
        if prev.strip() == '':
            j -= 1
            continue
        lead = len(prev) - len(prev.lstrip(' '))
        if lead < indent:
            return bool(re.match(r'^\s*([-*+]|\d+[.)])\s', prev))
        j -= 1
    return False

def lint(path):
    lines = open(path).read().split('\n')
    hits = []
    in_fence = False
    in_display = False
    open_in_list = False
    for i, l in enumerate(lines, 1):
        if re.match(r'^\s*```', l):
            in_fence = not in_fence
            continue
        if in_fence:
            continue
        stripped = l.strip()
        # R32 a tab or control character outside a fenced code block (cheatsheet §32, 2026-12-04): a non-raw
        # script string turned the backslash of \times into a tab ("32 imes 32"), \frac into a form feed, ...
        if re.search(r'[\x00-\x08\x09\x0b\x0c\x0e-\x1f]', l):
            hits.append((i, 'R32', 'tab or control character outside a code fence (a script ate a backslash?)', l))
        # R33 a $$ display indented under a list item (cheatsheet §33, 2026-12-27): GitHub renders it as small
        # inline math, or prints it as source when the Markdown pass pairs two `}_` in it as italic. Displays go at
        # top level; write the steps as bold-lead paragraphs.
        if not in_display and stripped.startswith('$$') and l.startswith(' '):
            lead = len(l) - len(l.lstrip(' '))
            if _under_list_item(lines, i - 2, lead):
                hits.append((i, 'R33', '$$ display inside a list item: take it out of the list', l))
        # R31 a one-line $$...$$ display glued to paragraph text (cheatsheet §31)
        if (not in_display and stripped.startswith('$$') and stripped.endswith('$$') and stripped.count('$$') == 2
                and len(stripped) > 4 and not _in_list_item(lines, i - 2)):
            if (i >= 2 and lines[i - 2].strip() != '') or (i < len(lines) and lines[i].strip() != ''):
                hits.append((i, 'R31', 'one-line $$ display glued to paragraph text: blank line before and after', l))
        if stripped.startswith('$$') and stripped.count('$$') == 1:
            # R30 a display block glued to a list item's text (no blank line before or after):
            # the $$ lines become lazy continuation lines of the bullet and render as raw LaTeX
            # R31 the same outside lists (cheatsheet §31, 2026-12-04): the $$ lines join the paragraph and the
            # Markdown pass runs over the formula with the text around it
            if not in_display:
                open_in_list = _in_list_item(lines, i - 2)
                if i >= 2 and lines[i - 2].strip() != '':
                    if open_in_list:
                        hits.append((i, 'R30', 'display $$ block glued to a list item: no blank line before', l))
                    else:
                        hits.append((i, 'R31', 'display $$ block glued to paragraph text: no blank line before', l))
            else:
                if i < len(lines) and lines[i].strip() != '':
                    if open_in_list:
                        hits.append((i, 'R30', 'display $$ block glued to a list item: no blank line after', l))
                    else:
                        hits.append((i, 'R31', 'display $$ block glued to paragraph text: no blank line after', l))
            in_display = not in_display
            continue

        # A display block need not be delimited by bare `$$` lines: `$$\mathcal{L}...`
        # opens one and `...\mathrm{MCS}$$` closes it.  Before 2026-11-06 only a
        # line STARTING with `$$` toggled the state, so a block written that way
        # left the linter stuck in display mode for the rest of the file --- which
        # turned every later `<` into a false R13 and every `---` into a false R26.
        # Toggle on an odd count of `$$`, and still lint the line's own content.
        if stripped.count('$$') % 2 == 1:
            in_display = not in_display

        spans = inline_spans(l)

        # R5 / R12: underscores across the line's inline math
        if spans:
            if underscore_pair_exists(l) and any('_' in b for _, _, b in spans):
                hits.append((i, 'R5', 'a real `_` emphasis pair on a line carrying inline math', l))
            for _, _, b in spans:
                if re.search(r'\}_[A-Za-z0-9]', b):
                    hits.append((i, 'R12', 'a `}_x` subscript inside inline math', l))

        # R1 spacing commands
        if re.search(r'\\[;,](?![a-zA-Z])', l):
            hits.append((i, 'R1', r'\; or \, spacing command', l))
        if '\\!' in l:
            hits.append((i, 'R11', r'\! negative thin space', l))
        if '\\operatorname' in l:
            hits.append((i, 'R2', r'\operatorname is blocked', l))
        if re.search(r'\\tag\{', l):
            hits.append((i, 'R10', r'\tag{} in display math', l))

        # R3 math inside a table cell
        if stripped.startswith('|') and spans and not re.fullmatch(r'\|[\s:|-]*\|', stripped):
            hits.append((i, 'R3', f'inline math in a table cell ({len(spans)} span(s))', l))

        # R4 is checked below, after the display-math state is known, using
        # CommonMark flanking rather than a bare regex: the naive form fired on
        # the gap BETWEEN two italic spans and over-reported badly.

        # R5a lone * inside math
        for _, _, b in spans:
            if re.search(r'(?<!\\)\*', b):
                hits.append((i, 'R5a', r'a bare * inside math — use \ast', l))

        # R6 double-bar norm inline
        for _, _, b in spans:
            if '\\|' in b:
                hits.append((i, 'R6', r'\|...\| double-bar norm inside inline math', l))

        # R9 unbraced accents
        if re.search(r'\\(ddot|dot|bar|hat|vec|tilde)\s+[A-Za-z]', l):
            hits.append((i, 'R9', 'accent without braces', l))

        # R13 < or > inside math. Cheatsheet rule 13 says "inside any $...$ or
        # $$...$$ block": GitHub's HTML sanitiser runs BEFORE KaTeX and eats from
        # a `<` followed by a letter, leaving unbalanced braces and the pink
        # "Extra open brace or missing close brace". Until 2026-11-06 this check
        # looked at inline spans only, so display equations carrying `\sum_{s<t}`
        # passed the linter and broke on GitHub.
        for _, _, b in spans:
            if re.search(r'(?<!\\)[<>]', b):
                hits.append((i, 'R13', r'< or > inside math — use \lt / \gt', l))
        if in_display and not stripped.startswith('>'):
            # The documented breaker is `<` followed by a letter (the sanitiser
            # reads it as a tag and eats to the next `>`); a bare `<` is still
            # non-conforming.  A standalone `>` with no earlier `<` on the line
            # the cheatsheet calls "usually safe", so it is not reported here.
            _m = re.search(r'(?<!\\)<', l)
            if _m:
                _sev = 'a tag-like <X' if re.match(r'<[A-Za-z]', l[_m.start():]) else 'a bare <'
                hits.append((i, 'R13', f'{_sev} inside DISPLAY math — use \\lt / \\gt', l))

        # R19 fragile delimiters
        if re.search(r'\\middle\||\\left\\lVert|\\right\\rVert', l):
            hits.append((i, 'R19', 'fragile \\left/\\middle/\\right delimiters', l))

        # Rbrace: \{ or \} in math. Markdown treats \{ as an escaped brace and strips the
        # backslash before MathJax sees it, so \big\{ arrives as \big{ ("missing delimiter")
        # and a set brace vanishes. Use \lbrace / \rbrace (cheatsheet: set-builder rows).
        # A doubled \\{ is the working escape (Markdown leaves \{ for MathJax); only a single one breaks.
        _rb = r'(?<!\\)\\[{}]'
        if (in_display and re.search(_rb, l)) or any(re.search(_rb, b) for _, _, b in spans):
            hits.append((i, 'Rbrace', r'\{ or \} inside math — use \lbrace / \rbrace', l))

        # R27 two bare ~ on one line
        _bare_tilde = re.sub(r'~~', '', re.sub(r'`[^`]*`', '', l))
        if len(re.findall(r'(?<!\\)~', _bare_tilde)) >= 2:
            hits.append((i, 'R27', 'two bare ~ on one line reads as strikethrough', l))

        # R28 \# inside math
        for _, _, b in spans:
            if '\\#' in b:
                hits.append((i, 'R28', r'\# inside math', l))

        # R29 bracketed optional args
        if re.search(r'\\xrightarrow\[|\\xleftarrow\[', l):
            hits.append((i, 'R29', 'bracketed optional argument', l))

        # R12a \_ inside a text-mode command
        if re.search(r'\\(text|math|textrm|textbf|textit|texttt|mathrm|mathbf|mathit|mathsf|mathtt|emph)\w*\{[^}]*\\_', l):
            hits.append((i, 'R12a', r'\_ inside a \text-family command', l))

        # R4 inline math inside a single-`*` italic span. GitHub resolves the
        # italic before the math renderer sees it, so the math emerges as raw
        # literal text. Silent: correct source, wrong output, no warning.
        if not in_display:
            ital = italic_spans(l)
            if ital:
                for s, e, _b in spans:
                    if any(o < s and e <= c for o, c in ital):
                        hits.append((i, 'R4', 'inline math inside an italic span', l))
                        break

        # R7 display-math line starting with - + *
        if in_display and re.match(r'^\s*[-+*]\s', l):
            hits.append((i, 'R7', 'display-math line starts with -, + or *', l))

        # R26 bare = or - line inside display math
        if in_display and re.fullmatch(r'\s*[=-]+\s*', l) and l.strip():
            hits.append((i, 'R26', 'bare = / - line inside display math (Setext heading)', l))

        # R25b a \\ row break inside a MULTI-LINE $$ block (cheatsheet quick-reference card, added 2026-11-25
        # after the example matrices of Logical_Forms_as_Geometric_Figures.md collapsed onto one row): GitHub drops
        # the row breaks. Put the display on one source line and write each row break as \cr.
        if in_display and '\\\\' in l:
            hits.append((i, 'R25b', r'\\ row break inside a multi-line $$ block: one source line, rows as \cr', l))

        # R34 the same punctuation mark on both sides of a closing `$` (cheatsheet §34, 2026-12-27): `($O(T^2)$)`,
        # `$f(x)$)`, `$t'$'s`, `$f]$]` print as source on GitHub, dollar signs included; `$f'$)` renders
        for s_, e_, b in spans:
            if b and e_ < len(l) and b[-1] == l[e_] and l[e_] in ')]}"\'':
                hits.append((i, 'R34', 'same punctuation on both sides of a closing $: the span prints as source', l))

        # Rglue: what may touch an inline $ (cheatsheet §35, probed through GitHub's Markdown API 2026-12-27).
        # An opening $ opens only after whitespace, the start of the line, `(`, a code span's closing backtick,
        # bold `**`, a table pipe or an HTML `<br>` tag (probed 2026-12-30); a quote, bracket, dash, comma, colon,
        # `~`, `=`, a literal `>` and the like before it leave
        # the span as source. A closing $ may not be followed by a letter, a digit or `_`.
        table_row = stripped.startswith('|')
        for s, e, b in spans:
            before = l[s-1] if s > 0 else ' '
            after = l[e] if e < len(l) else ' '
            open_ok = (before.isspace() or before in '(`' or (before == '*' and l[s-2:s] == '**')
                       or (before == '|' and table_row) or l[:s].endswith('<br>'))
            if not open_ok or re.match(r'[A-Za-z0-9_]', after):
                hits.append((i, 'Rglue', 'inline $ glued to an adjacent character: open after a space or (', l))
    return hits

if __name__ == '__main__':
    for path in sys.argv[1:]:
        hits = lint(path)
        print(f'### {path}: {len(hits)} hit(s)')
        agg = {}
        for i, rule, msg, l in hits:
            agg.setdefault(rule, []).append((i, msg, l))
        for rule in sorted(agg, key=lambda r: -len(agg[r])):
            rows = agg[rule]
            print(f'\n  {rule}  x{len(rows)}  — {rows[0][1]}')
            for i, msg, l in rows[:6]:
                print(f'     L{i}: {l.strip()[:120]}')
            if len(rows) > 6:
                print(f'     ... and {len(rows)-6} more')
