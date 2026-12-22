"""Run a notebook's cells headless, in one namespace, with the output also written to a text file (2026-12-12).

For long training runs on a VM, in tmux, with no browser attached: the notebook stays the one source of the
code. The runner reads the .ipynb, overrides Cell 0's settings from a settings file, and executes the code
cells it is given, in the order given, in one namespace, as a Jupyter kernel would. Everything the cells
print goes to the terminal and is appended to the log file, which takes the place of the saved
"..._output.txt" of a Colab run.

Usage:
  python run_notebook_cells.py NOTEBOOK.ipynb --settings SETTINGS.py --log OUT.txt
         [--cells 0,1,1b,1c,1d,2,3,4,5,5b,6] [--dry-run]

  SETTINGS.py  top-level assignments NAME = value. Each replaces the one top-level assignment of NAME in
               Cell 0 (the whole statement, however many lines it spans), so that Cell 0 computes its tag and
               runs its checks from the new values. A name that Cell 0 does not assign exactly once at top
               level is an error, so a misspelt name cannot pass silently. EXPECT_VARIANT_TAG = '...' is not
               applied to Cell 0: after Cell 0 the runner compares Cell 0's tag with it and stops on a
               mismatch, before any other cell runs. The tag is Cell 0's _variant_tag (the ladder notebook),
               or else its VARIANT_TAG (the matched GPT-2 notebook).
  --cells      the cells by their header labels ("# == Cell 1b: ..." is 1b; the GPT-2 notebook's
               "# ── Cell 5: ..." is 5), run in the order given. The default is the ladder's training run
               (Cell 6d, the spike forensics, is not in it); the GPT-2 notebook runs 0,1,2,3,4,5,6.
  --dry-run    run Cell 0 only, print the tag and the overridden settings, and stop (no GPU needed).
  --log        appended to, never truncated; put it on the VM's own disk, not on the Drive mount, so that a
               dropped mount cannot stop the run. A failed write to it is reported once and then skipped.

Output of child processes (git, pip) goes to the terminal only.
"""
import argparse
import ast
import json
import os
import re
import subprocess
import sys
import time
import traceback
from pathlib import Path

DEFAULT_CELLS = '0,1,1b,1c,1d,2,3,4,5,5b,6'
HEADER = re.compile(r'#\s*(?:=+|\u2500+)\s*Cell\s+([0-9A-Za-z-]+)\s*:')   # '# == Cell 1b:' or '# ── Cell 5:'


class _Tee:
    """A text stream that writes to the terminal and to the log; a failed log write never stops the run."""

    def __init__(self, stream, fh):
        self.stream, self.fh, self._log_ok = stream, fh, True

    def write(self, s):
        n = self.stream.write(s)
        if self._log_ok:
            try:
                self.fh.write(s)
                if '\n' in s or '\r' in s:
                    self.fh.flush()
            except OSError as e:
                self._log_ok = False
                self.stream.write(f'\n[runner] log write failed, logging to the terminal only: {e}\n')
        if '\n' in s or '\r' in s:
            self.stream.flush()
        return n

    def flush(self):
        self.stream.flush()
        if self._log_ok:
            try:
                self.fh.flush()
            except OSError:
                self._log_ok = False

    def isatty(self):
        return False

    def __getattr__(self, name):
        return getattr(self.stream, name)


def cells_by_label(nb):
    out = {}
    for i, c in enumerate(nb['cells']):
        if c['cell_type'] != 'code':
            continue
        src = ''.join(c['source'])
        first = next((l for l in src.splitlines() if l.strip()), '')
        m = HEADER.match(first.strip())
        if m:
            if m.group(1) in out:
                raise SystemExit(f'two code cells are labelled Cell {m.group(1)}')
            out[m.group(1)] = (i, src)
    return out


def load_settings(path):
    text = Path(path).read_text()
    tree = ast.parse(text, filename=str(path))
    sets, expect = {}, None
    for node in tree.body:
        if isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant):
            continue                                            # the docstring
        if not (isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name)):
            raise SystemExit(f'{path}:{node.lineno}: only NAME = value assignments are allowed')
        name = node.targets[0].id
        if name == 'EXPECT_VARIANT_TAG':
            expect = ast.literal_eval(node.value)
            continue
        if name in sets:
            raise SystemExit(f'{path}: {name} is set twice')
        sets[name] = ast.get_source_segment(text, node)
    return sets, expect


def apply_settings(src, sets):
    """Replace each named top-level assignment of Cell 0 by the settings file's statement."""
    tree = ast.parse(src)
    spans = {}
    for node in tree.body:
        if isinstance(node, ast.Assign):
            names = [t.id for t in node.targets if isinstance(t, ast.Name)]
            chained = len(node.targets) > 1
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            names, chained = [node.target.id], False
        else:
            continue
        for n in names:
            spans.setdefault(n, []).append((node.lineno, node.end_lineno, chained))
    edits = []
    for name, stmt in sets.items():
        found = spans.get(name, [])
        if len(found) != 1:
            raise SystemExit(f'Cell 0 assigns {name} at top level {len(found)} times; the runner overrides '
                             f'a name assigned exactly once')
        a, b, chained = found[0]
        if chained:
            raise SystemExit(f'Cell 0 assigns {name} in a chained assignment; not overridable')
        edits.append((a, b, stmt))
    lines = src.splitlines(keepends=True)
    for a, b, stmt in sorted(edits, reverse=True):
        lines[a - 1:b] = [stmt + '\n']
    return ''.join(lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('notebook')
    ap.add_argument('--settings', required=True)
    ap.add_argument('--log', required=True)
    ap.add_argument('--cells', default=DEFAULT_CELLS)
    ap.add_argument('--dry-run', action='store_true')
    a = ap.parse_args()

    nb_path = Path(a.notebook).resolve()
    nb = json.loads(nb_path.read_text())
    cells = cells_by_label(nb)
    labels = [s.strip() for s in a.cells.split(',') if s.strip()]
    if a.dry_run:
        labels = ['0']
    missing = [l for l in labels if l not in cells]
    if missing:
        raise SystemExit(f'no cell labelled {missing}; the notebook has {sorted(cells)}')
    if labels[0] != '0':
        raise SystemExit('the cells must start with Cell 0 (the settings apply to it)')
    sets, expect = load_settings(a.settings)

    log = Path(a.log).expanduser()
    log.parent.mkdir(parents=True, exist_ok=True)
    fh = open(log, 'a', buffering=1)
    sys.stdout = _Tee(sys.__stdout__, fh)
    sys.stderr = _Tee(sys.__stderr__, fh)
    os.environ.setdefault('MPLBACKEND', 'Agg')

    head = subprocess.run(['git', '-C', str(nb_path.parent), 'log', '-1', '--format=%h %s'],
                          capture_output=True, text=True).stdout.strip()
    print(f'[runner] {time.strftime("%Y-%m-%d %H:%M:%S %Z")}  {nb_path.name}  (repo HEAD {head or "unknown"})')
    print(f'[runner] cells {", ".join(labels)}; settings {a.settings}:')
    for stmt in sets.values():
        print(f'[runner]   {stmt}')

    g = {'__name__': '__main__'}
    t_all = time.time()
    for lab in labels:
        i, src = cells[lab]
        if lab == '0':
            src = apply_settings(src, sets)
        print(f'\n[runner] ===== Cell {lab} (notebook cell {i}), {time.strftime("%H:%M:%S")} =====', flush=True)
        t0 = time.time()
        try:
            exec(compile(src, f'<Cell {lab}>', 'exec'), g)
        except SystemExit:
            raise
        except BaseException:
            traceback.print_exc()
            print(f'[runner] Cell {lab} raised after {time.time() - t0:,.0f} s; stopping.', flush=True)
            sys.exit(1)
        print(f'[runner] Cell {lab} done in {time.time() - t0:,.0f} s', flush=True)
        if lab == '0':
            tag_name = '_variant_tag' if '_variant_tag' in g else 'VARIANT_TAG'
            tag = g.get(tag_name)
            print(f'[runner] {tag_name} = {tag}')
            if expect is not None and tag != expect:
                print(f'[runner] TAG MISMATCH: expected {expect}; stopping before any other cell.', flush=True)
                sys.exit(2)
            if expect is not None:
                print('[runner] tag matches EXPECT_VARIANT_TAG')
    print(f'\n[runner] all cells done in {(time.time() - t_all) / 3600:,.2f} h', flush=True)


if __name__ == '__main__':
    main()
