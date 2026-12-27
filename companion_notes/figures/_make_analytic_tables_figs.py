#!/usr/bin/env python3
"""Figures of companion_notes/productization/analytic_tables/ (2026-12-26).

    python3 _make_analytic_tables_figs.py

Reads notebooks/conservative_arch/scaleup/results/analytic_tables/analytic_tables.json (written by
debug/analytic_tables.py report) and writes figures/analytic_tables/at_*.png.
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
R = json.loads((HERE.parents[1] / 'notebooks/conservative_arch/scaleup/results/analytic_tables/analytic_tables.json').read_text())
OUT = HERE / 'analytic_tables'
OUT.mkdir(exist_ok=True)

INK, MUTED, GRID = '#1F2937', '#6B7280', '#E5E7EB'
BLUE, GREEN, AMBER, RED = '#3B82F6', '#10B981', '#F59E0B', '#EF4444'
TEAL, VIOLET = '#0D9488', '#7C3AED'               # model families: SR2-NP-L8, FF14 (SR2-NP is BLUE)
SOLID, DASH, DOT = '-', (0, (5, 2)), (0, (1, 1.6))   # training tokens: 0.5B, 2B, 4B
plt.rcParams.update({'font.size': 10, 'axes.edgecolor': MUTED, 'axes.labelcolor': INK, 'xtick.color': MUTED,
                     'ytick.color': MUTED, 'text.color': INK, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': 0.8, 'axes.axisbelow': True,
                     'savefig.dpi': 160, 'savefig.bbox': 'tight', 'figure.facecolor': 'white'})
BANDS = (('top100', 'the 100 most\nfrequent types'), ('100-1000', 'ranks 100\nto 1,000'),
         ('1000-10051', 'ranks 1,000\nto 10,051'), ('rest', 'the other\n40,206 types'))


def zero_layer():
    z = R['zero_layer']['spectral']
    ranks = (48, 96, 192, 384, 768)
    fig, ax = plt.subplots(figsize=(7.4, 4.6))
    for alpha, name, col in (('0', 'uniform weights', AMBER), ('0.5', 'in between', GREEN), ('1', 'frequency weights', BLUE)):
        y = [z[f'a{alpha}_r{r}']['validation'] for r in ranks]
        ax.plot(ranks, y, color=col, lw=2, marker='o', ms=6, mec='white', mew=1.2, label=name)
    refs = (('unigram prior', R['bigram']['unigram']['validation']), ('smoothed bigram model', R['bigram']['loss']['validation']))
    if 'SR2-NP' in R['plug']:
        refs += (('SR2-NP as trained', None),)
    for name, v in refs:
        v = 4.109 if v is None else v            # SR2-NP on the 128 windows (Stage3b, section 5)
        ax.axhline(v, color=MUTED, lw=1.2, ls=(0, (4, 3)))
        ax.annotate(f'{name}: {v:.3f}', (48, v), xytext=(0, 4), textcoords='offset points', color=MUTED, fontsize=9)
    ax.set_xscale('log', base=2)
    ax.set_xticks(ranks); ax.set_xticklabels([str(r) for r in ranks])
    ax.set_xlim(42, 880); ax.set_ylim(3.8, 7.95)
    ax.set_xlabel('width of the spectral tables (rank)'); ax.set_ylabel('validation loss, nats')
    ax.set_title('Spectral tables with no layer between them', loc='left', fontsize=11, color=INK)
    ax.legend(frameon=False, loc='center right', bbox_to_anchor=(1.0, 0.27), fontsize=9, title='weighting of the factorisation',
              title_fontsize=9, alignment='left')
    fig.savefig(OUT / 'at_zero_layer.png'); plt.close(fig)


MODELS = (('SR2-NP', 'SR2-NP (2 layers), 0.5B tokens', BLUE, SOLID), ('SR2-NP-L8', 'SR2-NP-L8, 0.5B', TEAL, SOLID),
          ('SR2-NP-L8-2B', 'SR2-NP-L8, 2B', TEAL, DASH), ('SR2-NP-L8-4B', 'SR2-NP-L8, 4B', TEAL, DOT),
          ('FF14', 'FF14 (GPT-2), 0.5B', VIOLET, SOLID), ('FF14-4B', 'FF14 (GPT-2), 4B', VIOLET, DOT))


def spectrum():
    sp = R['tables']['spectrum']
    fig, axes = plt.subplots(2, 2, figsize=(10.4, 7.4), sharex=True, sharey=True)
    for i, (kind, ktitle) in enumerate((('all, unweighted', 'every type counted once'),
                                        ('all, frequency-weighted', 'types weighted by training frequency'))):
        for j, (role, rtitle) in enumerate((('input', 'input table'), ('head', 'output head'))):
            ax = axes[i, j]
            for m, name, col, ls in MODELS:
                if m in sp:
                    c = sp[m][role][kind]['cumulative']
                    ax.plot(range(1, len(c) + 1), c, color=col, lw=2, ls=ls, label=name)
            ax.set_xscale('log', base=2); ax.set_xticks((1, 4, 16, 48, 96, 192, 384))
            ax.set_xticklabels(('1', '4', '16', '48', '96', '192', '384'))
            ax.set_xlim(1, 384); ax.set_ylim(0, 1.02)
            ax.set_title(f'{rtitle}: {ktitle}', loc='left', fontsize=10, color=INK)
            if i == 1:
                ax.set_xlabel('number of directions kept')
            if j == 0:
                ax.set_ylabel('share of the rows\' variance')
    axes[0, 0].legend(frameon=False, fontsize=8.5, loc='upper left')
    fig.tight_layout()
    fig.savefig(OUT / 'at_spectrum.png'); plt.close(fig)


def row_prediction(kind='ridge'):
    r2 = R['tables']['r2']['SR2-NP']
    best = R['zero_layer']['best_alpha']
    fit = 'most frequent fifth'
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.5), sharey=True)
    for ax, role, own, other in ((axes[0], 'input', 'input', 'output'), (axes[1], 'head', 'output', 'input')):
        series = (('spectral rows of the same role', f'spectral {own}, alpha {best:g}', BLUE),
                  ('the same, scaled to unit length', f'spectral {own}, unit rows', GREEN),
                  ('the same table of another trained model (SR2-NP-L8)', f"SR2-NP-L8 {'input' if role == 'input' else 'head'}", AMBER),
                  ('the model\'s own other table', 'own other table', RED))
        w = 0.19
        for k, (name, src, col) in enumerate(series):
            vals = [r2[role][src][fit][kind][b] for b, _ in BANDS[:3]]
            xs = [i + (k - 1.5) * (w + 0.02) for i in range(3)]
            ax.bar(xs, vals, width=w, color=col, label=name, edgecolor='white', linewidth=0.8)
            for x, v in zip(xs, vals):
                ax.annotate(f'{v:.2f}', (x, max(v, 0)), xytext=(0, 2), textcoords='offset points', ha='center', fontsize=7.5, color=INK)
        ax.axhline(0, color=MUTED, lw=1)
        ax.set_xticks(range(3)); ax.set_xticklabels([lab for _, lab in BANDS[:3]], fontsize=9)
        ax.set_title(f"SR2-NP's trained {'input table' if role == 'input' else 'output head'}", loc='left', fontsize=10.5, color=INK)
        ax.grid(axis='x', visible=False)
    axes[0].set_ylabel('share of the rows\' variance predicted,\nheld-out types')
    h, l = axes[0].get_legend_handles_labels()
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.legend(h, l, frameon=False, fontsize=9, loc='lower center', ncol=4)
    fig.savefig(OUT / 'at_row_prediction.png'); plt.close(fig)


def plug():
    if 'SR2-NP' not in R['plug']:
        return
    P = R['plug']['SR2-NP']
    v = P['variants']
    rows = (('trained', 'as trained', MUTED),
            ('rare rows rank 96 both', 'rare types\' rows at rank 96, both tables', GREEN),
            ('rare rows rank 48 both', 'rare types\' rows at rank 48, both tables', GREEN),
            ('rank 288 both', 'both tables at rank 288', AMBER),
            ('rank 192 both', 'both tables at rank 192', AMBER),
            ('rank 96 both', 'both tables at rank 96', AMBER),
            ('rank 48 both', 'both tables at rank 48', AMBER),
            ('spectral head', 'head from the spectral rows', BLUE),
            ('spectral input', 'input table from the spectral rows', BLUE),
            ('spectral both', 'both tables from the spectral rows', BLUE),
            ('input rows all equal (floor)', 'input rows all equal (no token identity)', RED),
            ('head rows all equal (floor)', 'head rows all equal (bias only)', RED))
    rows = [r for r in rows if r[0] in v]
    fig, ax = plt.subplots(figsize=(8.6, 0.42 * len(rows) + 1.6))
    ys = range(len(rows))[::-1]
    for y, (key, name, col) in zip(ys, rows):
        ax.barh(y, v[key]['loss'], height=0.62, color=col, edgecolor='white', linewidth=0.8)
        ax.annotate(f"{v[key]['loss']:.3f}", (v[key]['loss'], y), xytext=(5, 0), textcoords='offset points', va='center', fontsize=8.5,
                    color=INK, bbox=dict(fc='white', ec='none', pad=1.2), zorder=5)
    for name, x in (('bigram model', P['bigram_on_these_windows']), ('unigram prior', P['unigram_on_these_windows'])):
        ax.axvline(x, color=MUTED, lw=1.2, ls=(0, (4, 3)))
        ax.annotate(name, (x, len(rows) - 0.45), xytext=(3, 0), textcoords='offset points', fontsize=8.5, color=MUTED)
    ax.set_yticks(list(ys)); ax.set_yticklabels([n for _, n, _ in rows], fontsize=9)
    ax.set_xlabel(f"validation loss of SR2-NP, nats ({P['windows']} windows of 512), nothing retrained")
    ax.set_ylim(-0.6, len(rows) + 0.1)
    ax.grid(axis='y', visible=False)
    fig.savefig(OUT / 'at_plug.png'); plt.close(fig)


def arm_start():
    """Part 7: the length of the rows by frequency fifth, and the untrained arm's loss against the output scale."""
    if 'arm' not in R:
        return
    a = R['arm']
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(11.6, 4.5), gridspec_kw={'wspace': 0.28})
    rl, s_out = a['row_length'], a['model']['with the tables']['output_scale']
    q = range(5)
    med = lambda k, f=1.0: [f * rl[k][f'Q{i}'][2] for i in q]
    for key, f, name, col, ls in (('spectral input', 1.0, 'input rows, spectral', TEAL, SOLID),
                                  ('SR2-NP input', 1.0, 'input rows, SR2-NP trained', TEAL, DASH),
                                  ('spectral output', s_out, f'output rows, spectral times {s_out:g}', VIOLET, SOLID),
                                  ('SR2-NP head', 1.0, 'head rows, SR2-NP trained', VIOLET, DASH)):
        ax.plot(list(q), med(key, f), color=col, lw=2, ls=ls, marker='o', ms=6, mec='white', mew=1.2, label=name)
    ax.set_xticks(list(q)); ax.set_xticklabels(['rarest\nfifth', '', 'middle\nfifth', '', 'most frequent\nfifth'])
    ax.set_ylim(0, 3.5); ax.set_ylabel('median length of a row (mean row removed)')
    ax.set_title('Length of the rows: closed form against trained', loc='left', fontsize=11, color=INK)
    ax.legend(frameon=False, loc='upper center', bbox_to_anchor=(0.5, -0.17), ncol=2, fontsize=9, handlelength=3.2, columnspacing=1.8)
    m, g = a['model'], a['model']['with the tables']['grid']
    for s_in, name, col in ((1.0, 'input rows as factorised', BLUE), (None, "input rows as short as SR2-NP's start", AMBER)):
        pts = sorted((v['output_scale'], v['loss']) for v in g.values() if (abs(v['input_scale'] - 1.0) < 1e-9) == (s_in is not None))
        bx.plot([x for x, _ in pts], [y for _, y in pts], color=col, lw=2, marker='o', ms=6, mec='white', mew=1.2, label=name)
    st = m['with the tables']['start']['loss']
    bx.plot([s_out], [st], marker='o', ms=13, mfc='none', mec=INK, mew=1.4, ls='none')
    bx.annotate(f'proposed start: {st:.3f}', (s_out, st), xytext=(0, -20), textcoords='offset points', ha='center', fontsize=9, color=INK)
    for name, v, dy in (('SR2-NP untrained', m['SR2-NP untrained']['loss'], 4), ('unigram prior', m['unigram'], -12),
                        ('smoothed bigram model', m['bigram'], 4)):
        bx.axhline(v, color=MUTED, lw=1.2, ls=(0, (4, 3)))
        bx.annotate(f'{name}: {v:.3f}', (0.305, v), xytext=(0, dy), textcoords='offset points', color=MUTED, fontsize=9, ha='right')
    bx.set_xticks([0.05, 0.10, 0.14, 0.18, 0.23, 0.30]); bx.set_xlim(0.035, 0.31); bx.set_ylim(5.35, 8.0)
    bx.set_xlabel('scale of the output table'); bx.set_ylabel('loss before any training step, nats')
    bx.set_title('The untrained arm against the scale of its output table', loc='left', fontsize=11, color=INK)
    bx.legend(frameon=False, loc='upper left', bbox_to_anchor=(0.04, 0.80), fontsize=9)
    fig.savefig(OUT / 'at_arm_start.png'); plt.close(fig)


def ff14_twin():
    """Part 8: the untrained GPT-2 twin against the scale of its output table, by input scale; and the zero-layer probe
    of the two maps under the GPT-2 notebook's optimiser settings, for three forms of the head."""
    if 'ff14' not in R:
        return
    f = R['ff14']
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(11.6, 4.6), gridspec_kw={'wspace': 0.30})
    g = f['twin']['grid']
    ramp = ('#93C5FD', '#60A5FA', '#3B82F6', '#1D4ED8', '#1E3A8A')     # input scale, short to long: one hue, light to dark
    ends = []
    for (nm, s_in), col in zip(f['twin']['input_scales'].items(), ramp):
        pts = sorted((v['output_scale'], v['loss']) for v in g.values() if v['form'] == 'output bias at log p' and v['input'] == nm)
        ax.plot([x for x, _ in pts], [y for _, y in pts], color=col, lw=2, marker='o', ms=6, mec='white', mew=1.2)
        ends.append([pts[-1][1], pts[-1][1], f'{s_in:.3g}'])
    ends.sort()
    for lo, hi in zip(ends, ends[1:]):                      # labels at the line ends, at least 0.11 nats apart
        hi[1] = max(hi[1], lo[1] + 0.11)
    for y, ylab, txt in ends:
        ax.annotate(txt, (0.30, y), xytext=(0.313, ylab), textcoords='data', va='center', fontsize=9, color=INK,
                    arrowprops=dict(arrowstyle='-', color=MUTED, lw=0.6, shrinkA=0, shrinkB=3))
    ax.annotate('input scale', (0.313, ends[-1][1]), xytext=(-2, 11), textcoords='offset points', fontsize=9, color=MUTED)
    nl = min(v['loss_no_layers'] for v in g.values() if v['form'] == 'output bias at log p')
    for name, v, dy in (('unigram prior', f['unigram_on_windows'], 4), ('twin with its blocks skipped, best', nl, -12),
                        ('smoothed bigram model', f['bigram_on_windows_arm_stage'], 4)):
        ax.axhline(v, color=MUTED, lw=1.2, ls=(0, (4, 3)))
        ax.annotate(f'{name}: {v:.3f}', (0.092, v), xytext=(0, dy), textcoords='offset points', color=MUTED, fontsize=9)
    ax.set_xticks(sorted({v['output_scale'] for v in g.values()})); ax.set_xlim(0.088, 0.335); ax.set_ylim(5.35, 8.15)
    ax.set_xlabel('scale of the output table'); ax.set_ylabel('loss before any training step, nats')
    ax.set_title('The untrained twin, output bias at log p', loc='left', fontsize=11, color=INK)
    runs = f['map_probe']['runs']
    for form, name, col in (('output bias at log p', 'output bias at log p', BLUE), ('no output bias', 'no output bias', AMBER),
                            ('no output bias, ln_f bias at the in-span prior', "no bias, ln_f's bias at the prior", GREEN)):
        c = runs[form]['held_out']
        bx.plot([s for s, _ in c], [v for _, v in c], color=col, lw=2, label=f'{name}: {c[-1][1]:.3f}')
    c = f['map_probe']['arm_stage_probe_for_comparison']
    bx.plot([s for s, _ in c], [v for _, v in c], color=MUTED, lw=1.4, ls=(0, (4, 3)), label=f"output bias, SR2-NP-AT's settings: {c[-1][1]:.3f}")
    bx.set_ylim(5.6, 9.0); bx.set_xlim(0, 400)
    bx.set_xlabel('step'); bx.set_ylabel('loss on 8,192 held-out pairs, nats')
    bx.set_title("Zero-layer probe of the two maps, FF14's optimiser settings", loc='left', fontsize=11, color=INK)
    bx.legend(frameon=False, loc='upper right', fontsize=9, title='head form: loss at step 400', title_fontsize=9, alignment='left')
    fig.savefig(OUT / 'at_ff14_twin.png'); plt.close(fig)


def head_forms():
    """Part 11: the loss with each fitted head minus the trained head's, against the number of trained columns, one
    panel per model; three forms per panel."""
    if 'head' not in R:
        return
    names = [(n, t) for n, t in (('SR2-NP', 'SR2-NP (2 layers)'), ('SR2-NP-L8', 'SR2-NP-L8 (8 layers)'), ('FF14', 'FF14 (transformer, 8 blocks)'))
             if n in R['head']]
    ranks = (0, 1, 4, 16, 64, 128, 256)
    pos = {r: i for i, r in enumerate(ranks)}
    fig, axes = plt.subplots(1, len(names), figsize=(4.1 * len(names), 4.5), sharey=True, gridspec_kw={'wspace': 0.08})
    axes = [axes] if len(names) == 1 else list(axes)
    top = 1.62
    for ax, (n, title) in zip(axes, names):
        f = R['head'][n]['forms']
        series = (('frozen table, map, r columns', BLUE, [(0, 'map')] + [(r, f'map + {r} columns') for r in ranks[1:-1]]),
                  ('the same with a gain per type', GREEN, [(0, 'map + gain')] + [(r, f'map + gain + {r} columns') for r in ranks[1:-1]]),
                  ('r columns alone, no table', AMBER, [(r, f'{r} columns alone') for r in ranks[1:]]))
        for label, col, pts in series:
            xy = [(pos[r], f[k]['minus_trained']) for r, k in pts if k in f]
            ax.plot([x for x, _ in xy], [y for _, y in xy], color=col, lw=2, marker='o', ms=6, mec='white', mew=1.2, label=label,
                    clip_on=True)
        ax.set_xticks(range(len(ranks))); ax.set_xticklabels([str(r) for r in ranks])
        ax.set_xlim(-0.35, len(ranks) - 0.65); ax.set_ylim(0, top)
        ax.set_title(title, loc='left', fontsize=11, color=INK)
        ax.set_xlabel('trained columns, r')
        hi = [(r, f[f'{r} columns alone']['minus_trained']) for r in ranks[1:] if f.get(f'{r} columns alone', {}).get('minus_trained', 0) > top]
        if hi:                                                 # the columns-alone points above the panel, in words
            ax.text(0.03, 0.04, 'above the panel, columns alone:\n' + ', '.join(f'{r}: +{v:.1f}' for r, v in hi),
                    transform=ax.transAxes, fontsize=8.5, color=MUTED, va='bottom')
        m = f['map']['minus_trained']
        ax.annotate(f'map alone: +{m:.2f}', (0, m), xytext=(8, 9), textcoords='offset points', fontsize=9, color=MUTED)
    axes[0].set_ylabel('loss above the trained head, nats')
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, frameon=False, loc='lower center', ncol=3, fontsize=9.5, bbox_to_anchor=(0.5, -0.02))
    fig.subplots_adjust(bottom=0.2)
    fig.savefig(OUT / 'at_head_forms.png'); plt.close(fig)


if __name__ == '__main__':
    zero_layer(); spectrum(); row_prediction(); plug(); arm_start(); ff14_twin(); head_forms()
    print('written to', OUT.name)
