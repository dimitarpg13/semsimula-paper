#!/usr/bin/env python3
"""Task B, meaning set only by context: the gate TG1 and the calls TB1 to TB5 (2026-11-28; written before any model reading).
    python3 template_bcontext_calls.py RESDIR np,g2,l4,w2
RESDIR holds template_bcontext_<stem>.json (template_analogy_analysis.py, tag=bcontext) and template_summary_state_bcontext_<stem>.json
(template_summary_state.py, tag=bcontext). Calls: companion_notes/semantic_templates/Task_B_Meaning_Set_by_Context.md, §4 and §5.
The reader at "Therefore" is task A's reader: for the two-layer models the best of the states after layers 0 and 1 (h1, h2), for
the deeper models the best single state (h1 ... hL); 'states' (all read together) is reported, not called. A call hits when the
point estimate is above 0.5 and the lower end of its interval is above 0.5. Where a call needs two levels at once (TB2, TB4), one
state must pass both. TB5 compares, per model, the state whose twin reading averaged over the five levels is highest."""
import json, sys
from pathlib import Path
RES, STEMS = Path(sys.argv[1]), sys.argv[2].split(',')
TWO = {'np', 'g2'}; LV5 = ('SN', 'SCa', 'SCb', 'PCa', 'PCb')
hit = lambda x: x[0] > .5 and x[1] > .5
f3 = lambda x: f'{x[0]:.3f} [{x[1]:.3f}, {x[2]:.3f}]'
out = {}


def reader_states(q, s):
    hs = sorted((k for k in q if k[0] == 'h' and k[1:].isdigit() and k != 'h0'), key=lambda k: int(k[1:]))
    return hs[:2] if s in TWO else hs


print('TG1: token identity and the embedding tie (0.500) on every reading; check premises within 0.001')
tg = {}
for s in STEMS:
    A = json.loads((RES / f'template_bcontext_{s}.json').read_text()); bad = []
    for nm in ('lex', 'h0'):
        for lv, r in A['original'][nm].items():
            for rd in ('foil', 'twin', 'other'):
                if rd in r and abs(r[rd][0] - .5) > 1e-9: bad.append((nm, lv, rd, r[rd][0]))
    S = json.loads((RES / f'template_summary_state_bcontext_{s}.json').read_text())
    for nm in ('length', 'h0'):
        for k, v in S[nm]['analogy'].items():
            if abs(v[0] - .5) > 1e-9: bad.append((f'{nm} at Therefore', k, v[0]))
    chk = max(A['check_max_abs_cosine_diff'].values()); tg[s] = dict(pass_=not bad and chk < 1e-3, check=chk, failures=bad)
    print(f'  {s}: {"pass" if tg[s]["pass_"] else "FAIL"}; check max {chk:.5f}; failures {bad}')
out['TG1'] = tg

R = {s: json.loads((RES / f'template_summary_state_bcontext_{s}.json').read_text()) for s in STEMS}
an = lambda s, h, key: R[s][h]['analogy'][key]


def call(name, levels, rd):
    per = {}
    for s in STEMS:
        if not tg[s]['pass_']: continue
        rows = {h: [an(s, h, f'{lv} {rd}') for lv in levels] for h in reader_states(R[s], s)}
        ok = [h for h, v in rows.items() if all(hit(x) for x in v)]
        best = max(rows, key=lambda h: min(x[0] for x in rows[h]))
        per[s] = dict(hit=bool(ok), passing_states=ok, best=best, best_values={lv: rows[best][i] for i, lv in enumerate(levels)})
    h_ = any(v['hit'] for v in per.values()); out[name] = dict(hit=h_, per_model=per)
    print(f'{name}: {"HIT" if h_ else "miss"}  ({rd} on {", ".join(levels)})')
    for s, v in per.items(): print(f'  {s}: best {v["best"]} ' + '; '.join(f'{lv} {f3(x)}' for lv, x in v['best_values'].items()) + (f'  passing {v["passing_states"]}' if v['hit'] else ''))


call('TB1', ('PX',), 'foil'); call('TB2', ('PCa', 'PCb'), 'twin'); call('TB3', ('SN',), 'twin'); call('TB4', ('SCa', 'SCb'), 'twin')
avg = {}
for s in ('w2', 'np'):
    rows = {h: sum(an(s, h, f'{lv} twin')[0] for lv in LV5) / len(LV5) for h in reader_states(R[s], s)}
    b = max(rows, key=rows.get); avg[s] = dict(best=b, value=rows[b], all=rows)
out['TB5'] = dict(hit=avg['w2']['value'] > avg['np']['value'], per_model=avg)
print(f'TB5: {"HIT" if out["TB5"]["hit"] else "miss"}  (best twin averaged over {", ".join(LV5)}): w2 {avg["w2"]["best"]} {avg["w2"]["value"]:.3f} against np {avg["np"]["best"]} {avg["np"]["value"]:.3f}')

print('\nAll readings at "Therefore" (point estimates), per model and state:')
keys = [f'{lv} {rd}' for lv in ('SX', 'SN', 'SCa', 'SCb', 'PX', 'PN', 'PCa', 'PCb') for rd in ('twin', 'other', 'foil') if f'{lv} {rd}' in R[STEMS[0]]['h1']['analogy']]
print('  model state   ' + ' '.join(f'{k:>9s}' for k in keys))
for s in STEMS:
    for h in [k for k in R[s] if k != 'length']:
        print(f'  {s:5s} {h:7s} ' + ' '.join(f'{an(s, h, k)[0]:9.3f}' for k in keys))
(RES / 'template_bcontext_calls.json').write_text(json.dumps(out, indent=1))
