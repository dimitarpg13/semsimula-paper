#!/usr/bin/env python3
"""The swaps of the embedding matcher read against fixed rival clouds (companion_notes/semantic_templates/
The_Embedding_Template_Matcher.md, §8). Descriptive; no call.
    python3 template_embedding_fixed_rival.py RUNDIR OUTDIR stem
Rebuilds the matcher of template_embedding_walkthrough.py from RUNDIR/robust_<stem>.pkl or a copy of the dataset repo
semsimula-template-battery (template_robust_io.load_robust; that script is executed up to its refit
without the connective's position, so the fit is the same code) and first checks the rebuild against the stored
OUTDIR/template_embedding_walkthrough_<stem>.json: threshold, cloud centres, base log odds of the MP template, and every stored swap.

The log odds of the MP template follow whichever rival cloud is nearest, so changes in them do not add and are not shares. Against
one fixed rival cloud q the margin L_MP - L_q, with L_p = -|y - m_p|^2 / 2, is linear in y and y is linear in the coordinates, so the
changes of single swaps add up to the change of the full move (every coordinate replaced). For the modus ponens premise of the worked
clause pair and each premise whose values are swapped in (near miss, paraphrase, denied antecedent, unrelated) it writes:
  - the margin against every cloud before, and its change under the full move;
  - for the fixed rivals (the cloud nearest the swapped-in premise, the near-miss, denied-antecedent and affirmed-disjunct clouds):
    each coordinate's change of the margin, its share of the full move's change, and the sum of the single changes (the check);
  - for each single swap, the change of the log odds and the rival cloud nearest after it.
It also writes the end-to-end calculation of the worked premise's log odds before and after the swap of the deciding coordinate
("premise 2 to clause 1, worst 2") by the near miss's value: the standardised step, that coordinate's row of B, the projection before
and after, the squared distances, every margin's slope and value, and the log odds from the margins (checked against llr).
Also stores the projection (mu0, sd, B) and the centres, which the walkthrough file does not. Writes
OUTDIR/template_embedding_fixed_rival_<stem>.json."""
import json, sys
from pathlib import Path
_W = Path(__file__).with_name('template_embedding_walkthrough.py').read_text()
exec(_W[:_W.index("# without the position")])          # c (clouds), XF, idx, nms, base, llr, out['swaps'], rho, s, OUT

stored = json.loads((OUT / f'template_embedding_walkthrough_{s}.json').read_text())
check = dict(
    rho=[float(rho), stored['rho']],
    largest_centre_difference=float(max(np.abs(np.array(stored['classes'][k]['centre']) - c.C[ids[k]]).max() for k in c.cl)),
    base_log_odds=[float(llr(base)), stored['base log odds']],
    largest_swap_difference={o: float(max(abs(a[3] - b[3]) for a, b in zip(out['swaps'][o], stored['swaps'][o]))) for o in out['swaps']},
    same_swap_order={o: [a[0] for a in out['swaps'][o]] == [b[0] for b in stored['swaps'][o]] for o in out['swaps']})
print('check against the stored walkthrough:', check, flush=True)


def L(xf):
    y = ((xf - c.mu0) / c.sd) @ c.B
    return -.5 * ((y - c.C) ** 2).sum(1)


i_mp = ids['cond:MP']
def margins(xf):
    l_ = L(xf); return l_[i_mp] - l_                    # margin of MP against every cloud (0 against itself)
def nearest_rival(xf):
    l_ = L(xf); return c.cl[[k for k in np.argsort(-l_) if k != i_mp][0]]


m0 = margins(base); res = {}

# the end-to-end calculation of the worked premise's log odds, before and after the swap of the deciding coordinate by the near
# miss's value (the note's appendix): every quantity from the standardised coordinate to the decision
jd = nms.index('premise 2 to clause 1, worst 2'); o_near = XF[idx['if-then:near']]
x_a = base.copy(); x_a[jd] = o_near[jd]
y_b = ((base - c.mu0) / c.sd) @ c.B; dz = float((o_near[jd] - base[jd]) / c.sd[jd]); dy = dz * c.B[jd]; y_a = y_b + dy
mb, ma = margins(base), margins(x_a)
lo_m = lambda mg: float(-np.logaddexp.reduce(-np.delete(mg, i_mp)))      # log odds = -log sum over rivals of exp(-margin)
show = ['cond:MP', 'disj:P', 'cond:DA', 'cond:near']
e2e = dict(coordinate=nms[jd], value_mp=float(base[jd]), value_near=float(o_near[jd]), mean=float(c.mu0[jd]), sd=float(c.sd[jd]), dz=dz,
           row_of_B=c.B[jd].tolist(), y_before=y_b.tolist(), dy=dy.tolist(), y_after=y_a.tolist(),
           y_after_check=float(np.abs(y_a - ((x_a - c.mu0) / c.sd) @ c.B).max()),
           centres={q: c.C[ids[q]].tolist() for q in show},
           sq_before={q: ((y_b - c.C[ids[q]]) ** 2).tolist() for q in show}, sq_after={q: ((y_a - c.C[ids[q]]) ** 2).tolist() for q in show},
           d2_before={k: float(((y_b - c.C[ids[k]]) ** 2).sum()) for k in c.cl}, d2_after={k: float(((y_a - c.C[ids[k]]) ** 2).sum()) for k in c.cl},
           slope={k: float(c.B[jd] @ (c.C[i_mp] - c.C[ids[k]])) for k in c.cl},
           margins_before={k: float(mb[ids[k]]) for k in c.cl}, margins_after={k: float(ma[ids[k]]) for k in c.cl},
           log_odds_before=lo_m(mb), log_odds_after=lo_m(ma), llr_before=float(llr(base)), llr_after=float(llr(x_a)),
           nearest_rivals_after=[(c.cl[k], float(ma[k])) for k in np.argsort(ma) if k != i_mp][:5],
           y_before_matches_stored=float(np.abs(y_b - np.array(stored['work']['if-then:MP']['y'])).max()))
print('\nend to end:', {k: e2e[k] for k in ('value_mp', 'value_near', 'sd', 'dz', 'log_odds_before', 'log_odds_after', 'llr_after', 'y_after_check', 'y_before_matches_stored')})
print('  slope of the margin per unit of z, and margins before -> after:', {q: (round(e2e['slope'][q], 3), round(e2e['margins_before'][q], 3), round(e2e['margins_after'][q], 3)) for q in show[1:]})
print('  nearest rivals after the swap:', [(a, round(b, 3)) for a, b in e2e['nearest_rivals_after']])
for other in ('near', 'MPsyn', 'DA', 'U'):
    o = XF[idx[f'if-then:{other}']]
    own = nearest_rival(o)
    fixed = list(dict.fromkeys([own, 'cond:near', 'cond:DA', 'disj:P']))
    full = margins(o) - m0
    per = []
    for j in range(len(base)):
        x = base.copy(); x[j] = o[j]; mj = margins(x) - m0
        per.append(dict(coordinate=nms[j], mp=float(base[j]), other=float(o[j]), log_odds_change=float(llr(x) - llr(base)),
                        nearest_rival_after=nearest_rival(x), margin_change={q: float(mj[ids[q]]) for q in fixed}))
    tops = {q: [dict(coordinate=p['coordinate'], change=p['margin_change'][q], share=p['margin_change'][q] / float(full[ids[q]]))
                for p in sorted(per, key=lambda p: p['margin_change'][q])[:10]] for q in fixed}
    res[other] = dict(
        nearest_cloud_of_the_swapped_in_premise=own, fixed_rivals=fixed,
        nearest_rival_before=nearest_rival(base),
        margin_before={q: float(m0[ids[q]]) for q in fixed},
        full_move_margin_change={q: float(full[ids[q]]) for q in fixed},
        sum_of_single_changes={q: float(sum(p['margin_change'][q] for p in per)) for q in fixed},
        full_move_log_odds_change=float(llr(o) - llr(base)),
        largest_by_rival=tops,
        largest_log_odds_swaps=sorted(per, key=lambda p: p['log_odds_change'])[:5])
    r_ = res[other]
    print(f"\nswapped in: {other}; nearest cloud of that premise {own}; nearest rival before {r_['nearest_rival_before']}; "
          f"full move of the log odds {r_['full_move_log_odds_change']:.2f}")
    for q in fixed:
        t0 = tops[q][0]
        print(f"  against {q:10s}: margin {r_['margin_before'][q]:7.2f}, full move {r_['full_move_margin_change'][q]:8.2f}, "
              f"sum of single swaps {r_['sum_of_single_changes'][q]:8.2f}; largest: {t0['coordinate']} {t0['change']:.2f} ({100 * t0['share']:.0f}%); "
              f"next: {tops[q][1]['coordinate']} {tops[q][1]['change']:.2f} ({100 * tops[q][1]['share']:.0f}%)")
    for p in r_['largest_log_odds_swaps'][:3]:
        print(f"  log odds swap {p['coordinate']}: {p['log_odds_change']:.2f}, nearest rival after: {p['nearest_rival_after']}")

result = dict(stem=s, check=check, coordinates=nms, mu0=c.mu0.tolist(), sd=c.sd.tolist(), B=c.B.tolist(),
              classes=c.cl, centres=c.C.tolist(), base_margins={k: float(m0[ids[k]]) for k in c.cl}, end_to_end=e2e, swaps=res)
(OUT / f'template_embedding_fixed_rival_{s}.json').write_text(json.dumps(result, indent=1))
print('wrote', OUT / f'template_embedding_fixed_rival_{s}.json')
