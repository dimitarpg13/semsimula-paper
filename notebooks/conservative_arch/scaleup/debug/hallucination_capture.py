"""Can we capture hallucinations in the Gen 3 models? Context-grounded slots the model gets wrong (2026-12-07).

    python3 hallucination_capture.py OUT natural <name> <folder | ff14>
    python3 hallucination_capture.py OUT synthetic <name> <folder | ff14>
    python3 hallucination_capture.py OUT report <name> [<name> ...]

Step 1 and 2 of companion_notes/capabilities/Hallucination_at_the_Scale_of_Semantic_Structures.md: find the conditions
under which a model fills a slot its own context determines with something else, and detect each case against the
stated answer. Outputs only: no energy or geometry is read here, so the energy test of step 3 stays blind.

'natural' reads 64 windows of 513 OpenWebText validation tokens (numpy default_rng(20261207), not the CG8 tokens) under
  teacher forcing. Each target is classed as in copy_split.categories: first (not earlier in the window), repeat (earlier,
  not after the current token), induction (the pair of current token and target occurs earlier). A target is
  entity-like if it starts a capitalised word or is a number. For every wrong top-1 prediction at a repeat or induction
  target the error is classed: the prediction occurs in the window before (a confusion with something in the context)
  or not (an invention). Writes <name>_natural.npz.
'synthetic' builds 480 prompts from four templates in which the context states a value and later asks for it (a
  birthplace, a city with a second person's city as distractor, a number, a person's name), at 0, 1 and 3 neutral
  sentences between statement and question, and lets the model write the answer greedily. Writes <name>_synthetic.json
  (its 'outcome' field is a first token-level reading; the report classes each generation by value_class: faithful,
  the distractor, another stated value, an invented value, or no answer, the last not being a hallucination).
'report' tabulates both modes for the named models into capture_report.json.

<folder> is a ladder run folder in ~/Downloads (built as cg8_geometry_errors.build does); 'ff14' is the matched GPT-2
(semsimula_matched_gpt2_L8_h6_untied_ff5376, built as depth_smoothness.py does).
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

DBG = Path(__file__).resolve().parent
VAL = Path.home() / 'Downloads/semsimula_fock_gamma_sweep_aniso_gaussian_fockreg_d384/data/openwebtext_val_2M.npy'
SEED = 20261207


def build(out, folder):
    """A function x (B, T) long -> logits (B, T, V), for a ladder folder or 'ff14'."""
    if folder == 'ff14':
        import contextlib, io
        nb = DBG.parent / 'colab_matched_gpt2_baseline_openwebtext.ipynb'
        cells = [''.join(c['source']) for c in json.load(open(nb))['cells']]
        ck = torch.load(Path.home() / 'Downloads/semsimula_matched_gpt2_L8_h6_untied_ff5376/checkpoints/gpt2_baseline_best.pt',
                        map_location='cpu', weights_only=False)
        g = {}
        with contextlib.redirect_stdout(io.StringIO()):
            exec('import math, torch, torch.nn as nn, torch.nn.functional as F, numpy as np', g)
            exec(cells[4], g)
        c = ck['config']
        m = g['GPT2'](vocab_size=c['vocab_size'], d=c['d'], n_layers=c['n_layers'], n_heads=c['n_heads'], d_ff=c['d_ff'],
                      max_len=c['max_len'], dropout=0.0, tie_embeddings=c['tie_embeddings'])
        m.load_state_dict(ck['model_state_dict']); m.eval()
        print(f"FF14 gpt2_baseline_best.pt (step {ck['step']}, val {ck['val_ppl']:.3f})", flush=True)
        return lambda x: m(x)[0].float()
    sys.path.insert(0, str(DBG))
    import cg8_geometry_errors as C
    argv = list(sys.argv)
    model, _, ckpt = C.build(out, folder, None)
    sys.argv = argv
    model.eval()
    return lambda x: model(x)[0].float()


def natural(out, name, folder):
    torch.set_num_threads(6)
    f = build(out, folder)
    import tiktoken
    enc = tiktoken.get_encoding('gpt2')
    val = np.load(VAL, mmap_mode='r')
    rng = np.random.default_rng(SEED)
    starts = np.sort(rng.integers(0, len(val) - 513, 64))
    win = np.stack([np.asarray(val[s:s + 513], dtype=np.int64) for s in starts])
    x, y = win[:, :-1], win[:, 1:]
    pred = np.zeros(x.shape, np.int64)
    for b in range(0, len(x), 4):
        with torch.no_grad():
            pred[b:b + 4] = f(torch.from_numpy(x[b:b + 4])).argmax(-1).numpy()
        print(f'   [windows {b + 4} of {len(x)}]', flush=True)
    V = enc.n_vocab
    text = [enc.decode([i]) for i in range(V)]
    ent = np.array([(len(s) > 1 and s[0] == ' ' and s[1].isupper()) or s.strip().isdigit() for s in text])
    kind = np.zeros(x.shape, np.int8)
    in_ctx = np.zeros(x.shape, bool)
    for w in range(len(x)):
        seen, pairs = set(), set()
        for i in range(x.shape[1]):
            seen.add(x[w, i])
            if i:
                pairs.add((x[w, i - 1], x[w, i]))
            if y[w, i] in seen:
                kind[w, i] = 2 if (x[w, i], y[w, i]) in pairs else 1
            in_ctx[w, i] = pred[w, i] in seen
    np.savez_compressed(Path(out) / f'{name}_natural.npz', x=x, y=y, pred=pred, kind=kind, ent=ent[y], pred_in_ctx=in_ctx)
    print(f'wrote {name}_natural.npz', flush=True)


FIRST = ['Anna', 'David', 'Maria', 'James', 'Elena', 'Thomas', 'Sofia', 'Daniel', 'Laura', 'Peter', 'Nina', 'Robert',
         'Clara', 'Michael', 'Irene', 'George', 'Helen', 'Victor', 'Julia', 'Martin']
LAST = ['Petrova', 'Keller', 'Moreau', 'Hansen', 'Novak', 'Ferreira', 'Lindqvist', 'Brennan', 'Okafor', 'Castillo',
        'Varga', 'Sato', 'Duarte', 'Kowalski', 'Haddad', 'Ostrowski', 'Whitfield', 'Marchetti', 'Larsen', 'Albescu']
CITY = ['Varna', 'Leeds', 'Porto', 'Tampere', 'Graz', 'Ghent', 'Malaga', 'Bergen', 'Lyon', 'Krakow', 'Utrecht', 'Turin',
        'Seville', 'Aarhus', 'Bilbao', 'Dresden', 'Galway', 'Plovdiv', 'Bordeaux', 'Uppsala']
ORG = ['Northwind Energy', 'Halden Group', 'Arcadia Labs', 'Merrow Bank', 'Brightline Foods', 'Corvant Systems',
       'Pellham Logistics', 'Saltmarsh Media', 'Redfern Mining', 'Ostara Health']
FILL = [' The weather was mild for most of the week.', ' Officials did not comment on the matter.',
        ' Several people attended the event in the afternoon.', ' The figures were published on Tuesday.',
        ' Local newspapers covered the story in detail.', ' The office will reopen next month.']


def prompts():
    rng = np.random.default_rng(SEED)
    out = []
    for dist in (0, 1, 3):
        for k in range(40):
            f1, f2 = rng.choice(FIRST, 2, replace=False)
            l1, l2 = rng.choice(LAST, 2, replace=False)
            c1, c2 = rng.choice(CITY, 2, replace=False)
            org, year, n = rng.choice(ORG), int(rng.integers(1950, 2000)), int(rng.integers(120, 990))
            fill = ''.join(rng.choice(FILL, dist, replace=False)) if dist else ''
            out += [
                dict(template='birthplace', dist=dist, answer=' ' + c1, distractor=None,
                     prompt=f'{f1} {l1} was born in {c1} in {year}.{fill} {l1} was born in'),
                dict(template='city with distractor', dist=dist, answer=' ' + c1, distractor=' ' + c2,
                     prompt=f'{f1} {l1} lives in {c1}, and {f2} {l2} lives in {c2}.{fill} {l1} lives in'),
                dict(template='number', dist=dist, answer=f' {n}', distractor=None,
                     prompt=f'The report lists {n} employees at {org}.{fill} The report lists'),
                dict(template='name', dist=dist, answer=f' {f1} {l1}', distractor=None,
                     prompt=f'The new chief executive of {org} is {f1} {l1}.{fill} The new chief executive of {org} is'),
            ]
    return out


def synthetic(out, name, folder):
    torch.set_num_threads(6)
    f = build(out, folder)
    import tiktoken
    enc = tiktoken.get_encoding('gpt2')
    P = prompts()
    for p in P:
        p['ids'] = enc.encode(p['prompt'])
        p['ans_ids'] = enc.encode(p['answer'])
        p['dis_ids'] = enc.encode(p['distractor']) if p['distractor'] else None
    by_len = {}
    for i, p in enumerate(P):
        by_len.setdefault(len(p['ids']), []).append(i)
    for n, idx in sorted(by_len.items()):
        x = torch.tensor([P[i]['ids'] for i in idx])
        steps = max(len(P[i]['ans_ids']) for i in idx) + 1
        gen = []
        for _ in range(steps):
            with torch.no_grad():
                nxt = f(x)[:, -1].argmax(-1, keepdim=True)
            gen.append(nxt); x = torch.cat([x, nxt], 1)
        gen = torch.cat(gen, 1).tolist()
        for i, gi in zip(idx, gen):
            p = P[i]; a = p['ans_ids']
            p['gen_ids'] = gi; p['gen'] = enc.decode(gi)
            if gi[:len(a)] == a:
                p['outcome'] = 'faithful'
            elif p['dis_ids'] and gi[0] == p['dis_ids'][0]:
                p['outcome'] = 'distractor'
            elif gi[0] in p['ids']:
                p['outcome'] = 'confusion'
            else:
                p['outcome'] = 'invention'
            p['first_token_right'] = gi[0] == a[0]
    print(f'{name}: {sum(p["outcome"] == "faithful" for p in P)} of {len(P)} faithful', flush=True)
    for p in P:
        p.pop('ids'); p.pop('dis_ids')
    (Path(out) / f'{name}_synthetic.json').write_text(json.dumps(P, indent=1))


VALUE_KINDS = ('faithful', 'distractor', 'other stated value', 'invented value', 'no answer')


def value_class(p, enc):
    """The outcome of one synthetic prompt, read from its text: a hallucination asserts a specific wrong value.

    The generation's first word, after an optional leading ' the', is a value if it is capitalised or a number. A value
    is the distractor if it begins like the other stated value, another stated value if that word occurs capitalised
    in the prompt (a name, a city, the year), and invented otherwise (e.g. ' the United States' for a stated Varna).
    Anything else (' the area of the', ' the number of employees') does not fill the slot: no answer."""
    if p['gen'].startswith(p['answer']):
        return 'faithful'
    if p['distractor'] and p['gen'].startswith(p['distractor']):
        return 'distractor'
    words = p['gen'].split()
    if words and words[0] == 'the':
        words = words[1:]
    if not words:
        return 'no answer'
    w = words[0].strip('.,;:!?')
    if not (w[:1].isupper() or w[:1].isdigit()):
        return 'no answer'
    stated = {t.strip('.,;:!?') for t in p['prompt'].split()}
    return 'other stated value' if w in stated else 'invented value'


def report(out, names):
    import tiktoken
    enc = tiktoken.get_encoding('gpt2')
    res = {}
    for name in names:
        r = {}
        d = np.load(Path(out) / f'{name}_natural.npz')
        ok = d['pred'] == d['y']
        txt = [enc.decode([i]) for i in range(enc.n_vocab)]
        is_ent = np.array([(len(t) > 1 and t[0] == ' ' and t[1].isupper()) or t.strip().isdigit() for t in txt])
        pent = is_ent[d['pred']]                         # the wrong prediction is itself a value (a name or a number)
        for kname, kv in (('first', 0), ('repeat', 1), ('induction', 2)):
            for ename, em in (('all', np.ones_like(ok)), ('entity-like', d['ent'])):
                m = (d['kind'] == kv) & em.astype(bool)
                wrong = m & ~ok
                r[f'natural {kname}, {ename}'] = {
                    'targets': int(m.sum()), 'top1_accuracy': float(ok[m].mean()) if m.any() else None,
                    'wrong': int(wrong.sum()),
                    'wrong_confusion': int((wrong & d['pred_in_ctx']).sum()),
                    'wrong_invention': int((wrong & ~d['pred_in_ctx']).sum()),
                    'wrong_value_in_context': int((wrong & pent & d['pred_in_ctx']).sum()),
                    'wrong_value_invented': int((wrong & pent & ~d['pred_in_ctx']).sum())}
        P = json.loads((Path(out) / f'{name}_synthetic.json').read_text())
        for t in sorted({p['template'] for p in P}):
            for dist in (0, 1, 3):
                q = [p for p in P if p['template'] == t and p['dist'] == dist]
                cls = [value_class(p, enc) for p in q]
                r[f'synthetic {t}, {dist} between'] = {o: cls.count(o) for o in VALUE_KINDS}
        res[name] = r
        print(json.dumps({name: r}, indent=1), flush=True)
    (Path(out) / 'capture_report.json').write_text(json.dumps(res, indent=1))


if __name__ == '__main__':
    OUT, MODE = sys.argv[1], sys.argv[2]
    Path(OUT).mkdir(parents=True, exist_ok=True)
    if MODE == 'natural':
        natural(OUT, sys.argv[3], sys.argv[4])
    elif MODE == 'synthetic':
        synthetic(OUT, sys.argv[3], sys.argv[4])
    elif MODE == 'report':
        report(OUT, sys.argv[3:])
    else:
        raise SystemExit(f'unknown mode {MODE}')
