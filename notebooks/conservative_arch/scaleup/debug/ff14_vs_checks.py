#!/usr/bin/env python3
"""Checks of variable-step training in the matched GPT-2 notebook (2026-12-31), on a CPU.

The switch is Cell 0's VARIABLE_STEP_COUNTS of colab_matched_gpt2_baseline_openwebtext.ipynb (arms FF14-VS and
FF14-2B-VS; companion_notes/depth_ladder/Variable_Step_Transformer_Contrast.md, section 11). The script runs the
notebook's own cells, from the working tree (NEW) and from a pinned commit before the switch (BASE), and compares.

    python3 ff14_vs_checks.py [base=2d268762] [threads=4] [ckpt=FF14_BEST.pt val=OWT_VAL.npy stored=DSM_FF14.json]

  1. tags      Cell 0 under the settings of every earlier arm of this notebook gives BASE's tag and BASE's values;
               the four settings files of this notebook pass the runner's dry run.
  2. model     FF14 at full size (76,614,144 parameters), seed 0: NEW's starting weights are BASE's; on one batch
               the loss and every gradient are BASE's to the last bit with the switch off (n_steps None), at
               n_steps = 8, and through the scaled step at length 1.
  3. order     the walk at N = 12, 16, 24, 32, 10, 20 applies the blocks in the order min(floor(8 j / N), 7) at
               length 8 / N; the depth time each block receives; the logits equal those of an independent walk
               written as the reader debug/depth_smoothness.py writes it.
  4. training  the notebook's Cells 0, 3, 4, 5 on a small model and synthetic tokens, 8 steps:
               (a) switch off, NEW against BASE: the log, the final weights, the AdamW state and the checkpoint
                   files are equal, and the checkpoints have the same keys;
               (b) switch on: the batch sampler ends in the state of the fixed-step run (the same batches), the
                   evaluation runs at 8 steps, the drawn counts are those of a generator seeded SEED + 4,000,000
                   (the ladder notebook's draw), and the probe's value at 8 steps is the model's own loss;
               (c) switch on, a run resumed at step 4 from a branch checkpoint ends in the weights of the run
                   without a break, with the same counts drawn.
  5. probe     (with ckpt, val, stored) the notebook's walk on FF14's best checkpoint reproduces the penalties
               measured on 2026-12-01 at 12, 16, 24 and 32 steps (results/depth_smoothness/depth_smoothness_ff14.json),
               on the same 12 batches. The checkpoint is loaded with weights_only=True.

Cell 1 (the environment) and Cell 2 (the data) are not run: the script sets the device to 'cpu' and the folders to a
temporary directory, and supplies synthetic tokens. The resume of 4 (c) is from a branch checkpoint copied in as the
latest one, the notebook's own route for a continued run. Cell 4 builds the model before Cell 5 seeds PyTorch's
generator, so the starting weights come from the generator's state at that moment (in a fresh process, PyTorch's fixed
default seed); the script sets that state to one value before each run.
Exit status 0 only if every check passes."""
import contextlib, io, json, math, shutil, subprocess, sys, tempfile, time
from fractions import Fraction
from pathlib import Path
import numpy as np, torch
import torch.nn as nn, torch.nn.functional as F

HERE = Path(__file__).resolve().parent
SCALEUP = HERE.parent
sys.path.insert(0, str(SCALEUP))
from run_notebook_cells import apply_settings, cells_by_label, load_settings     # noqa: E402

OPTS = dict(a.split('=', 1) for a in sys.argv[1:] if '=' in a)
BASE_REF = OPTS.get('base', '2d268762')
torch.set_num_threads(int(OPTS.get('threads', 4)))
NB_NAME = 'colab_matched_gpt2_baseline_openwebtext.ipynb'
NEW = cells_by_label(json.loads((SCALEUP / NB_NAME).read_text()))
_rel = subprocess.run(['git', '-C', str(SCALEUP), 'rev-parse', '--show-prefix'], capture_output=True, text=True,
                      check=True).stdout.strip()
BASE = cells_by_label(json.loads(subprocess.run(['git', '-C', str(SCALEUP), 'show', f'{BASE_REF}:{_rel}{NB_NAME}'],
                                                capture_output=True, text=True, check=True).stdout))
VS_NAMES = ('VARIABLE_STEP_COUNTS', 'VARIABLE_STEP_PROBE_EVERY', 'VARIABLE_STEP_PROBE_N')
RESULTS, T0 = [], time.time()


def check(name, ok, detail=''):
    RESULTS.append(bool(ok))
    print(f'{"PASS" if ok else "FAIL"}  {name}' + (f'   [{detail}]' if detail else ''), flush=True)


def quiet_exec(src, g, label):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        exec(compile(src, f'<{label}>', 'exec'), g)
    return buf.getvalue()


def cell0(cells, sets):
    g = {'__name__': '__main__'}
    out = quiet_exec(apply_settings(cells['0'][1], {k: f'{k} = {v}' for k, v in sets.items()}), g, 'Cell 0')
    return g, out


def config_of(g):
    return {k: v for k, v in g.items() if k.isupper() and not k.startswith('_') and k not in VS_NAMES}


# ───────────────────────────── 1. tags ─────────────────────────────
print(f'== 1. tags  (BASE = {BASE_REF}, NEW = the working tree)')
FF14 = {'D_FF': '5376', 'TIE_EMBEDDINGS': 'False', 'LR': '1.2e-3', 'LR_SCHEDULE': "'wsd'"}
ARMS = {
    'the published baseline': {},
    'W2': {'LR': '1.2e-3', 'LR_SCHEDULE': "'wsd'"},
    'W1': {'LR_SCHEDULE': "'wsd'"},
    'GPT-2-2B': {'LR': '1.2e-3', 'LR_SCHEDULE': "'wsd'", 'TOTAL_STEPS': '130_000'},
    'TinyStories': {'CORPUS': "'tinystories'", 'LR': '1.2e-3', 'LR_SCHEDULE': "'wsd'", 'TOTAL_STEPS': '19_250',
                    'SCHEDULE_STEPS': '16_250'},
    'code': {'CORPUS': "'code'", 'LR': '1.2e-3', 'LR_SCHEDULE': "'wsd'", 'TOTAL_STEPS': '19_250',
             'SCHEDULE_STEPS': '16_250'},
    'untied L22': {'N_LAYERS': '22', 'TIE_EMBEDDINGS': 'False'},
    'FF14': FF14,
    'FF14-2B': {**FF14, 'TOTAL_STEPS': '130_000',
                'BRANCH_CKPT_STEPS': '[21_125, 40_000, 59_500, 82_500, 84_500, 130_000]'},
    'FF14-4B': {**FF14, 'TOTAL_STEPS': '260_000', 'MAX_TRAIN_TOKENS': '4_000_000_000',
                'BRANCH_CKPT_STEPS': '[169_000, 260_000]'},
}
tags = {}
for arm, sets in ARMS.items():
    gb, _ = cell0(BASE, sets)
    gn, _ = cell0(NEW, sets)
    tags[arm] = gn['VARIANT_TAG']
    same = config_of(gb) == config_of(gn)
    check(f'{arm}: tag and every Cell 0 value as BASE', gb['VARIANT_TAG'] == gn['VARIANT_TAG'] and same
          and gn['VARIABLE_STEP_COUNTS'] is None, repr(gn['VARIANT_TAG']))
gn, out = cell0(NEW, {**FF14, 'VARIABLE_STEP_COUNTS': '(8, 12, 16)'})
check('FF14-VS: the tag is FF14\'s plus _vs8-12-16', gn['VARIANT_TAG'] == tags['FF14'] + '_vs8-12-16', repr(gn['VARIANT_TAG']))
gn, _ = cell0(NEW, {'VARIABLE_STEP_COUNTS': '(2, 3, 4)'})
check('one-digit counts are not separated, as in the ladder', gn['VARIANT_TAG'] == '_vs234', repr(gn['VARIANT_TAG']))
for bad in ('(8,)', '(8, 8)', '(8, 12.5)', '(0, 8)'):
    try:
        cell0(NEW, {'VARIABLE_STEP_COUNTS': bad}); ok = False
    except ValueError:
        ok = True
    check(f'VARIABLE_STEP_COUNTS = {bad} is refused', ok)
with tempfile.TemporaryDirectory() as td:
    for f in ('ff14_2b', 'ff14_4b', 'ff14_vs', 'ff14_2b_vs'):
        r = subprocess.run([sys.executable, str(SCALEUP / 'run_notebook_cells.py'), str(SCALEUP / NB_NAME), '--settings',
                            str(SCALEUP / 'run_settings' / f'{f}.py'), '--dry-run', '--log', f'{td}/{f}.txt'],
                           capture_output=True, text=True)
        _, expect = load_settings(SCALEUP / 'run_settings' / f'{f}.py')
        check(f'runner dry run, run_settings/{f}.py', r.returncode == 0 and 'tag matches EXPECT_VARIANT_TAG' in r.stdout,
              repr(expect))


# ───────────────────────────── 2. model ─────────────────────────────
print('\n== 2. model: FF14 at full size, seed 0')


def model_ns(cells):
    g = {'math': math, 'torch': torch, 'nn': nn, 'F': F, 'np': np}
    quiet_exec(cells['3'][1], g, 'Cell 3')
    return g


def build(cells, seed=0, **kw):
    cfg = dict(vocab_size=50257, d=384, n_layers=8, n_heads=6, d_ff=5376, max_len=512, dropout=0.0, tie_embeddings=False)
    cfg.update(kw)
    torch.manual_seed(seed)
    return model_ns(cells)['GPT2'](**cfg)


def loss_and_grads(m, fwd):
    m.zero_grad(set_to_none=True)
    loss = fwd(m)
    loss.backward()
    return loss.detach().clone(), {n: p.grad.detach().clone() for n, p in m.named_parameters()}


def same_grads(a, b):
    return a[0].equal(b[0]) and a[1].keys() == b[1].keys() and all(a[1][k].equal(b[1][k]) for k in a[1])


mb, mn = build(BASE), build(NEW)
sb, sn = mb.state_dict(), mn.state_dict()
check('the starting weights are BASE\'s (same keys, every tensor equal)',
      sb.keys() == sn.keys() and all(sb[k].equal(sn[k]) for k in sb),
      f'{sum(p.numel() for p in mn.parameters()):,} parameters')
_r = np.random.default_rng(7)
X = torch.from_numpy(_r.integers(0, 50257, size=(2, 64)))
Y = torch.from_numpy(_r.integers(0, 50257, size=(2, 64)))
ref = loss_and_grads(mb, lambda m: m(X, Y)[1])
check('switch off (n_steps None): loss and every gradient equal BASE\'s, bit for bit',
      same_grads(ref, loss_and_grads(mn, lambda m: m(X, Y)[1])), f'loss {float(ref[0]):.6f}')
check('n_steps = 8: loss and every gradient equal BASE\'s, bit for bit',
      same_grads(ref, loss_and_grads(mn, lambda m: m(X, Y, n_steps=8)[1])))


def scaled_at_one(m):
    x = m.drop(m.tok_emb(X) + m.pos_emb(torch.arange(X.shape[1]).unsqueeze(0)))
    for b in m.blocks:
        x = b(x, 1.0)
    lo = m.lm_head(m.ln_f(x))
    return F.cross_entropy(lo.view(-1, lo.size(-1)), Y.view(-1))


check('the scaled step at length 1: loss and every gradient equal BASE\'s, bit for bit',
      same_grads(ref, loss_and_grads(mn, scaled_at_one)))
g12 = loss_and_grads(mn, lambda m: m(X, Y, n_steps=12)[1])
check('n_steps = 12 is another function (the check above is not vacuous)', not g12[0].equal(ref[0]),
      f'loss {float(g12[0]):.6f}')


# ───────────────────────────── 3. order ─────────────────────────────
print('\n== 3. the order of the blocks and the step length')
L = 8
mn.eval()
for p in mn.parameters():
    p.requires_grad_(False)


def trace(n):
    calls = []
    hooks = [b.register_forward_pre_hook(lambda mod, a, i=i: calls.append((i, a[1] if len(a) > 1 else None)))
             for i, b in enumerate(mn.blocks)]
    try:
        with torch.no_grad():
            lo = mn(X, n_steps=n)[0]
    finally:
        for h in hooks:
            h.remove()
    return calls, lo


def reader_walk(n):
    """The walk as debug/depth_smoothness.py writes it (piecewise): h + A(h) * e, then h + F(h) * e."""
    e = L / n
    with torch.no_grad():
        h = mn.tok_emb(X) + mn.pos_emb(torch.arange(X.shape[1]).unsqueeze(0))
        for i in range(n):
            b = mn.blocks[min(int(math.floor(i * L / n + 1e-9)), L - 1)]
            h = h + b.attn(b.ln1(h)) * e
            h = h + b.mlp(b.ln2(h)) * e
        return mn.lm_head(mn.ln_f(h))


calls, lo8 = trace(8)
check('N = 8: blocks 0..7 once each, through the unchanged call (no length passed)',
      calls == [(i, None) for i in range(8)])
check('N = None: the same', trace(None)[0] == [(i, None) for i in range(8)])
TIMES = {12: '4/3 2/3 4/3 2/3 4/3 2/3 4/3 2/3', 16: '1 1 1 1 1 1 1 1', 24: '1 1 1 1 1 1 1 1', 32: '1 1 1 1 1 1 1 1',
         10: '8/5 4/5 4/5 4/5 8/5 4/5 4/5 4/5', 20: '6/5 4/5 6/5 4/5 6/5 4/5 6/5 4/5'}
for n in (12, 16, 24, 32, 10, 20):
    calls, lo = trace(n)
    want = [min(int(Fraction(L * j, n)), L - 1) for j in range(n)]          # floor of the exact fraction
    order_ok = [c[0] for c in calls] == want and all(c[1] == L / n for c in calls)
    per = [sum(Fraction(L, n) for c in calls if c[0] == i) for i in range(L)]
    time_ok = ' '.join(str(t) for t in per) == TIMES[n] and sum(per) == L
    check(f'N = {n}: order {" ".join(str(c[0]) for c in calls)}', order_ok, f'length {L}/{n}')
    check(f'N = {n}: depth time per block {" ".join(str(t) for t in per)}, {L} in all', time_ok)
    check(f'N = {n}: logits equal the reader\'s walk, bit for bit', lo.equal(reader_walk(n)))
del mb, mn, sb, sn


# ───────────────────────────── 4. training ─────────────────────────────
print('\n== 4. the training loop (Cells 0, 3, 4, 5) on a small model and synthetic tokens')
SMALL = {'D_MODEL': '32', 'N_LAYERS': '8', 'N_HEADS': '2', 'D_FF': '64', 'MAX_LEN': '16', 'VOCAB_SIZE': '128',
         'TIE_EMBEDDINGS': 'False', 'LR': '1.2e-3', 'LR_SCHEDULE': "'wsd'", 'TOTAL_STEPS': '8', 'EVAL_INTERVAL': '2',
         'EVAL_ITERS': '2', 'LOG_INTERVAL': '1', 'CKPT_INTERVAL': '4', 'BATCH_SIZE_TARGET': '4',
         'BLOCK_SIZE_MATCHED': '16', 'BRANCH_CKPT_STEPS': '[4, 8]'}
_d = np.random.default_rng(11)
TRAIN_IDS = _d.integers(0, 128, size=40_000).astype(np.uint16)
VAL_IDS = _d.integers(0, 128, size=8_000).astype(np.uint16)
TMP = Path(tempfile.mkdtemp(prefix='ff14_vs_checks_'))


def run(cells, sets, name, seed_ckpt=None, spy=False):
    """Cells 0, 3, 4, 5 in one namespace, as the runner executes them. Returns the namespace and what was printed."""
    d = TMP / name
    (d / 'ckpts').mkdir(parents=True); (d / 'results').mkdir()
    if seed_ckpt is not None:
        shutil.copy(seed_ckpt, d / 'ckpts' / 'gpt2_baseline_latest.pt')
    g = {'__name__': '__main__'}
    out = quiet_exec(apply_settings(cells['0'][1], {k: f'{k} = {v}' for k, v in sets.items()}), g, 'Cell 0')
    quiet_exec('import os, sys, gc, shutil, subprocess, json, time, math\nfrom pathlib import Path\n'
               'import numpy as np\nimport torch\nimport torch.nn as nn\nimport torch.nn.functional as F\n', g, 'imports')
    g.update(DEVICE='cpu', IN_COLAB=False, COLAB_LAYOUT=False, CKPT_DIR=d / 'ckpts', RESULTS_DIR=d / 'results',
             DATA_DIR=d, train_ids=TRAIN_IDS, val_ids=VAL_IDS)
    # Cell 4 builds the model from PyTorch's global generator, which Cell 5 seeds only afterwards. In a fresh
    # process that generator starts from PyTorch's fixed default seed; here every run starts it from one state.
    torch.manual_seed(20261231)
    for lab in ('3', '4'):
        out += quiet_exec(cells[lab][1], g, f'Cell {lab}')
    if spy:                                  # record how the model is called during training and evaluation
        m, g['_spy'] = g['model'], []
        fwd = m.forward
        m.forward = lambda *a, **k: (g['_spy'].append((m.training, k.get('n_steps'))), fwd(*a, **k))[1]
    out += quiet_exec(cells['5'][1], g, 'Cell 5')
    return g, out


def log_of(g, drop=('elapsed_sec',)):
    rows = [json.loads(l) for l in (g['RESULTS_DIR'] / 'training_log.jsonl').read_text().splitlines()]
    return [{k: v for k, v in r.items() if k not in drop} for r in rows]


def tensors_equal(a, b):
    if isinstance(a, torch.Tensor):
        return isinstance(b, torch.Tensor) and a.equal(b)
    if isinstance(a, dict):
        return isinstance(b, dict) and a.keys() == b.keys() and all(tensors_equal(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)):
        return type(a) is type(b) and len(a) == len(b) and all(tensors_equal(x, y) for x, y in zip(a, b))
    return a == b


def ckpt_files(g):
    return {p.name: torch.load(p, map_location='cpu', weights_only=True) for p in sorted(g['CKPT_DIR'].glob('*.pt'))}


# (a) switch off: NEW against BASE
gb, _ = run(BASE, SMALL, 'base_off')
gn, _ = run(NEW, SMALL, 'new_off')
gn2, _ = run(NEW, SMALL, 'new_off_again')
check('(a) two runs of NEW are equal (the comparison is deterministic on this machine)',
      tensors_equal(gn['model'].state_dict(), gn2['model'].state_dict()))
check('(a) switch off: the training log is BASE\'s, record for record', log_of(gb) == log_of(gn),
      f'{len(log_of(gn))} records')
check('(a) switch off: the final weights and the AdamW state are BASE\'s',
      tensors_equal(gb['model'].state_dict(), gn['model'].state_dict())
      and tensors_equal(gb['optimizer'].state_dict(), gn['optimizer'].state_dict()))
cb, cn = ckpt_files(gb), ckpt_files(gn)
check('(a) switch off: the same checkpoint files with the same keys and contents',
      cb.keys() == cn.keys() and all(tensors_equal(cb[k], cn[k]) for k in cb), ' '.join(cb))
check('(a) switch off: no checkpoint carries a step-count state',
      not any('vs_rng_state' in c or 'variable_step_counts' in c.get('config', {}) for c in cn.values()))

# (b) switch on
VS = {**SMALL, 'VARIABLE_STEP_COUNTS': '(8, 12, 16)', 'VARIABLE_STEP_PROBE_EVERY': '4'}
gv, out_v = run(NEW, VS, 'new_vs', spy=True)
check('(b) switch on: the batch sampler ends in the fixed-step run\'s state (the same batches were drawn)',
      gv['train_rng'].bit_generator.state == gn['train_rng'].bit_generator.state)
cv = ckpt_files(gv)
check('(b) switch on: the sampler state in every full checkpoint is the fixed-step run\'s at that step',
      all(cv[k]['train_rng_state'] == cn[k]['train_rng_state'] for k in ('gpt2_baseline_step4_branch.pt',
                                                                         'gpt2_baseline_step8_branch.pt')))
want = [int(n) for n in np.random.default_rng(0 + 4_000_000).choice((8, 12, 16), size=8)]
_r = np.random.default_rng(0 + 4_000_000)
want_one = [int(_r.choice((8, 12, 16))) for _ in range(8)]
train_calls = [n for tr, n in gv['_spy'] if tr]
check('(b) switch on: the drawn counts are those of a generator seeded SEED + 4,000,000, one draw a step',
      train_calls == want_one, ' '.join(map(str, train_calls)))
logged = [int(next(iter(r['vs_steps_by_n']))) for r in log_of(gv) if 'vs_steps_by_n' in r]
check('(b) switch on: the log records the count of every step', logged == want_one
      and all(sum(r['vs_steps_by_n'].values()) == 1 for r in log_of(gv) if 'vs_steps_by_n' in r))
check('(b) switch on: more than one count was drawn in these 8 steps (the run did walk at other counts)',
      len(set(train_calls)) > 1)
eval_calls = [n for tr, n in gv['_spy'] if not tr]
n_probe = 2 * 12 * 5                       # two probes of 12 batches at 8, 12, 16, 24, 32
n_eval = 4 * 2 * 2                         # four evaluations, two contexts, EVAL_ITERS = 2
check('(b) switch on: every evaluation runs at 8 steps (no count passed)',
      eval_calls.count(None) == n_eval and len(eval_calls) == n_eval + n_probe,
      f'{eval_calls.count(None)} evaluation passes, {len(eval_calls) - eval_calls.count(None)} probe passes')
probes = [r for r in log_of(gv) if r.get('event') == 'vs_probe']
check('(b) switch on: the probe ran at steps 4 and 8 with 8, 12, 16, 24 and 32 steps',
      [r['step'] for r in probes] == [4, 8] and all(list(r['loss_by_n']) == ['8', '12', '16', '24', '32'] for r in probes)
      and all(r['pen_by_n']['8'] == 0 for r in probes), out_v[out_v.find('>>> VS probe step 8'):].splitlines()[0][:110])
_pr = np.random.default_rng(20260920)
_n = len(VAL_IDS) - 16 - 1
own = []
gv['model'].eval()
with torch.no_grad():
    for _ in range(12):
        st = _pr.integers(0, _n, size=4)
        xb = torch.from_numpy(np.stack([VAL_IDS[s:s + 16] for s in st]).astype(np.int64))
        yb = torch.from_numpy(np.stack([VAL_IDS[s + 1:s + 17] for s in st]).astype(np.int64))
        own.append(gv['model'](xb, yb)[1].item())
check('(b) switch on: the probe\'s loss at 8 steps is the model\'s own loss on the 12 batches of seed 20260920',
      round(float(np.mean(own)), 5) == probes[-1]['loss_by_n']['8'], f'{np.mean(own):.5f}')
check('(b) switch on: full checkpoints carry the step-count state and the counts',
      all('vs_rng_state' in cv[k] for k in ('gpt2_baseline_best.pt', 'gpt2_baseline_step4_branch.pt',
                                            'gpt2_baseline_step8_branch.pt'))
      and cv['gpt2_baseline_step8_branch.pt']['config']['variable_step_counts'] == [8, 12, 16]
      and cv['gpt2_baseline_step8_branch.pt']['vs_rng_state'] == gv['_vs_rng'].bit_generator.state)

# (c) resume at step 4 from the branch checkpoint
gr, out_r = run(NEW, VS, 'new_vs_resumed', seed_ckpt=gv['CKPT_DIR'] / 'gpt2_baseline_step4_branch.pt', spy=True)
check('(c) resumed at step 4: the step-count draw and the batch sampler are restored',
      'Resuming from step 4' in out_r and 'step-count draw restored' in out_r)
check('(c) resumed at step 4: the counts of steps 5 to 8 are those of the run without a break',
      [n for tr, n in gr['_spy'] if tr] == want_one[4:], ' '.join(str(n) for tr, n in gr['_spy'] if tr))
check('(c) resumed at step 4: the final weights and the AdamW state equal the run without a break',
      tensors_equal(gv['model'].state_dict(), gr['model'].state_dict())
      and tensors_equal(gv['optimizer'].state_dict(), gr['optimizer'].state_dict()))
shutil.rmtree(TMP, ignore_errors=True)


# ───────────────────────────── 5. probe against the stored reading ─────────────────────────────
if all(k in OPTS for k in ('ckpt', 'val', 'stored')):
    print('\n== 5. the notebook\'s walk on FF14\'s best checkpoint against the reading of 2026-12-01')
    ck = torch.load(OPTS['ckpt'], map_location='cpu', weights_only=True)
    c = ck['config']
    m = model_ns(NEW)['GPT2'](vocab_size=c['vocab_size'], d=c['d'], n_layers=c['n_layers'], n_heads=c['n_heads'],
                              d_ff=c['d_ff'], max_len=c['max_len'], dropout=0.0, tie_embeddings=c['tie_embeddings'])
    m.load_state_dict(ck['model_state_dict']); m.eval()
    val = np.load(OPTS['val'], allow_pickle=False)
    stored = json.loads(Path(OPTS['stored']).read_text())['gate3']['piecewise']
    _pr = np.random.default_rng(20260920)
    _n = len(val) - 512 - 1
    batches = []
    for _ in range(12):
        st = _pr.integers(0, _n, size=4)
        batches.append((torch.from_numpy(np.stack([val[s:s + 512] for s in st]).astype(np.int64)),
                        torch.from_numpy(np.stack([val[s + 1:s + 513] for s in st]).astype(np.int64))))
    loss = {}
    with torch.no_grad():
        for n in (8, 12, 16, 24, 32):
            loss[n] = float(np.mean([m(xb, yb, n_steps=n)[1].item() for xb, yb in batches]))
            print(f'      N = {n}: loss {loss[n]:.5f}  stored {stored[str(n)]:.5f}  ({time.time() - T0:.0f}s)', flush=True)
    check('the loss at 8 steps is the stored one', abs(loss[8] - stored['8']) < 1e-5, f'PPL {math.exp(loss[8]):.2f}')
    for n in (12, 16, 24, 32):
        pen, was = loss[n] - loss[8], stored[str(n)] - stored['8']
        check(f'the penalty at {n} steps is the stored one', abs(pen - was) < 1e-4, f'{pen:.4f} against {was:.4f}')
else:
    print('\n== 5. skipped (give ckpt=, val= and stored= to compare with the reading of 2026-12-01)')

print(f'\n{sum(RESULTS)} of {len(RESULTS)} checks pass  ({time.time() - T0:.0f}s)')
sys.exit(0 if all(RESULTS) else 1)
