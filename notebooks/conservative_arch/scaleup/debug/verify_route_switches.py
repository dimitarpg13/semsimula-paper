"""Check of route_switches.py, the field and register-read switches and records of the probe scripts (2026-12-29),
on SR2-NP-NC-XF and SR2-NP-NC-RC built at fresh initialisation through the ladder notebook's Cells 0 to 5b (the
register read's gates opened to tanh(0.5) and its warmup done, since it starts shut).

  1. with nothing switched off, the patched model reproduces its own forward exactly
  2. the field off at every layer equals the model with the field's readout W_uq at zero; the read off at every
     layer equals the model with the read's gates at zero; off at one layer differs from both off and on
  3. the records reproduce what the model computed: the field's force from its recorded routing weights, the
     write's readout from its recorded scores, the read's force from its recorded weights; the field's weights and
     the register kernel are causal, and the kernel's rows sum to at most 1
  4. the switches restore the model: after an off pass, the model's forward is unchanged
  5. end to end: recall_pathway_probe.py and copy_test_pair_force.py on checkpoints of the two fresh models (in a
     scratch home folder, which the probes read through Path.home()), with their own checks on

Usage: python3 verify_route_switches.py OUT_DIR
"""
import os, subprocess, sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
import gradcheck_vphi_xi_paths as G
from verify_xinc_build import SR2NP, NOPHI, NC, build
from verify_nc_exchange_build import XF
from route_switches import Routes

OUT = Path(sys.argv[1]).resolve()
ARMS = {'SR2-NP-NC-XF': SR2NP + NOPHI + NC + XF, 'SR2-NP-NC-RC': SR2NP[1:] + NOPHI + NC}
VAL_LADDER = Path.home() / 'Downloads/semsimula_fock_gamma_sweep_aniso_gaussian_fockreg_d384/data/openwebtext_val_2M.npy'
VAL_COPY = Path.home() / 'Downloads/semsimula_splm_openwebtext/data/openwebtext_val_2M.npy'


def fwd(m, x):
    with torch.enable_grad():
        return m(x)[0].detach()


if __name__ == '__main__':
    torch.set_num_threads(8)
    val = np.load(G.VAL)
    rng = np.random.default_rng(20261229)
    starts = rng.integers(0, len(val) - 513, size=2)
    x = torch.from_numpy(np.stack([val[s:s + 512] for s in starts]).astype(np.int64))
    lines, ok = [], True
    fake = OUT / 'home'
    for name, repl in ARMS.items():
        m, tag, _ = build(repl)
        m.eval(); m.cfg.use_layer_checkpoint = False
        if name.endswith('-RC'):
            with torch.no_grad():
                m.reverse_channel_scale.fill_(0.5)
                m.reverse_warmup_step.fill_(10 * m.cfg.reverse_channel_warmup_steps)
        R = Routes(m)
        route = 'field' if R.field is not None else 'read'
        assert (R.field is None) != (R.read is None), name
        block = [f'== {name} ({route})', f'   tag {tag}']
        # 1. nothing off
        lg = fwd(m, x)
        with R.unpatched():
            lg_own = fwd(m, x)
        d1 = float((lg - lg_own).abs().max())
        block.append(f'   1. patched, nothing off, against the model\'s own forward: max |d logit| {d1:.2e}')
        # 2. off at every layer against the route's own zero
        R.set(off={route}); lg_off = fwd(m, x); R.set()
        with R.unpatched(), torch.no_grad():
            p = R.field.W_uq.weight if route == 'field' else m.reverse_channel_scale
            keep = p.detach().clone(); p.zero_()
            lg_zero = fwd(m, x)
            p.copy_(keep)
        d2 = float((lg_off - lg_zero).abs().max())
        per = {}
        for L in range(m.cfg.L):
            R.set(off={route}, layer=L); per[L] = fwd(m, x); R.set()
        dl = {L: (float((v - lg).abs().max()), float((v - lg_off).abs().max())) for L, v in per.items()}
        block.append(f'   2. {route} off at every layer against its own zero ({"W_uq = 0" if route == "field" else "gates s = 0"}): '
                     f'max |d logit| {d2:.2e}; on against off: {float((lg - lg_off).abs().max()):.3e}')
        block += [f'      off at layer {L} only: against on {a:.3e}, against off everywhere {b:.3e}' for L, (a, b) in dl.items()]
        # 3. the records
        R.set(record={}); lg_rec = fwd(m, x)
        chk = R.check_records()
        rec_keys = sorted((L, sorted(r)) for L, r in R.record.items())
        kern = {}
        if route == 'read':
            for L in range(m.cfg.L):
                A = R.register_kernel(L)
                kern[L] = (float(A.sum(-1).mean()), float(A.sum(-1).max()))
        R.set()
        block.append(f'   3. records, per layer: {rec_keys}')
        block += [f'      {k}: max |d| {v:.2e}' for k, v in chk.items()]
        block += [f'      register kernel, layer {L}: row sum mean {a:.4f}, max {b:.4f}' for L, (a, b) in kern.items()]
        # 4. restored
        d4 = float((fwd(m, x) - lg).abs().max())
        block.append(f'   4. after the off and record passes, the forward against the first: max |d logit| {d4:.2e}; '
                     f'record pass against the first: {float((lg_rec - lg).abs().max()):.2e}')
        good = (d1 == 0 and d2 < 1e-6 and float((lg - lg_off).abs().max()) > 0 and d4 == 0
                and all(a > 0 and b > 0 for a, b in dl.values())
                and all(v < 2e-5 for k, v in chk.items() if 'above 1' not in k and 'on s >= t' not in k and 'j > i' not in k)
                and all(v == 0 for k, v in chk.items() if 'on s >= t' in k or 'j > i' in k)
                and all(v < 1e-5 for k, v in chk.items() if 'above 1' in k))
        block.append(f'   {"PASS" if good else "FAIL"}')
        ok &= good
        lines += block
        print('\n'.join(block), flush=True)
        # 5. a checkpoint for the end-to-end run
        folder = f'semsimula_fock_cfc_baoab_owt_{tag}'
        ck = fake / 'Downloads' / folder / 'checkpoints'
        ck.mkdir(parents=True, exist_ok=True)
        torch.save({'model_state_dict': m.state_dict()}, ck / f'fock_cfc_owt_{tag}_best.pt')
        del m, R
    # the data files the probes read through Path.home()
    for v in (VAL_LADDER, VAL_COPY):
        dst = fake / v.relative_to(Path.home())
        dst.parent.mkdir(parents=True, exist_ok=True)
        if not dst.exists():
            dst.symlink_to(v)
    runner = OUT / 'run_with_home.py'
    runner.write_text('import pathlib, runpy, sys\n'
                      'FAKE = pathlib.Path(sys.argv[1])\n'
                      'pathlib.Path.home = classmethod(lambda cls: FAKE)\n'
                      'script = sys.argv[2]; sys.argv = [script] + sys.argv[3:]\n'
                      'sys.path.insert(0, str(pathlib.Path(script).parent))\n'
                      "runpy.run_path(script, run_name='__main__')\n")
    dbg = Path(__file__).resolve().parent
    for name in ARMS:
        tag = next(l.split('tag ', 1)[1] for l in lines if l.startswith('   tag ') and lines[lines.index(l) - 1].startswith(f'== {name}'))
        folder = f'semsimula_fock_cfc_baoab_owt_{tag}'
        stem = name.lower().replace('-', '_')
        for script, args in (('recall_pathway_probe.py', [str(OUT), folder, 'windows=4', 'threads=8', f'val={fake / VAL_LADDER.relative_to(Path.home())}',
                                                         f'name={stem}_fresh', 'check=1']),
                             ('copy_test_pair_force.py', [str(OUT), folder, 'copies=4', 'threads=8', f'val={fake / VAL_COPY.relative_to(Path.home())}',
                                                          f'name={stem}_fresh'])):
            r = subprocess.run([sys.executable, '-I', str(runner), str(fake), str(dbg / script)] + args,
                               capture_output=True, text=True, cwd=str(dbg.parent))
            tail = (r.stdout + r.stderr).strip().splitlines()[-40:]
            lines += ['', f'== 5. {script} on fresh {name}: exit {r.returncode}'] + ['   ' + t for t in tail]
            print('\n'.join(lines[-len(tail) - 1:]), flush=True)
            ok &= r.returncode == 0
    lines += ['', 'ALL PASS' if ok else 'SOME CHECK FAILED']
    print(lines[-1])
    (OUT / 'verify_route_switches_output.txt').write_text('\n'.join(lines) + '\n')
