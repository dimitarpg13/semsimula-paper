"""Rebuild one session of the ladder notebook's Cell 6 printed output from training_log.jsonl (2026-12-07).

When the local copy of a session's cell output is lost (a crash of the machine holding the browser tab, a Colab
tab that was closed), the run's training_log.jsonl on Drive still holds most of what Cell 6 printed. This script
writes the session's lines again in Cell 6's own formats (colab_fock_cfc_baoab_lowrank_depth_ladder_openwebtext_
d384.ipynb at f04c142):

  exact      step lines (except the top[group] field), [resonance], >>> EVAL (except its elapsed time),
             checkpoint / snapshot lines, [causal probe], the trained-leak-probe summary and HONEST vs STANDARD table,
             [scaf] lines when --scaf gives scaf_leak_monitor.jsonl, the resume header (except the CUDA line)
  estimated  the elapsed time of each >>> EVAL line, printed as (~Ns): elapsed at that step + the session's median
             eval cost (the extra time of an eval window over the window before it)
  not in the jsonl, so marked with '?' or a '(not in training_log.jsonl ...)' line:
             top[group]=value (the per-group gradient norms), the [evaluate] memory lines, the probe's [T0] line and
             within-window NLL profile, the CUDA free-memory line, the autosave step (give --autosave-step), the step
             of a skipped non-finite step (give --spike-step; the number is in the _step<N>_spikebatch.pt name)

The checkpoint lines follow the arm's Cell 0 / Cell 1 settings (periodic every --ckpt-interval, --branch-steps,
--snapshot-steps); they are inferred from the configuration, so compare them with the Drive checkpoint folder.

Usage (the 2B trunk, session 3):
    python rebuild_cell6_log.py ~/Downloads/training_log.jsonl ~/Downloads/L8_SR2-NP_2B_OWT_130Ksteps_output.txt \\
        --resume-step 56344 --out session3.txt [--scaf scaf_leak_monitor.jsonl] [--autosave-step N] [--spike-step N]
    python rebuild_cell6_log.py ... --resume-step 34886 --check   # rebuild session 2 and compare with the real lines
"""

import argparse
import json
import math
import re
import statistics
import sys

TOTAL_STEPS = 130_000
LOG_INTERVAL = 50
EVAL_INTERVAL = 500
CAUSAL_PROBE_INTERVAL = 10_000
TRAINED_LEAK_PROBE_INTERVAL = 10_000
SCAF_MONITOR_INTERVAL = 5_000
GRAD_ACCUM = 2
MANUAL_PPL = math.exp(4.6)          # save_manual_checkpoint's val_loss placeholder
RELOCATION_THRESHOLD = 1e-3         # scaf.LeakMonitor's default; Cell 6 does not change it


def load_sessions(path):
    """Split the jsonl into sessions: a new session starts where the training step goes backwards."""
    recs = [json.loads(line) for line in open(path) if line.strip()]
    starts, last = [0], -1
    for i, r in enumerate(recs):
        if 'train_loss' in r:
            if r['step'] <= last:
                starts.append(i)
            last = r['step']
    starts.append(len(recs))
    return [recs[a:b] for a, b in zip(starts, starts[1:])]


def pick_session(sessions, resume_step):
    first = (resume_step // LOG_INTERVAL + 1) * LOG_INTERVAL
    for k, s in enumerate(sessions):
        tr = [r for r in s if 'train_loss' in r]
        if tr and tr[0]['step'] == first:
            return k
    sys.exit(f'no session starts at step {first:,} (resume {resume_step:,})')


def template_parts(txt_lines):
    """Checkpoint folder and prefix, the last resume header, and the last trained-leak-probe block of the real output."""
    m = next(re.search(r'Checkpoint saved: (\S+)/(\S+?)_step\d+', ln) for ln in txt_lines if 'Checkpoint saved: ' in ln)
    ckpt_dir, prefix = m.group(1), m.group(2)
    i_res = max(i for i, ln in enumerate(txt_lines) if ln.startswith('Resuming from checkpoint at step'))
    i0 = max(i for i in range(i_res) if txt_lines[i].startswith('[no-decay-1d]'))
    i1 = next(i for i in range(i_res, len(txt_lines)) if txt_lines[i].startswith('[scaf]   records ->'))
    header = txt_lines[i0:i1 + 1]
    j0 = max(i for i, ln in enumerate(txt_lines) if re.match(r'\[trained leak probe\] step [\d,]+ -- running', ln))
    j1 = next(i for i in range(j0, len(txt_lines)) if re.match(r'\[trained leak probe\] step [\d,]+  honest_PPL', txt_lines[i]))
    probe = txt_lines[j0 - 2:j1 + 1]          # the blank line and the ==== rule before it
    return ckpt_dir, prefix, header, probe


def step_line(r):
    ntp, vreg, freg = r['train_loss'], r['v_reg'], r['fock_reg']
    rep = f"rep={r['reg_repulsion']:.4f}  "
    if 'series_tail' in r and r['series_tail'] is not None:
        rep += f"r3tail={r['series_tail']:.1e}  "
    top = 'top[?]=?  '
    if r.get('dc_ratio') is not None:
        top += f"dc_ratio={r['dc_ratio']:.2f}  "
    if r.get('b_proj_sigma_max') is not None:
        top += f"bproj_sig={r['b_proj_sigma_max']:.2f}  "
    if r.get('logit_scale_max_val') is not None:
        top += f"sig_max={r['logit_scale_max_val']:.3f}@r{r['logit_scale_argmax']}  "
    elif r.get('tau_min') is not None:
        top += f"tau_min={r['tau_min']:.3f}@r{r['tau_argmin']}  "
    alpha = ','.join(f'{a:.3f}' for a in r['xi_alphas'])
    remaining = (TOTAL_STEPS - r['step']) * r['sec_per_step']
    skipped = f"skipped={r['n_skipped']}  " if r['n_skipped'] else ''
    return (f"step {r['step']:7d}/{TOTAL_STEPS}  ntp={ntp:.4f}  v_reg={vreg:.4f}  fock_reg={freg:.4f}  "
            f"lr={r['lr']:.2e}  grad={r['grad_norm']:.2f}  {skipped}{rep}{top}"
            f"gamma={r['gamma']:.3f}  alpha=[{alpha}]  "
            f"mem_alloc={r['mem_alloc_gb']:.1f}GB  mem_resv={r['mem_reserved_gb']:.1f}GB  "
            f"mem_peak={r['mem_peak_gb']:.1f}GB  {r['elapsed_sec']:.0f}s  (~{remaining / 3600:.1f}h remaining)")


def probe_block(template, rec):
    """The trained-leak-probe output with this step's numbers; lines the jsonl cannot give are marked."""
    s = rec['step']
    out = []
    in_profile = False
    for ln in template:
        if re.match(r'\[trained leak probe\] step [\d,]+ -- running', ln):
            out.append(f'[trained leak probe] step {s:,} -- running on live model')
        elif ln.startswith('  [T0] determinism'):
            out.append('  [T0] determinism (same input twice): max|dlogit| = ?  (not in training_log.jsonl)')
        elif re.match(r'  pair \d+: max\|dlogit\|\(past\)', ln):
            if rec['probe_max_dlogit_past'] == 0.0:   # every past logit identical, so every pair's dNLL is exactly 0
                out.append(re.sub(r'= \S+   mean dNLL\(past targets\) = \S+ nats',
                                  '= 0.000e+00   mean dNLL(past targets) = +0.0000 nats', ln))
            else:
                out.append(ln.split(':')[0] + ': ?  (per-pair values not in training_log.jsonl)')
        elif ln.startswith('  trained-scale leak:'):
            out.append(re.sub(r'= \S+   \(init', f"= {rec['probe_max_dlogit_past']:.3e}   (init", ln))
        elif ln.startswith('  predictive value:'):
            out.append(re.sub(r'= \S+ nats/token', f"= {rec['probe_mean_dnll_past_nats']:+.4f} nats/token", ln))
        elif ln.startswith('[honest-ppl] targets'):
            out.append(f"[honest-ppl] targets {rec['honest_k']}/{rec['honest_k']}")
        elif ln.startswith('  A mid-window'):
            a = rec['ppl_mid_window_standard']
            out.append(re.sub(r'NLL \S+  PPL +\S+', f'NLL {math.log(a):.4f}  PPL {a:8.2f}', ln))
        elif ln.startswith('  B last-pos'):
            b = rec['ppl_last_pos_leak_free']
            out.append(re.sub(r'NLL \S+  PPL +\S+', f'NLL {math.log(b):.4f}  PPL {b:8.2f}', ln))
        elif ln.startswith('  paired diff (B - A)'):
            out.append(f"  paired diff (B - A) = {rec['paired_diff_nats']:+.4f} +/- {rec['paired_diff_se']:.4f} nats")
        elif ln.startswith('  within-window NLL profile'):
            out.append(f"  within-window NLL profile ({rec['honest_k']} windows; position -> mean NLL):")
            out.append('    (not in training_log.jsonl)')
            in_profile = True
        elif in_profile and ln.startswith('    pos '):
            continue
        elif re.match(r'\[trained leak probe\] step [\d,]+  honest_PPL', ln):
            status = 'CLEAN' if rec['paired_diff_nats'] < 0.1 else 'LEAK DETECTED'
            out.append(f"[trained leak probe] step {s:,}  honest_PPL={rec['ppl_last_pos_leak_free']:.2f}  "
                       f"standard_PPL={rec['ppl_mid_window_standard']:.2f}  "
                       f"diff={rec['paired_diff_nats']:+.4f} nats  [{status}]")
        else:
            in_profile = in_profile and not ln.startswith('  (causal: decreasing')
            out.append(ln)
    return out


def scaf_lines(s, scaf):
    rec = scaf.get(s) if scaf is not None else None
    if rec is None:
        return [f'[scaf] step {s:,}  (not in training_log.jsonl: the audit is in results/scaf_leak_monitor.jsonl on Drive)']
    if rec.get('verdict') == 'ERROR':
        return [f"[scaf] step {s:,}  verdict=ERROR  {rec.get('error')}  (a FAILED audit, not a clean one)"]
    a, b = rec.get('max_cos_dev'), rec.get('basin_crossing_rate')
    out = [f"[scaf] step {s:,}  verdict={rec.get('verdict')}  future_perturbation={rec.get('linf')}  "
           f"honest_PPL={rec.get('ppl_honest', float('nan')):.2f}  "
           f"standard_PPL={rec.get('ppl_standard', float('nan')):.2f}  "
           f"leak_tax={rec.get('tau_leak', float('nan')):+.2e} nats  "
           f"controls_ok={rec.get('controls_ok')}  ({rec.get('elapsed_s')}s)",
           f"[scaf]   geometry: tierA_max_dcos={a if a is not None else 'absent'}  "
           f"tierB_crossing_rate={b if b is not None else 'absent'}  "
           f"latent_leak={rec.get('latent_leak', 'absent')}"]
    if rec.get('verdict') != 'CLEAN':
        # the scorecard Cell 6 prints for a non-CLEAN audit is not in the jsonl; name the probe(s) the record shows failing
        why = []
        if rec.get('linf') is not None and rec.get('linf_threshold') is not None and rec['linf'] > rec['linf_threshold']:
            why.append(f"future_perturbation linf={rec['linf']} > {rec['linf_threshold']}")
        if rec.get('tau_leak') is not None and abs(rec['tau_leak']) > RELOCATION_THRESHOLD:
            why.append(f"target_relocation |tau_leak|={abs(rec['tau_leak']):.2e} > {RELOCATION_THRESHOLD:g} nats (two-sided)")
        if rec.get('latent_leak'):
            why.append('latent_leak=True')
        out.append(f"[scaf]   (verdict {rec.get('verdict')}: the scorecard printed here is not in the jsonl; "
                   f"from the record: {'; '.join(why) or 'no failing reading found'})")
    return out


def eval_cost(groups):
    """Median extra seconds of an eval window over the window before it, at evals with no checkpoint or probe."""
    el = {s: g['train']['elapsed_sec'] for s, g in groups.items()}
    extra = [el[s + LOG_INTERVAL] - 2 * el[s] + el[s - LOG_INTERVAL]
             for s, g in groups.items()
             if 'eval' in g and s + LOG_INTERVAL in el and s - LOG_INTERVAL in el
             and g['eval']['val_ppl'] != g['eval']['best_ppl'] and s % 2500]
    return statistics.median(extra) if extra else 0.0


def rebuild(session, prev_sessions, args, ckpt_dir, prefix, header, probe_tpl):
    groups = {}
    for r in session:
        if 'train_loss' in r:
            groups[r['step']] = {'train': r}
        elif 'event' in r and r['event'] == 'resonance_check':
            groups[r['step']]['res'] = r
        elif 'val_ppl' in r:
            groups[r['step']]['eval'] = r
        elif 'causal_probe_passed' in r:
            groups[r['step']]['causal'] = r
        elif 'honest_k' in r:
            groups[r['step']]['leak'] = r
        else:
            groups[r['step']].setdefault('other', []).append(r)
    e_cost = eval_cost(groups)
    scaf = None
    if args.scaf:
        scaf = {}
        for line in open(args.scaf):
            if line.strip():
                rec = json.loads(line)
                if 'step' in rec:
                    scaf[int(rec['step'])] = rec
    ckpt_steps = set(range(args.ckpt_interval, TOTAL_STEPS + 1, args.ckpt_interval)) | set(args.branch_steps)
    running_best = None
    for s in prev_sessions:
        for r in s:
            if 'val_ppl' in r and r['step'] <= args.resume_step:
                running_best = r['best_ppl']
    out = []
    # resume header, from the real one of the session before, with this session's numbers
    for ln in header:
        if ln.startswith('  CUDA after optimiser:'):
            out.append('  CUDA after optimiser: ? GB free / ? GB  (not in training_log.jsonl)')
        elif ln.startswith('Resuming from checkpoint at step'):
            out.append(f'Resuming from checkpoint at step {args.resume_step:,}: '
                       f'{ckpt_dir}/{prefix}_step{args.resume_step}_manual.pt')
        elif ln.startswith('Restored running best PPL:'):
            out.append(f'Restored running best PPL: {running_best:.2f}')
        elif ln.startswith('CfC/BAOAB ['):
            out.append(re.sub(r'steps [\d,]+ ->', f'steps {args.resume_step + 1:,} ->', ln))
        elif 'first one starts at step' in ln:
            out.append(re.sub(r'first one starts at step [\d,]+\)', f'first one starts at step {args.resume_step:,})', ln))
        else:
            out.append(ln)
    prev_skipped = 0
    prev_step = args.resume_step
    for s in sorted(groups):
        g = groups[s]
        r = g['train']
        if args.autosave_step is not None and prev_step < args.autosave_step <= s:
            out += ['', f'[autosave] VM uptime past 23.5h -- saving a safety checkpoint at step {args.autosave_step} '
                        f'before Colab can tear this session down unannounced.',
                    f'  Checkpoint saved: {ckpt_dir}/{prefix}_step{args.autosave_step}_manual.pt  (PPL={MANUAL_PPL:.2f})']
        if r['n_skipped'] > prev_skipped:
            if args.spike_step is not None and prev_step < args.spike_step <= s:
                out.append(f'[spike-capture] saved pre-step (weights, {GRAD_ACCUM} microbatch(es), rng) -> '
                           f'{prefix}_step{args.spike_step}_spikebatch.pt')
            else:
                out.append(f'[spike-capture] (a non-finite step between {prev_step + 1:,} and {s:,}: n_skipped '
                           f'{prev_skipped} -> {r["n_skipped"]}; its step is in the _step<N>_spikebatch.pt name on Drive)')
            prev_skipped = r['n_skipped']
        prev_step = s
        out.append(step_line(r))
        if 'res' in g:
            q = g['res']
            out.append(f"[resonance] step {s:7d}  omega*dt p50={q['omega_dt_p50']:.3f}  "
                       f"max={q['omega_dt_max']:.3f}  over_wall={100 * q['omega_dt_frac_over_wall']:.3f}%")
        val_loss = None
        if 'eval' in g:
            e = g['eval']
            val_loss = e['val_loss']
            nxt = groups.get(s + LOG_INTERVAL)
            peak = f"; eval peak <= {nxt['train']['mem_peak_gb']:.2f}GB, the next step line's mem_peak" if nxt else ''
            out.append(f'    [evaluate] (iteration and memory lines not in training_log.jsonl{peak})')
            is_best = e['val_ppl'] == e['best_ppl']
            marker = '*** NEW BEST ***' if is_best else ''
            out.append(f">>> EVAL step {s:,}  val_loss={e['val_loss']:.4f}  val_ppl={e['val_ppl']:.2f}  "
                       f"best={e['best_ppl']:.2f}  {marker}  (~{r['elapsed_sec'] + e_cost:.0f}s)")
            if is_best:
                out.append(f'  Checkpoint saved: {ckpt_dir}/{prefix}_step{s}_best.pt  (PPL={math.exp(val_loss):.2f})')
                out.append(f'  Canonical best: {ckpt_dir}/{prefix}_best.pt')
        if s in ckpt_steps and val_loss is not None:
            out.append(f'  Checkpoint saved: {ckpt_dir}/{prefix}_step{s}.pt  (PPL={math.exp(val_loss):.2f})')
        if s in set(args.snapshot_steps) and val_loss is not None:
            out.append(f'  Snapshot saved: {prefix}_step{s}_snap.pt  (PPL={math.exp(val_loss):.2f}, weights only)')
        if 'causal' in g:
            c = g['causal']
            out += ['', f"[causal probe] step {s:,}  max|dlogit|={c['causal_probe_max_delta']:.3e}  "
                        f"[{'PASS' if c['causal_probe_passed'] else '*** FAIL ***'}]"]
            if not c['causal_probe_passed']:
                out.append('[causal probe] WARNING: nonzero future sensitivity detected!')
        if 'leak' in g:
            out += probe_block(probe_tpl, g['leak'])
        if s % SCAF_MONITOR_INTERVAL == 0:
            out += scaf_lines(s, scaf)
        for o in g.get('other', []):
            out.append(f'(record not rebuilt: {json.dumps(o)[:200]})')
    if args.autosave_step is None:
        out += ['', '[autosave] (step not in training_log.jsonl: give --autosave-step <N> from the '
                    '_step<N>_manual.pt checkpoint on Drive)']
    return out, e_cost


def check(rebuilt, txt_lines, resume_step):
    """Compare a rebuilt session with the real lines of that session; prints a field-level summary."""
    i_res = next(i for i, ln in enumerate(txt_lines) if ln.startswith(f'Resuming from checkpoint at step {resume_step:,}'))
    real = txt_lines[i_res:]
    def norm(ln):
        return re.sub(r'top\[[^\]]*\]=[\d.]+', 'top[?]=?', ln)
    kinds = {'step': r'^step +\d+/', 'resonance': r'^\[resonance\] step', 'eval': r'^>>> EVAL',
             'checkpoint': r'^  (Checkpoint|Snapshot) saved|^  Canonical best', 'causal': r'^\[causal probe\] step',
             'probe': r'^  (A mid|B last|paired diff|trained-scale|predictive)|^\[trained leak probe\] step [\d,]+  honest'}
    for k, pat in kinds.items():
        a = [norm(ln) for ln in real if re.search(pat, ln)]
        b = [ln for ln in rebuilt if re.search(pat, ln)]
        if k == 'eval':
            el_a = [int(re.search(r'\((\d+)s\)', ln).group(1)) for ln in a]
            el_b = [float(re.search(r'\(~(\d+)s\)', ln).group(1)) for ln in b]
            a = [re.sub(r'\(\d+s\)', '', ln) for ln in a]
            b = [re.sub(r'\(~\d+s\)', '', ln) for ln in b]
        n = min(len(a), len(b))
        same = sum(x == y for x, y in zip(a, b))
        print(f'{k:11s} real {len(a):4d}  rebuilt {len(b):4d}  identical {same}/{n}')
        for x, y in [(x, y) for x, y in zip(a, b) if x != y][:3]:
            print(f'    real   : {x[:260]}\n    rebuilt: {y[:260]}')
        if k == 'eval' and n:
            d = [abs(x - y) for x, y in zip(el_a, el_b)]
            print(f'    eval elapsed estimate: median |error| {statistics.median(d):.0f}s, max {max(d):.0f}s')


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('jsonl')
    ap.add_argument('template', help="the run's real output file (header, probe block and checkpoint path come from it)")
    ap.add_argument('--resume-step', type=int, required=True, help='the step the session resumed from (its _manual.pt)')
    ap.add_argument('--out')
    ap.add_argument('--scaf', help='scaf_leak_monitor.jsonl from the run folder on Drive')
    ap.add_argument('--autosave-step', type=int)
    ap.add_argument('--spike-step', type=int)
    ap.add_argument('--ckpt-interval', type=int, default=7_500)
    ap.add_argument('--branch-steps', type=lambda s: [int(x) for x in s.split(',') if x], default=[40_000, 59_500])
    ap.add_argument('--snapshot-steps', type=lambda s: [int(x) for x in s.split(',') if x],
                    default=[6_500, 16_500, 32_500, 48_500, 65_000, 84_500, 97_500, 113_500, 130_000])
    ap.add_argument('--check', action='store_true', help='compare the rebuilt session with its real lines in template')
    args = ap.parse_args()
    sessions = load_sessions(args.jsonl)
    k = pick_session(sessions, args.resume_step)
    txt = open(args.template).read().split('\n')
    ckpt_dir, prefix, header, probe_tpl = template_parts(txt)
    out, e_cost = rebuild(sessions[k], sessions[:k], args, ckpt_dir, prefix, header, probe_tpl)
    tr = [r for r in sessions[k] if 'train_loss' in r]
    print(f'session {k + 1} of {len(sessions)}: steps {tr[0]["step"]:,}..{tr[-1]["step"]:,}, '
          f'{len(tr)} step lines, median eval cost {e_cost:.0f}s', file=sys.stderr)
    if args.check:
        check(out, txt, args.resume_step)
    if args.out:
        with open(args.out, 'w') as f:
            f.write('\n'.join(out) + '\n')


if __name__ == '__main__':
    main()
