"""Is a SCAF relocation-probe alarm numerics? Rerun the LeakMonitor audit on a checkpoint in float32 and float64
(2026-12-07).

The target-relocation probe compares the logit at position t read from the full sequence (standard) with the logit
read from the truncated input x_0..x_t (honest): tau = NLL_honest - NLL_standard, passed = |tau| <= 1e-3. A causal
model gives tau = 0 up to float error, because truncation changes the sequence-length dimension of every matmul
(tiling, reduction order) but no future token can reach position t. A float64 rerun separates the two: float error
shrinks by about nine orders of magnitude (machine epsilon 1.2e-7 -> 2.2e-16), a dependence of position t on the
future (or on the length) does not shrink at all.

This script rebuilds the arm from its run tag with the ladder harness (code_arm.build, the notebook's own cells,
OpenWebText validation tokens), then runs scaf.LeakMonitor exactly as Cell 6 arms it (tokens = val_ids,
seq_len = BLOCK_SIZE, micro_batch = 2, the library defaults otherwise: n_seqs 4, n_targets 16, seed 0, threshold
1e-3), once, on the CPU, in the dtype given. Besides the monitor's record it keeps, for each target position and
sequence, the standard and honest NLL and the largest absolute difference between the two logit rows.

Usage:
    python scaf_relocation_dtype.py OUT CKPT FOLDER float32|float64 [threads=6]
OUT: a results folder; CKPT: the checkpoint (.pt); FOLDER: the run's Drive folder name
(semsimula_fock_cfc_baoab_owt_<tag>), which fixes the build. The checkpoint is linked into ~/Downloads/FOLDER/
checkpoints/ for the harness, which loads checkpoints from there.
"""

import json
import resource
import sys
import time
from pathlib import Path

import numpy as np
import torch

DBG = Path(__file__).resolve().parent
sys.path.insert(0, str(DBG))
SCAF_SRC = Path.home() / 'git' / 'ml' / 'semsimula-scaf' / 'src'
sys.path.insert(0, str(SCAF_SRC))


def rss_gb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9      # macOS: bytes


def main():
    out, ckpt, folder, dtype_name = Path(sys.argv[1]), Path(sys.argv[2]).expanduser().resolve(), sys.argv[3], sys.argv[4]
    threads = next((int(a[8:]) for a in sys.argv[5:] if a.startswith('threads=')), 6)
    dtype = {'float32': None, 'float64': torch.float64}[dtype_name]   # None = leave the model as loaded (float32)
    torch.set_num_threads(threads)
    out.mkdir(parents=True, exist_ok=True)

    ck_dir = Path.home() / 'Downloads' / folder / 'checkpoints'
    ck_dir.mkdir(parents=True, exist_ok=True)
    link = ck_dir / ckpt.name
    if not link.exists():
        link.symlink_to(ckpt)
    sys.argv = [sys.argv[0], str(out / 'harness')]
    import code_arm
    model, g, _ = code_arm.build(folder, out, ckpt.name, code_val=False)
    model.to('cpu')
    model.cfg.use_layer_checkpoint = False
    print(f'model: L={model.cfg.L} d={model.cfg.d}  param dtype {next(model.parameters()).dtype}  '
          f'BLOCK_SIZE {g["BLOCK_SIZE"]}  val tokens {len(g["val_ids"]):,}  threads {threads}', flush=True)

    import scaf
    from scaf.probes.target_relocation import TargetRelocationProbe as TRP

    rows = []                                     # (logit row, nll), in the probe's call order: std, honest, std, ...
    orig = TRP._nll_at

    def recording_nll_at(self, logits_t, targets):
        nll = orig(self, logits_t, targets)
        rows.append((logits_t.detach().to(torch.float64).cpu(), nll.detach().to(torch.float64).cpu()))
        return nll

    TRP._nll_at = recording_nll_at

    mon = scaf.LeakMonitor(model, tokens=torch.from_numpy(np.asarray(g['val_ids'], dtype=np.int64)),
                           interval=5_000, seq_len=g['BLOCK_SIZE'], micro_batch=2, dtype=dtype, device='cpu',
                           jsonl_path=out / f'scaf_leak_monitor_{dtype_name}.jsonl')
    t0 = time.time()
    rec = mon.run(step=int(''.join(c for c in ckpt.stem.split('_step')[-1] if c.isdigit()) or 0))
    print(f'record ({time.time() - t0:.0f}s, max RSS {rss_gb():.2f} GB): {json.dumps(rec)}', flush=True)

    assert len(rows) % 2 == 0 and rows, len(rows)
    std, hon = rows[0::2], rows[1::2]
    per = []
    for k, ((ls, ns), (lh, nh)) in enumerate(zip(std, hon)):
        dlog = (lh - ls).abs().amax(dim=-1)                       # per sequence: max |logit_honest - logit_std|
        for b in range(ns.shape[0]):
            per.append({'pos_idx': k, 'seq': b, 'nll_std': float(ns[b]), 'nll_honest': float(nh[b]),
                        'gap': float(nh[b] - ns[b]), 'max_abs_logit_diff': float(dlog[b]),
                        'max_abs_logit': float(ls[b].abs().max())})
    gaps = np.array([p['gap'] for p in per])
    dl = np.array([p['max_abs_logit_diff'] for p in per])
    summary = {'dtype': dtype_name, 'ckpt': ckpt.name, 'tau_leak': rec.get('tau_leak'), 'verdict': rec.get('verdict'),
               'n_rows': len(per), 'tau_from_rows': float(gaps.mean()), 'gap_abs_max': float(np.abs(gaps).max()),
               'gap_sd': float(gaps.std(ddof=1)), 'logit_diff_max': float(dl.max()), 'logit_diff_median': float(np.median(dl)),
               'linf': rec.get('linf'), 'max_cos_dev': rec.get('max_cos_dev'),
               'basin_crossing_rate': rec.get('basin_crossing_rate'), 'determinism_floor': rec.get('determinism_floor'),
               'positive_control': rec.get('positive_control'), 'max_rss_gb': round(rss_gb(), 2)}
    (out / f'relocation_rows_{dtype_name}.json').write_text(json.dumps(per, indent=1))
    (out / f'relocation_summary_{dtype_name}.json').write_text(json.dumps(summary, indent=1))
    print(f'CHECK  tau from the recorded rows {summary["tau_from_rows"]:+.3e}  vs  monitor tau {rec.get("tau_leak"):+.3e}',
          flush=True)
    print(f'RESULT {dtype_name}: tau {rec.get("tau_leak"):+.3e}  verdict {rec.get("verdict")}  |gap| max '
          f'{summary["gap_abs_max"]:.3e}  gap sd {summary["gap_sd"]:.3e}  max |logit diff| {summary["logit_diff_max"]:.3e} '
          f'(median {summary["logit_diff_median"]:.3e})', flush=True)
    print('ALLDONE', flush=True)


if __name__ == '__main__':
    main()
