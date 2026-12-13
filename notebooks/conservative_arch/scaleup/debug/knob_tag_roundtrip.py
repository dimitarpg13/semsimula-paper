"""Round trip of the depth-knob tag (2026-12-11; companion_notes/depth_ladder/The_Depth_Knob_Screen.md, section 4).

Cell 0 with each arm's settings gives a folder tag; copy_split.tag_repl reads the tag back into Cell 0's options; Cell 0
rebuilt from those must give the same tag and the same KNOB_* settings, so the CPU scripts rebuild an arm from its
folder name. Also checks that SR2-NP-L8-LN0's own tag is reproduced. No model is built; runs in seconds.

Usage, from debug/:  python3 knob_tag_roundtrip.py
"""
import contextlib, io, os, sys, tempfile, types
from pathlib import Path
D = Path(__file__).resolve().parent; sys.path.insert(0, str(D)); os.chdir(D)
TMP = tempfile.mkdtemp()
sys.argv = [sys.argv[0], TMP]                   # the harness modules take their output folder from argv
import verify_pm_switch as P
src = (D / 'copy_split.py').read_text()
argv = list(sys.argv); sys.argv = ['copy_split.py', TMP, 'none', 'threads=1']
CS = types.SimpleNamespace(**(lambda g: (exec(compile(src[:src.index("\nif MODE == 'nll':")], 'copy_split.py', 'exec'), g), g)[1])(
    {'__name__': 'copy_split', '__file__': str(D / 'copy_split.py')}))
sys.argv = argv
LN0 = ('semsimula_fock_cfc_baoab_owt_xi5long_topk16_dt32da16_mh4_aniso_dcvt5x8_vtjoint_cgqk_norc_nophi_xilive_sr2_ln0_ro'
       '_L8probe_ob_untied_wsd_e5c_plgate_rep0.05_fockreg0.005_g0.1_baoab_cfc_lowrank_lr0p0012_noattn')
def cell0(repl):
    c0 = P.G.cells['Cell 0:']
    for o, n in repl:
        assert c0.count(o) == 1, o
        c0 = c0.replace(o, n)
    g = {'__name__': '__main__'}
    with contextlib.redirect_stdout(io.StringIO()):
        exec(compile(P.G.strip(c0), 'Cell0', 'exec'), g)
    return g
base, tag0 = CS.tag_repl(LN0)
g0 = cell0(base)
assert g0['_variant_tag'] == tag0, (g0['_variant_tag'], tag0)
print('LN0 tag reproduced:', g0['_variant_tag'] == tag0)
K = ('KNOB_FINE_COUNTS          = None', 'KNOB_FINE_COUNTS          = (14,)'), ('KNOB_BRANCH_STEP          = None', 'KNOB_BRANCH_STEP          = 22_500')
R = ('KNOB_KL_RAMP_STEPS        = 0', 'KNOB_KL_RAMP_STEPS        = 1_000'),
E = ('KNOB_KINETIC_WEIGHT       = 0.0', 'KNOB_KINETIC_WEIGHT       = 0.03'),
V = ('KNOB_REENCODE_VELOCITY    = True', 'KNOB_REENCODE_VELOCITY    = False'),   # the faulty walk (2026-12-12), no 'vr'
E25 = ('KNOB_KINETIC_WEIGHT       = 0.0', 'KNOB_KINETIC_WEIGHT       = 0.025'),
ok = True
for name, extra in (('KB', K + R), ('KB-KE', K + R + E), ('KB-KE at 0.025', K + R + E25), ('KB, faulty walk', K + R + V),
                    ('KB at 21, no ramp', (('KNOB_FINE_COUNTS          = None', 'KNOB_FINE_COUNTS          = (21,)'),))):
    g = cell0(base + extra)
    tag = g['_variant_tag']
    repl, t2 = CS.tag_repl('semsimula_fock_cfc_baoab_owt_' + tag)
    g2 = cell0(repl)
    keys = ('KNOB_FINE_COUNTS', 'KNOB_COARSE_COUNTS', 'KNOB_COARSE_WEIGHT', 'KNOB_KL_WEIGHT', 'KNOB_KL_RAMP_STEPS', 'KNOB_KINETIC_WEIGHT',
            'KNOB_REENCODE_VELOCITY')
    same = g2['_variant_tag'] == tag and all(tuple(g2[k]) == tuple(g[k]) if isinstance(g[k], tuple) else g2[k] == g[k] for k in keys)
    ok &= same
    print(f'{name}: token {g["_KNOB_TAG"]}; parsed back to the same tag and settings: {same}')
print('round trip', 'PASS' if ok else 'FAIL')
if not ok:
    raise SystemExit(1)
