#!/usr/bin/env python3
"""ws8_sdgtest.py: known cases and cost of the seeded FN guide (ws8_chain_sd.rows_seed) on a GPU.  env WS_SD (term dir), WS_SNAP, params = $WS_SD/t00.npz, consts = $CONSTS, rows from $WALKERS (int8 (blocks, M, 64)).
(1) a = 0 reproduces the plain P0 guide (rate, d) to 1e-12; (2) a != 0: the guide's ratios psi(y_b)/psi(x) against the CPU value kernel (ws8sdlib) at x and y_b; (3) s/call of plain vs seeded guide at B rows."""
import os, sys, time, json
SNAP = os.environ['WS_SNAP']; sys.path.insert(0, os.path.join(SNAP, 'ansatz')); sys.path.insert(1, os.path.join(SNAP, 'm1'))
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np
import ws8_chain_sd as C
import s3_lib as L
d = os.environ['WS_SD']; W_ = int(os.environ.get('WCHUNK', '64')); B = int(os.environ.get('NROWS', '64'))
base = L.Base(os.path.join(d, 't00.npz'), os.environ['CONSTS']); X = np.load(os.environ['WALKERS'], mmap_mode='r')[100][:B].astype(np.int8)
kw = dict(wchunk=W_, ratios='twoswap', eval_path='dedup', tswc=32, audit=2, audit_tol=1e-11, rec=True)
g0, _ = C._mk('P0', base, **kw); gs, _ = L.make_guide('P0', base, **kw); a = np.array(gs.sd_a)
cap = {}
def wrap(g, key):
    f0 = g.finish
    def fin(X_, anti, wi, bi, rr): cap[key] = (wi.copy(), bi.copy(), np.array(rr)); return f0(X_, anti, wi, bi, rr)
    g.finish = fin
wrap(g0, 'p0'); wrap(gs, 'sd')
r0, d0 = g0.rows(X); rs, ds = gs.rows(X)
out = dict(B=B, k=len(a), max_abs_a=float(np.abs(a).max()))
# (2) CPU reference (ws8sdgref.py: X rows, a, ratios psi(y_b)/psi(x) from the numba value kernel, in np.nonzero(anti) order)
ref = np.load(os.path.join(d, 'ref.npz')); assert np.array_equal(ref['X'], X)
wi, bi, rr = cap['sd']; assert len(rr) == len(ref['cpu']); cpu = ref['cpu']
out['ratio_max_rel_err_vs_cpu'] = float(np.max(np.abs(rr - cpu) / np.maximum(np.abs(cpu), 1e-300))); out['n_ratios'] = int(len(rr))
# (1) a = 0
gs.sd_a = [0.0] * len(a); r00, d00 = gs.rows(X); out['a0_rate_max_abs_diff'] = float(np.max(np.abs(r00 - r0))); out['a0_d_max_abs_diff'] = float(np.max(np.abs(d00 - d0))); gs.sd_a = list(a)
# (3) timing
for nm, g in (('plain_P0', g0), ('seeded', gs)):
    g.rows(X); t = time.time()
    for _ in range(3): g.rows(X)
    out[f's_per_call_{nm}'] = (time.time() - t) / 3
out['ratio_seeded_over_plain'] = out['s_per_call_seeded'] / out['s_per_call_plain_P0']; print('SDG ' + json.dumps(out)); json.dump(out, open(os.environ.get('SDG_OUT', '/dev/stdout'), 'w'))
