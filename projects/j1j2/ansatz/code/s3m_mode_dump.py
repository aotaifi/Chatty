#!/usr/bin/env python3
"""s3m_mode_dump.py CODEDIR OUT.npz [--n 200] [--compare A.npz B.npz]
Regression check of the gfmc_b2.py edit (modes M0/MK, 2026-12-08): with CODEDIR first on sys.path, build modes P0, K (X1) and E1 of s3_lib.make_guide on B_0 = rb8_prod params_00100
(consts r8x8_poor/inputs/consts.json), rec=False, on n evenly spaced beta = 1 pool rows; dump amplitudes (values(): sign, logabs, EL) and every one-hop ratio psi(y_b)/psi(x)
(captured at finish) plus the walker rows (rate, d).  K and E1 on the one-swap and the two-swap path.  --compare: max |difference| of every array of two dumps (must be exactly 0)."""
import os, sys, argparse
import numpy as np
ap = argparse.ArgumentParser(); ap.add_argument('code', nargs='?'); ap.add_argument('out', nargs='?'); ap.add_argument('--n', type=int, default=200); ap.add_argument('--compare', nargs=2)
a = ap.parse_args()
if a.compare:
    A, B = np.load(a.compare[0]), np.load(a.compare[1]); assert sorted(A.files) == sorted(B.files), (A.files, B.files); worst = 0.0
    for k in sorted(A.files):
        x, y = A[k], B[k]; d = float(np.max(np.abs(x - y))) if x.shape == y.shape and x.size else (0.0 if x.shape == y.shape else float('inf')); worst = max(worst, d); print(f'{k:28s} shape {x.shape} max|diff| {d:.3e}')
    print(f'S3M_MODE_DUMP COMPARE {"IDENTICAL" if worst == 0.0 else "DIFFER"} worst {worst:.3e} arrays {len(A.files)}'); sys.exit(0 if worst == 0.0 else 1)
sys.path.insert(0, os.path.abspath(a.code)); os.environ['GFMC_M1_CODE'] = os.path.join(os.path.abspath(a.code), 'm1')
import jax; jax.config.update('jax_enable_x64', True)
import s3_lib as L3, s1_8x8_lib as S1L, gfmc_b2 as G2
assert os.path.dirname(os.path.abspath(G2.__file__)) == os.path.abspath(a.code), G2.__file__
R = '/project/theorie/a/A.Otaifi/runs/j1j2/r8x8_poor'; rows = np.load(f'{R}/pool/rows.npz'); ib = np.nonzero(rows['beta'] == 1.0)[0]
sel = ib[np.linspace(0, len(ib) - 1, a.n).astype(int)]; X = S1L.unpack_words(rows['words'][sel]).astype(np.int8); Xf = X.astype(np.float64)
base = L3.Base('/scratch/a/A.Otaifi/rbmpp8/rb8_prod/params_00100.npz', f'{R}/inputs/consts.json'); D = {}
for kind, ratios in (('P0', 'oneswap'), ('X1', 'oneswap'), ('X1', 'twoswap'), ('E1', 'oneswap'), ('E1', 'twoswap')):
    g, _ = L3.make_guide(kind, base, rec=False, ratios=ratios, audit=2, audit_tol=1e-11); f0 = g.finish
    def f(Xa, anti, wi, bi, rr, g=g, f0=f0): g._cap = (wi.copy(), bi.copy(), rr.copy()); return f0(Xa, anti, wi, bi, rr)
    g.finish = f; v = g.values(Xf); rate, d = g.rows(X); t = f'{kind}_{ratios}'
    D.update({f'{t}_sign': v['sign'], f'{t}_logabs': v['logabs'], f'{t}_EL': np.asarray(v['EL']), f'{t}_wi': g._cap[0], f'{t}_bi': g._cap[1], f'{t}_rr': g._cap[2], f'{t}_rate': rate, f'{t}_d': d})
    print(f'{t}: {len(g._cap[2])} ratios', flush=True)
np.savez(a.out, rows=sel, **D); print(f'S3M_MODE_DUMP DONE {a.out} code {G2.__file__}', flush=True)
