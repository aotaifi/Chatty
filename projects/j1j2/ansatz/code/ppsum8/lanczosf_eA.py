"""lanczosf_eA.py OUT.npz START END [--brute n]: per-row e_A for K's symmetric part PK on a random subset of the stored kA1 rows.
Rows: /scratch/.../check/kPK_64k.npz (rows into eval_K.npz, r = PK/K, ELK), taken in a fixed random order (seed 5); this call does order[START:END].
PK = (1/8) sum_p K(p x) = (1/8) * (the 1024-image projected state: rbmpp_lib proj 'full', K's own params), so
  a_full = exp(lP_full - lnK)/8   (must equal the stored r), e_A = eloc of the full-projection state, aeA = a_full * e_A = (H PK)/K.
Output npz: idx (positions in kPK_64k rows), rows, chain, r (stored), a (recomputed), eA (complex), aeA, ELK (stored), lnK_chk.
--brute n: also compare eloc_one against eloc_brute (all neighbours re-evaluated, full projection) on n rows (independent evaluation).
Used by lanczosf_ana.py.  (jax venv, CPU)"""
import os, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import jax; jax.config.update('jax_enable_x64', True)
import jax.numpy as jnp
import rbmpp_lib as RB
INP = '/project/theorie/a/A.Otaifi/runs/j1j2/pp8_pure/sign_r2/inputs'
KP = '/project/theorie/a/A.Otaifi/runs/j1j2/pp8_pure/stageA/inputs/K_params_final.npz'
CK = '/scratch/a/A.Otaifi/ppsum_8x8_fitK_data/check/kPK_64k.npz'
out = sys.argv[1]; s0 = int(sys.argv[2]); s1 = int(sys.argv[3])
nbrute = int(sys.argv[sys.argv.index('--brute') + 1]) if '--brute' in sys.argv else 0
T0 = time.time()
e = np.load(f'{INP}/eval_K.npz'); k = np.load(CK)
order = np.random.default_rng(5).permutation(len(k['rows'])); idx = np.sort(order[s0:s1]) if False else order[s0:s1]
rows = k['rows'][idx]
X = (((e['words'][rows].astype(np.uint64)[:, None] >> np.arange(64, dtype=np.uint64)[None]) & np.uint64(1)).astype(np.float64) * 2 - 1)
lat = RB.Lattice(8, 0.5, 'full'); fns = RB.make_fns(lat, use_rbm=True)
z = np.load(KP); p = {kk: jnp.asarray(z[kk]) for kk in ('f', 'bre', 'bim', 'Wre', 'Wim')}
el = jax.jit(jax.vmap(lambda s: fns['eloc'](p, s)))
B = 8
res = [el(jnp.asarray(X[a:a + B])) for a in range(0, len(X), B)]
E = np.concatenate([np.asarray(r_[0]) for r_ in res]); lP = np.concatenate([np.asarray(r_[1]) for r_ in res])
lnK = e['lnB_K'][rows]
a = np.exp(lP - lnK) / 8
np.savez(out, idx=idx, rows=rows, chain=e['chain'][rows], r=k['r'][idx], a=a, eA=E, aeA=a * E, ELK=k['ELK'][idx])
print(f'{time.time() - T0:.0f}s rows {len(rows)} max|a.real - r| {np.max(np.abs(a.real - k["r"][idx])):.2e} max|a.imag| {np.max(np.abs(a.imag)):.2e}', flush=True)
if nbrute:
    jb = jax.jit(lambda s: fns['eloc_brute'](p, s))
    for i in range(nbrute):
        eb, lb = jb(jnp.asarray(X[i])); print(f'brute row {i}: fast {E[i]:.10f} brute {complex(eb):.10f} dlogP {abs(complex(lb) - lP[i]):.1e}', flush=True)
