"""kPK.py OUT [nrows]: K's point-group-symmetric part PK on the kA1 rows (same 64000 held-out rows, seed 21 as kA1.py), per row:
r = (PK)(x)/K(x) = (1/8) sum_p K(p x)/K(x) (real), E_loc^K(x) (rbmpp_lib eloc, fast updates), log K check vs stored lnB_K.
-> OUT npz: rows (indices into eval_K), r, ELK. Used by anacheck.py (FN-lead check 2026-12-10: E_A, signs of PK).  (jax venv)"""
import os, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import jax; jax.config.update('jax_enable_x64', True)
import jax.numpy as jnp
import rbmpp_lib as RB
INP = '/project/theorie/a/A.Otaifi/runs/j1j2/pp8_pure/sign_r2/inputs'
KP = '/project/theorie/a/A.Otaifi/runs/j1j2/pp8_pure/stageA/inputs/K_params_final.npz'
out = sys.argv[1]; nr = int(sys.argv[2]) if len(sys.argv) > 2 else 64000; T0 = time.time()
e = np.load(f'{INP}/eval_K.npz'); held = np.where(e['chain'] % 5 >= 3)[0]
rows = np.sort(np.random.default_rng(21).choice(held, nr, replace=False))          # = kA1.py's rows
X = (((e['words'][rows].astype(np.uint64)[:, None] >> np.arange(64, dtype=np.uint64)[None]) & np.uint64(1)).astype(np.float64) * 2 - 1)
lat = RB.Lattice(8, 0.5, 'translations'); fns = RB.make_fns(lat, use_rbm=True); PTS = np.asarray(lat.G)[:8]
z = np.load(KP); p = {k: jnp.asarray(z[k]) for k in ('f', 'bre', 'bim', 'Wre', 'Wim')}
lp = jax.jit(jax.vmap(lambda s: fns['logpsi'](p, s))); el = jax.jit(jax.vmap(lambda s: fns['eloc'](p, s)[0]))
B = 16
run = lambda fn, A: np.concatenate([np.asarray(fn(jnp.asarray(A[a:a + B]))) for a in range(0, len(A), B)])
l0 = run(lp, X); chk = float(np.max(np.abs(l0.real - e['lnB_K'][rows].real)))
r = np.zeros(nr)
for k in range(8):
    r += np.real(np.exp(run(lp, X[:, PTS[k]]) - l0)) / 8; print(f'{time.time() - T0:.0f}s PROGRESS op {k}', flush=True)
ELK = run(el, X); print(f'{time.time() - T0:.0f}s PROGRESS eloc done; logK check {chk:.1e}; mean r {r.mean():.6f}; E_K on rows {ELK.real.mean():.5f}', flush=True)
np.savez(out, rows=rows, r=r, ELK=ELK, logK_check=chk)
