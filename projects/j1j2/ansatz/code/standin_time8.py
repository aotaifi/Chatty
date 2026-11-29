#!/usr/bin/env python3
"""standin_time8.py OUT.json : STORAGE_PROBLEM.md 'LEARNED STAND-IN FOR THE WHOLE INNER SUM, 6x6, REGISTERED', 8x8 cost to report.
Forward time on one GPU of
  (a) sigma's architecture at 8x8: MLP 64 spins -> 64 -> 64 -> 1 (tanh), batch 2^16 configurations, float64 and float32;
  (b) the base p=0 network of the 8x8 FN baseline (M1): RBM+PP, translations projection (128 images), params rbmpp8/rb8_prod/params_final.npz,
      log psi_P (rbmpp_lib.make_fns logpsi, the amplitude only, no local energy), on the same 2^16 configurations, float64 (production) and float32,
      in chunks (the production guide evaluates chunks of 256; 1024 and 4096 also timed).
Configurations: random S^z = 0 (32 up). Each timing: jit + 2 warm-up calls, then the median of 10 calls with block_until_ready."""
import os, sys, json, time
import numpy as np
import jax, jax.numpy as jnp
jax.config.update('jax_enable_x64', True)
M1 = '/project/theorie/a/A.Otaifi/Chatty/organize/projects/j1j2/experiments/addon_10x10/m1_code'; sys.path.insert(0, M1)
from rbmpp_lib import Lattice, make_fns
OUT = sys.argv[1]; NB = 1 << 16; N = 64; rng = np.random.default_rng(0)
X = np.ones((NB, N));
for i in range(NB): X[i, rng.choice(N, N // 2, replace=False)] = -1.0
res = dict(device=str(jax.devices()[0]), batch=NB, jax=jax.__version__)
def tm(f, *a, rep=10):
    for _ in range(2): jax.block_until_ready(f(*a))
    ts = []
    for _ in range(rep): t = time.perf_counter(); jax.block_until_ready(f(*a)); ts.append(time.perf_counter() - t)
    return float(np.median(ts))
for dt in (jnp.float64, jnp.float32):
    r = np.random.default_rng(1); P = dict(W1=r.normal(0, .125, (N, 64)), b1=np.zeros(64), W2=r.normal(0, .125, (64, 64)), b2=np.zeros(64), w3=r.normal(0, .125, 64), b3=np.zeros(()))
    P = {k: jnp.asarray(v, dt) for k, v in P.items()}; Z = jnp.asarray(X, dt)
    f = jax.jit(lambda P, z: jnp.tanh(jnp.tanh(z @ P['W1'] + P['b1']) @ P['W2'] + P['b2']) @ P['w3'] + P['b3'])
    t = tm(f, P, Z); res[f'sigma_{jnp.dtype(dt).name}_s'] = t; print(f'sigma MLP {jnp.dtype(dt).name}: {t:.3e} s per 2^16 ({t / NB:.3e} s/config)', flush=True)
res['sigma_flops_per_config'] = 2 * (N * 64 + 64 * 64 + 64) + 3 * 64 * 2
z = np.load('/scratch/a/A.Otaifi/rbmpp8/rb8_prod/params_final.npz'); lat = Lattice(8, 0.5, 'translations'); res['base_images'] = int(lat.nI)
use_rbm = bool(z['rbm']) if 'rbm' in z.files else True
for dt in (jnp.float64, jnp.float32):
    fns = make_fns(lat, dt, use_rbm); cdt = jnp.complex128 if dt == jnp.float64 else jnp.complex64
    p = {k: jnp.asarray(z[k], dt) for k in ('f', 'bre', 'bim', 'Wre', 'Wim')}
    g = jax.jit(jax.vmap(fns['logpsi'], in_axes=(None, 0)))
    for ch in (256, 1024, 4096):
        Zc = jnp.asarray(X[:ch], dt)
        try:
            t = tm(g, p, Zc, rep=5) * (NB // ch); res[f'base_{jnp.dtype(dt).name}_chunk{ch}_s'] = t; print(f'base RBM+PP logpsi {jnp.dtype(dt).name} chunk {ch}: {t:.3e} s per 2^16 ({t / NB:.3e} s/config)', flush=True)
        except Exception as e: res[f'base_{jnp.dtype(dt).name}_chunk{ch}_s'] = f'failed: {type(e).__name__}'; print(f'chunk {ch} {dt}: {e}', flush=True)
M = int(z['Wre'].shape[1]); n = N // 2
res['base_flops_per_config_est'] = int(lat.nI * ((2 / 3) * n ** 3 + 8 * N * M))   # per image: LU of the n x n block + complex RBM N x M
res['M_hidden'] = M
json.dump(res, open(OUT, 'w'), indent=1); print(json.dumps(res), flush=True)
