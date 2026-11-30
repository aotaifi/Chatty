#!/usr/bin/env python3
"""Unit test: grade_gpu.lobpcg_k1 vs scipy lobpcg on a random sparse FN-like matrix (jax on whatever device). Broken control: wrong preconditioner must change the iteration count."""
import sys, os; sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, scipy.sparse as sp
from scipy.sparse.linalg import lobpcg
import jax.numpy as jnp
import grade_gpu as G
rng = np.random.default_rng(3); N = 200000
M_ = 600000; K = sp.csr_matrix((rng.random(M_), (rng.integers(0, N, M_), rng.integers(0, N, M_))), shape=(N, N)); K = -(K + K.T) * 0.5; K.sort_indices()
Dg = 20 + rng.random(N) * 5; Kb = G.jsp.BCOO.from_scipy_sparse(K).astype(jnp.float64)
x0 = rng.random(N) + 0.5; x0 /= np.linalg.norm(x0)
A = lambda x: Dg * x + K @ x
th = x0 @ A(x0); den = 1.0 / np.maximum(Dg - th, 1.0)
val, vec, hist = lobpcg(lambda X: Dg[:, None] * X + K @ X, x0[:, None], M=lambda R: den[:, None] * R, largest=False, tol=1e-6, maxiter=60, retResidualNormsHistory=True)
Dgj = jnp.asarray(Dg); lam, x, h, nA = G.lobpcg_k1(lambda v: Dgj * v + Kb @ v, jnp.asarray(den), jnp.asarray(x0), tol=1e-6, maxit=60)
print('scipy', val[0], len(hist), float(hist[-1].ravel()[0])); print('port ', lam, len(h), h[-1], 'nA', nA)
rel = abs(lam / val[0] - 1); print('rel E', rel, 'iters equal', len(h) == len(hist))
ok = rel < 1e-12 and len(h) == len(hist)
lam2, _, h2, _ = G.lobpcg_k1(lambda v: Dgj * v + Kb @ v, jnp.ones(N), jnp.asarray(x0), tol=1e-6, maxit=60)
print('broken (M=1) iters', len(h2), 'differs from scipy:', len(h2) != len(hist) or abs(lam2 / val[0] - 1) > 1e-12)
print('PASS' if ok else 'FAIL')
