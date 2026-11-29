#!/usr/bin/env python3
"""tol_sigma.py S OUTDIR : STORAGE_PROBLEM.md 'LEARNED STAND-IN FOR THE WHOLE INNER SUM, RESULT' (TOLERANCE CURVE, REGISTERED).
Writes OUTDIR/sigma.npy = chi_0 + eta, chi_0 = ref2hop/NNx/x1/x1fit/tables/t_R.npy (md5 4db4075d), eta_i = S * z_i, z = default_rng(0).standard_normal(D)
(iid N(0, S^2) per representative; the same z for every S, so the curves are nested in the noise). S = 0 writes chi_0 itself (standin_cols has no fast path)."""
import sys, os, hashlib
sys.dont_write_bytecode = True
import numpy as np
S = float(sys.argv[1]); OUT = sys.argv[2]; os.makedirs(OUT, exist_ok=True)
CHI0 = '/scratch/a/A.Otaifi/ansatz_runs/consol_6x6/ref2hop/NNx/x1/x1fit/tables/t_R.npy'
assert hashlib.md5(open(CHI0, 'rb').read()).hexdigest() == '4db4075d9b02720ca464b4fc3628c15e', 'chi_0 changed'
c = np.load(CHI0).astype(np.float64); z = np.random.default_rng(0).standard_normal(c.shape[0])
sig = c + S * z; np.save(f'{OUT}/sigma.npy.tmp.npy', sig); os.replace(f'{OUT}/sigma.npy.tmp.npy', f'{OUT}/sigma.npy')
print(f'PROGRESS sigma S={S} D={len(c)} rms(sigma-chi0)={np.sqrt(np.mean((sig - c) ** 2)):.6g} (expected {S:.6g}) VERDICT_TOL_SIGMA DONE', flush=True)
