#!/usr/bin/env python3
"""s3p_r1_stage.py RUN: stage the ROUND-1 copy fit (d_1 = u_1 - 1 on the poor-start pool, same s3_fit class and spec as the stored rounds) in RUN/fit_r1/ (CPU only, numpy).
Writes fit_r1/targets/{EL.npy, lnpsi_rel.npy (zeros: psi_0 = B_0), target_lanczos.npy (= alpha_1 (EL - E_1) = u_1 - 1)}, fit_r1/targets/c1.npy (pool length, ln|u_1| of pool/rows.npz, for 'born_from_c1'),
fit_r1/spec.json (s3_fit spec: every key except the target source at the s3_fit defaults; steps/mb/lr/net_seed NOT set) and checks: EL rows = targets/out/rows.npz EL[idx]; consts alpha, E; weights sums."""
import os, sys, json
import numpy as np
R = sys.argv[1]; F = f'{R}/fit_r1'; T = f'{F}/targets'; os.makedirs(T, exist_ok=True)
Z = np.load(f'{R}/targets/out/rows.npz'); S = np.load(f'{R}/inputs/sub450k.npz'); P = np.load(f'{R}/pool/rows.npz'); C = json.load(open(f'{R}/inputs/consts.json')); idx = S['idx']
assert np.all(np.diff(idx) > 0) and np.array_equal(S['ho'], Z['ho'][idx]) and np.array_equal(P['EL'], Z['EL'])
EL = Z['EL'][idx].astype(np.float64); a = C['alpha'] * (EL - C['E']); c1 = np.log(np.abs(1.0 + C['alpha'] * (Z['EL'] - C['E'])))
assert np.allclose(c1, P['c1'], rtol=0, atol=1e-12), 'pool c1 != ln|u_1| from rows EL and consts'
np.save(f'{T}/EL.npy', EL); np.save(f'{T}/lnpsi_rel.npy', np.zeros(len(idx))); np.save(f'{T}/target_lanczos.npy', a); np.save(f'{T}/c1.npy', P['c1'])
spec = dict(name='d_1_r1', inputs=f'{F}/inputs', weights=f'{R}/pool/weights.npz', born_from_c1=f'{T}/c1.npy', subsample=f'{R}/inputs/sub450k.npz', targets=T, consts_k=f'{R}/inputs/consts.json', target='lanczos')
json.dump(spec, open(f'{F}/spec.json', 'w'), indent=1)
print('staged', F, 'rows', len(idx), 'alpha', C['alpha'], 'E', C['E'], 'rms(d)', float(np.sqrt(np.mean(a ** 2))), 'frac u<0', float(np.mean(a < -1)))
