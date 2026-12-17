"""ws8r5_steptest.py WORKDIR [NROWS]: known case of the plain-step estimator.  On NROWS psi_3 rows (single pair product), the exact two-hop table of ws8joint (existing code) gives E[t](alpha) = sum a_x / sum b_x row by row;
the same number from the operator-moment pieces of ws8r5 (e, q from the 'nbr' op): E[t] = E0 + sum (e + alpha q + alpha e^2 + alpha^2 e q) / sum (1 + 2 alpha e + alpha^2 e^2) must agree to machine precision; flipping the sign of the neighbour term of q must fail."""
import os, sys, json
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import ws8lib as W, ppsum8lib as S, ws8joint as J, ws8r5ops as O
n = int(sys.argv[2]) if len(sys.argv) > 2 else 16; E0 = -31.92169; alphas = [-0.1, -0.184232170203215, -0.3]
f3 = np.array(np.load('/scratch/a/A.Otaifi/wsloop_8x8_data/psi3_ctrl.npz')['f'], float); rows = np.load('/scratch/a/A.Otaifi/wsloop_8x8_data/r4fit/rnd_r4_c0.npz')['rows'][1024 * 5:1024 * 5 + n].astype(np.uint64)
out = {}
for al in alphas:
    st = W.StateF(f3, al, E0); T, M = J.table(st, rows, quiet=True); cur = J.energy_curves(st, T, M, [1.0], [0.0], W.EP_FN_PSI0); a_, b_ = cur[(0.0, 1.0)]; Eex = float(a_.sum() / b_.sum()); out.setdefault('exact', {})[al] = Eex
nb = O.run_op2('nbr', {}, dict(fs=f3[None], cs=np.ones(1), codes=rows)); P0, H0, Py, Hy = nb['P0'], nb['H0'], nb['Py'], nb['Hy']; sig = S.unpack(rows).astype(float); hxx = 0.25 * (sig[:, S.BI] * sig[:, S.BJ] * S.JB[None]).sum(1)
msk = np.isfinite(Py); r = np.where(msk, Py / P0[:, None], 0.0); ey = np.where(msk, Hy / np.where(msk, Py, 1.0) - E0, 0.0); e = H0 / P0 - E0
for sgn, nm in ((1.0, 'moments'), (-1.0, 'broken_sign')):
    q = (hxx - E0) * e + sgn * ((S.JB[None] / 2) * r * ey).sum(1)
    for al in alphas: out.setdefault(nm, {})[al] = float(E0 + np.sum(e + al * q + al * e ** 2 + al ** 2 * e * q) / np.sum(1 + 2 * al * e + al ** 2 * e ** 2))
res = dict(n=n, **{k: {str(a): v for a, v in d.items()} for k, d in out.items()}); res['max_abs_diff_moments_vs_exact'] = max(abs(out['moments'][a] - out['exact'][a]) for a in alphas); res['max_abs_diff_broken_vs_exact'] = max(abs(out['broken_sign'][a] - out['exact'][a]) for a in alphas)
res['pass'] = bool(res['max_abs_diff_moments_vs_exact'] < 1e-9 and res['max_abs_diff_broken_vs_exact'] > 1e-6); os.makedirs(sys.argv[1], exist_ok=True); json.dump(res, open(f'{sys.argv[1]}/steptest.json', 'w'), indent=1); print(json.dumps(res, indent=1))
