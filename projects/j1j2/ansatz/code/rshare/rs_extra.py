#!/usr/bin/env python3
"""rs_extra.py DIR [--npair N] : item 117 add-on at P2.  Share of the LOST part (eps orthogonalised to the span of the existing O, from C) captured by the extra columns (two-spin products C_d summed by displacement class,
translation- and spin-flip-symmetric; the last NX columns of the sets).  Cross-fitted: g_perp_X = g_X,new - S_C,no (S_C,oo + s)^-1 g_X,old (X = A, B; relative-shift convention of the SR code on the old block), S_perp = S_C,nn - S_C,no (..)^-1 S_C,on,
T_new = g_perp_A^T (S_perp + mu)^-1 g_perp_B / sigma2 (mu = relative shift of the rescaled S_perp), pair scatter over the (A,B,C) pairs.  Null: same with eps permuted."""
import sys, json, glob, numpy as np, argparse
ap = argparse.ArgumentParser(); ap.add_argument('dir'); ap.add_argument('--npair', type=int, default=0); a = ap.parse_args(); D = a.dir
npair = a.npair or len(glob.glob(f'{D}/sets/A_*.npz')); L = lambda k, j: np.load(f'{D}/sets/{k}_{j}.npz')
c0 = L('C', 0); P = len(c0['g']); P0 = int(c0['P0']); NX = P - P0; assert NX > 0
var = float(np.mean([L(k, j)['var'] for k in 'ABC' for j in range(npair)]))
def rel(S, s):
    d = np.maximum(np.diag(S), 1e-12); q = np.sqrt(d); C = S / q[:, None] / q[None, :]; return q, C
res = {}
for s_old in (1e-2, 1e-3, 1e-4):
    for mu in (1e-3, 1e-6):
        T = []; N = []; Tin = []
        for j in range(npair):
            C = L('C', j); A = L('A', j); B = L('B', j); S = C['S']; Soo = S[:P0, :P0]; Sno = S[P0:, :P0]; Snn = S[P0:, P0:]
            q, Cm = rel(Soo, s_old); Minv = np.linalg.inv(Cm + s_old * np.eye(P0)); Mo = Minv / q[:, None] / q[None, :]
            Sp = Snn - Sno @ Mo @ Sno.T; qn, Cn = rel(Sp, mu); Mn = np.linalg.inv(Cn + mu * np.eye(NX)) / qn[:, None] / qn[None, :]
            perp = lambda g: g[P0:] - Sno @ (Mo @ g[:P0])
            T.append(float(perp(A['g']) @ Mn @ perp(B['g']) / var)); N.append(float(perp(A['gp'][0]) @ Mn @ perp(B['gp'][0]) / var))
            gc = perp(C['g']); Tin.append(float(gc @ Mn @ gc / var))
        T = np.array(T); N = np.array(N); Tin = np.array(Tin); sq = np.sqrt(npair)
        res[f's_old={s_old:g},mu={mu:g}'] = dict(captured=float(T.mean()), sd=float(T.std(ddof=1) / sq), null=float(N.mean()), null_sd=float(N.std(ddof=1) / sq), in_sample_C=float(Tin.mean()), per_pair=T.tolist())
json.dump(res, open(f'{D}/extra117.json', 'w'), indent=1)
for k, v in res.items(): print(f'item117 extra columns ({NX}) {k}: captured {v["captured"]:+.5f} +- {v["sd"]:.5f}  null {v["null"]:+.5f} +- {v["null_sd"]:.5f}  in-sample(C) {v["in_sample_C"]:+.5f}')
