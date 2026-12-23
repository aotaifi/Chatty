#!/usr/bin/env python3
"""rs_pooled.py DIR [--npair N]: T(lambda) with S from ALL C sets pooled (all independent of every A_j, B_j): T_j = g_Aj^T (S_pool + lambda)^-1 g_Bj / sigma2.  Removes the Jensen bias of (S_C+lambda)^-1 at small lambda
(per-pair C has n_C ~ 50 P).  Same grids as rs_analyze (iso = x tr(S)/P; rel = SR relative shift on D = diag S).  sd = standard error over pairs; null = permuted eps (gp[0]).  -> DIR/pooled.json, pooled.txt"""
import sys, json, glob, argparse, numpy as np
ap = argparse.ArgumentParser(); ap.add_argument('dir'); ap.add_argument('--npair', type=int, default=0); ap.add_argument('--trim', type=float, default=0, help='drop pairs whose A or B set has ess/n below this (sampling diagnostic, not a T criterion)'); a = ap.parse_args(); D = a.dir
npair = a.npair or len(glob.glob(f'{D}/sets/A_*.npz')); L = lambda k, j: np.load(f'{D}/sets/{k}_{j}.npz')
Cs = [L('C', j) for j in range(npair)]; n = np.array([c['n'] for c in Cs], float); P0 = int(Cs[0]['P0']) if 'P0' in Cs[0].files else len(Cs[0]['g'])
S = sum(c['S'][:P0, :P0] * w for c, w in zip(Cs, n / n.sum())); var = float(np.mean([L(k, j)['var'] for k in 'ABC' for j in range(npair)]))
keep = [j for j in range(npair) if a.trim == 0 or min(L(k, j)['ess'] / L(k, j)['n'] for k in 'AB') >= a.trim]; npair = len(keep)
gA = np.array([L('A', j)['g'][:P0] for j in keep]); gB = np.array([L('B', j)['g'][:P0] for j in keep])
nA = np.array([L('A', j)['gp'][0][:P0] for j in keep]); nB = np.array([L('B', j)['gp'][0][:P0] for j in keep])
d = np.maximum(np.diag(S), 1e-12); q = np.sqrt(d); C = S / q[:, None] / q[None, :]; ev, U = np.linalg.eigh(C); a_ = (gA / q) @ U; b_ = (gB / q) @ U; na = (nA / q) @ U; nb = (nB / q) @ U
trSP = np.trace(S) / P0; out = {'n_pool': float(n.sum()), 'P': P0, 'sigma2': var, 'iso': {}, 'rel': {}}; lines = [f'pooled-C T: P {P0} n_pool {n.sum():.0f} ({n.sum()/P0:.0f} P) sigma2 {var:.5g} npair {npair} kept {keep}']
def st(x): return float(x.mean()), float(x.std(ddof=1) / np.sqrt(len(x)))
e2, U2 = np.linalg.eigh(S); aa = gA @ U2; bb = gB @ U2; na2 = nA @ U2; nb2 = nB @ U2
for fam, grid in (('iso', [10, 3, 1, .3, .1, .03, .01, 3e-3, 1e-3, 1e-4, 1e-5]), ('rel', [1e-1, 3e-2, 1e-2, 3e-3, 1e-3, 1e-4, 1e-5])):
    for x in grid:
        # iso: lambda = x trS/P on S directly -> in C-units lam_c = x trSP/d (per-param); approximate by eigen of S itself
        if fam == 'rel': T = (a_ * b_ / (ev + x)).sum(1) / var; N = (na * nb / (ev + x)).sum(1) / var
        else:
            T = (aa * bb / (e2 + x * trSP)).sum(1) / var; N = (na2 * nb2 / (e2 + x * trSP)).sum(1) / var
        out[fam][str(x)] = dict(T=st(T), null=st(N), per_pair=T.tolist()); lines.append(f'{fam} {x:8.1e}  T {st(T)[0]:+.4f} +- {st(T)[1]:.4f}   null {st(N)[0]:+.4f} +- {st(N)[1]:.4f}')
json.dump(out, open(f'{D}/pooled{a.trim:g}.json', 'w')); open(f'{D}/pooled{a.trim:g}.txt', 'w').write('\n'.join(lines) + '\n'); print('\n'.join(lines))
