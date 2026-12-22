#!/usr/bin/env python3
"""rs_analyze.py DIR [--npair N] [--blocks blocks.json] : reads DIR/sets/{A,B,C}_<j>.npz (written by rs_run) and DIR/dirs.npz (planted directions), writes DIR/result.json + result.txt.
Everything is on the pair scatter: T_j = g_A^T M_j g_B / sigma2 with M_j from C_j only; mean over pairs, error = sd/sqrt(npairs).
lambda families: 'iso'  lambda = x tr(S)/P  (brief's grid);  'rel'  production units: M = D^-1/2 (C + s I)^-1 D^-1/2, C = D^-1/2 S D^-1/2, D = max(diag S, 1e-12) (the SR shift s; training: 1e-3 -> 1e-2).
Known cases per state: K2 permuted eps (two permutations), K3 planted (stiff, soft ladder, R_pl 0.05/0.20: eps' = eps_perm + c O.w, c^2 w^T S w = R/(1-R) sigma2, S = pooled C), BROKEN A = B, plain inverse with (n_C-P-1)/n_C (per-pair C_j and pooled C), in-sample (g_C^T S_C^+ g_C), and block table."""
import os, sys, json, glob, argparse
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
ap = argparse.ArgumentParser(); ap.add_argument('dir'); ap.add_argument('--npair', type=int, default=0); ap.add_argument('--blocks', default=''); ap.add_argument('--floor', type=float, default=1e-10); a = ap.parse_args()
D = a.dir; LOAD = lambda k, j: dict(np.load(f'{D}/sets/{k}_{j}.npz', allow_pickle=True))
npair = a.npair or len(glob.glob(f'{D}/sets/A_*.npz'))
IS = [0.0] ; ISO = [10., 3., 1., .3, .1, .03, .01, 3e-3, 1e-3, 1e-4, 1e-5]; REL = [1e-1, 3e-2, 1e-2, 3e-3, 1e-3, 1e-4, 1e-5]
Cs = [LOAD('C', j) for j in range(npair)]; As = [LOAD('A', j) for j in range(npair)]; Bs = [LOAD('B', j) for j in range(npair)]
P0 = int(Cs[0]['P0']) if 'P0' in Cs[0] else len(Cs[0]['g'])   # extra (item 117) columns beyond P0 are used only by rs_extra.py
for _l in (Cs, As, Bs):
    for _s in _l:
        _s['g'] = _s['g'][:P0]; _s['gp'] = _s['gp'][:, :P0]
        if 'S' in _s and _s['S'].ndim == 2: _s['S'] = _s['S'][:P0, :P0]
        if 'SD' in _s and _s['SD'].ndim == 2: _s['SD'] = _s['SD'][:P0]
P = P0; dirs = np.load(f'{D}/dirs.npz', allow_pickle=True)
Sp = sum(c['S'] * c['n'] for c in Cs) / sum(c['n'] for c in Cs); nCp = int(sum(c['n'] for c in Cs))
allsets = As + Bs + Cs; var = float(sum(s['var'] * s['n'] for s in allsets) / sum(s['n'] for s in allsets)); trS = float(np.trace(Sp)); unit = trS / P
dg = np.maximum(np.diag(Sp), 1e-12); sq = np.sqrt(dg)
out = dict(P=P, npair=npair, sigma2=var, trS_over_P=unit, n_A=[int(s['n']) for s in As], n_B=[int(s['n']) for s in Bs], n_C=[int(s['n']) for s in Cs], n_C_pooled=nCp, floor=a.floor,
           ess_frac_mean=float(np.mean([s['ess'] / s['n'] for s in allsets])), wmax_norm_max=float(max(s['wmax_norm'] for s in allsets)), ess_min=float(min(s['ess'] for s in allsets)))
def eigs(S, fam):
    if fam == 'iso': ev, U = np.linalg.eigh(S); return ev, U, 1.0
    d = np.maximum(np.diag(S), 1e-12); s = np.sqrt(d); C = S / s[:, None] / s[None, :]; ev, U = np.linalg.eigh(C); return ev, U, s
def proj(g, U, s, fam): return U.T @ g if fam == 'iso' else U.T @ (g / s)     # rel: M = D^-1/2 (C+s)^-1 D^-1/2 -> g^T M g' = (g/sq)^T (C+s)^-1 (g'/sq)
def Tvals(ga, gb, ev, U, s, fam, grid):
    x = proj(ga, U, s, fam); y = proj(gb, U, s, fam)
    if fam == 'iso': return np.array([np.sum(x * y / (ev + l * unit)) / var for l in grid])
    return np.array([np.sum(x * y / (ev + l)) / var for l in grid])
EV = {}
for fam in ('iso', 'rel'):
    EV[fam] = [eigs(C['S'], fam) for C in Cs]
evp = {fam: eigs(Sp, fam) for fam in ('iso', 'rel')}
def stat(M): M = np.array(M); m = M.mean(0); sd = M.std(0, ddof=1) / np.sqrt(len(M)); return m.tolist(), sd.tolist(), M.std(0, ddof=1).tolist()
def table(gfun):
    """gfun(j) -> (gA, gB, sigma2_factor); returns dict family -> (mean, sd_of_mean, sd_per_pair) lists over the grid"""
    res = {}
    for fam, grid in (('iso', ISO), ('rel', REL)):
        rows = []
        for j in range(npair):
            ga, gb, v = gfun(j); ev, U, s = EV[fam][j]; rows.append(Tvals(ga, gb, ev, U, s, fam, grid) * var / v)
        m, sd, sdp = stat(rows); res[fam] = dict(grid=grid, mean=m, sd=sd, sd_pair=sdp)
    return res
out['T_true'] = table(lambda j: (As[j]['g'], Bs[j]['g'], var))
for k in range(As[0]['gp'].shape[0]): out[f'K2_null_perm{k}'] = table(lambda j, k=k: (As[j]['gp'][k], Bs[j]['gp'][k], var))
out['BROKEN_A_eq_B'] = table(lambda j: (As[j]['g'], As[j]['g'], var))
out['BROKEN_A_eq_B_null'] = table(lambda j: (As[j]['gp'][0], As[j]['gp'][0], var))
out['expected_broken_shift_P_over_n'] = float(P / np.mean([s['n'] for s in As]))
# planted: dirs.npz: W (P,k), names, eig_rel (k) = eigenvalue of rescaled S in the training's units, s_pool (k) = w^T S_pool w
nd = dirs['W'].shape[1]; out['planted'] = []
for d in range(nd):
    wd = dirs['W'][:, d]; sdd = float(wd @ Sp @ wd)
    for R in (0.05, 0.20):
        c = np.sqrt(R / (1 - R) * var / sdd); v = var + c * c * sdd
        tab = table(lambda j: (As[j]['gp'][0] + c * As[j]['SD'][:, d], Bs[j]['gp'][0] + c * Bs[j]['SD'][:, d], v))
        # prediction from the pooled S: c^2 w^T S (S+lam)^-1 S w / v
        pr = {}
        for fam, grid in (('iso', ISO), ('rel', REL)):
            ev, U, s = evp[fam]; z = proj(Sp @ wd, U, s, fam) * c
            pr[fam] = [float(np.sum(z * z / (ev + (l * unit if fam == 'iso' else l))) / v) for l in grid]
        nul = table(lambda j: (As[j]['gp'][0], Bs[j]['gp'][0], var))
        out['planted'].append(dict(name=str(dirs['names'][d]), R_planted=R, eig_rel=float(dirs['eig_rel'][d]), w_S_w_over_var=sdd / var, table=tab, predicted=pr, null=nul))
# plain inverse (pinv with floor) per pair and pooled; in-sample
def pinv_T(ga, gb, S, rcond):
    ev, U = np.linalg.eigh(S); keep = ev > rcond * ev.max(); x = U.T @ ga; y = U.T @ gb; return float(np.sum(x[keep] * y[keep] / ev[keep]) / var), int((~keep).sum()), int(keep.sum())
pl = dict(floor=a.floor, per_pair_C=[], pooled_C=[], in_sample_C=[], dead_C=[], rank_C=[], n_C=[int(c['n']) for c in Cs])
for j in range(npair):
    t, dead, rank = pinv_T(As[j]['g'], Bs[j]['g'], Cs[j]['S'], a.floor); f = (Cs[j]['n'] - rank - 1) / Cs[j]['n']; pl['per_pair_C'].append(t * f); pl['dead_C'].append(dead); pl['rank_C'].append(rank)
    t0, _, _ = pinv_T(Cs[j]['g'], Cs[j]['g'], Cs[j]['S'], a.floor); pl['in_sample_C'].append(t0)
    t1 = pinv_T(As[j]['gp'][0], Bs[j]['gp'][0], Cs[j]['S'], a.floor)[0] * f; pl.setdefault('null_per_pair_C', []).append(t1)
for j in range(npair):
    t, dead, rank = pinv_T(As[j]['g'], Bs[j]['g'], Sp, a.floor); f = (nCp - rank - 1) / nCp; pl['pooled_C'].append(t * f); pl['dead_pooled'] = dead; pl['rank_pooled'] = rank; pl['factor_pooled'] = f
    pl.setdefault('null_pooled_C', []).append(pinv_T(As[j]['gp'][0], Bs[j]['gp'][0], Sp, a.floor)[0] * f)
for k in ('per_pair_C', 'pooled_C', 'in_sample_C', 'null_per_pair_C', 'null_pooled_C'): v = np.array(pl[k]); pl[k + '_mean'] = float(v.mean()); pl[k + '_sd'] = float(v.std(ddof=1) / np.sqrt(len(v)))
out['plain_inverse'] = pl
evs = np.linalg.eigvalsh(Sp); out['pooled_S_dead_below_floor'] = int((evs <= a.floor * evs.max()).sum()); out['pooled_S_eig_max'] = float(evs.max())
# blocks
if a.blocks:
    blk = json.load(open(a.blocks)); out['blocks'] = {}
    for name, idx in blk.items():
        idx = np.array(idx); r = {}
        for s_ in (1e-1, 1e-2, 1e-3, 1e-4):
            vals = []; nulls = []
            for j in range(npair):
                S = Cs[j]['S'][np.ix_(idx, idx)]; d = np.maximum(np.diag(S), 1e-12); sB = np.sqrt(d); C = S / sB[:, None] / sB[None, :]; ev, U = np.linalg.eigh(C)
                f = lambda ga, gb: float(np.sum((U.T @ (ga[idx] / sB)) * (U.T @ (gb[idx] / sB)) / (ev + s_)) / var)
                vals.append(f(As[j]['g'], Bs[j]['g'])); nulls.append(f(As[j]['gp'][0], Bs[j]['gp'][0]))
            v = np.array(vals); nl = np.array(nulls); r[f'rel{s_:g}'] = dict(T=float(v.mean()), sd=float(v.std(ddof=1) / np.sqrt(npair)), null=float(nl.mean()), null_sd=float(nl.std(ddof=1) / np.sqrt(npair)))
        out['blocks'][name] = dict(size=int(len(idx)), **r)
if os.path.exists(f'{D}/exact.npz'):   # known case: exact R_lambda from the exact g, S, sigma2 (same lambda values, same units as the sampled grid)
    z = np.load(f'{D}/exact.npz'); ge, Se, ve = z['g'], z['S'], float(z['var']); ex = {}
    for fam, grid in (('iso', ISO), ('rel', REL)):
        ev_, U_, s_ = eigs(Se, fam); x_ = proj(ge, U_, s_, fam); ex[fam] = [float(np.sum(x_ * x_ / (ev_ + (l * unit if fam == 'iso' else l))) / ve) for l in grid]
    ev_, U_ = np.linalg.eigh(Se); x_ = U_.T @ ge; k_ = ev_ > 1e-10 * ev_.max(); ex['pinv'] = float(np.sum(x_[k_] ** 2 / ev_[k_]) / ve); ex['sigma2'] = ve; ex['trS_over_P'] = float(np.trace(Se) / len(Se)); out['exact'] = ex
json.dump(out, open(f'{D}/result.json', 'w'), indent=1)
L = [f'P {P} npair {npair} sigma2 {var:.6g} tr(S)/P {unit:.6g} n_A {out["n_A"][0]} n_C {out["n_C"][0]} pooled {nCp}  ESS frac {out["ess_frac_mean"]:.4f} wmax {out["wmax_norm_max"]:.2e}']
for fam in ('iso', 'rel'):
    L.append(f'--- {fam} grid ({"lambda/(trS/P)" if fam == "iso" else "SR relative shift"}): T_true | K2 null | broken A=B | broken null')
    for i, l in enumerate(out['T_true'][fam]['grid']):
        g = lambda k: f'{out[k][fam]["mean"][i]:+.4f}+-{out[k][fam]["sd"][i]:.4f}'
        ex_ = f' exact {out["exact"][fam][i]:.4f}' if 'exact' in out else ''
        L.append(f'{l:9.1e}  {g("T_true")}  {g("K2_null_perm0")}  {g("BROKEN_A_eq_B")}  {g("BROKEN_A_eq_B_null")}{ex_}')
L.append(f'plain inverse (floor {a.floor:g}): per-pair C {pl["per_pair_C_mean"]:.4f}+-{pl["per_pair_C_sd"]:.4f} (dead {pl["dead_C"][0]}, factor applied) null {pl["null_per_pair_C_mean"]:+.4f}+-{pl["null_per_pair_C_sd"]:.4f}; pooled C {pl["pooled_C_mean"]:.4f}+-{pl["pooled_C_sd"]:.4f} (dead {pl["dead_pooled"]}, rank {pl["rank_pooled"]}, factor {pl["factor_pooled"]:.4f}) null {pl["null_pooled_C_mean"]:+.4f}+-{pl["null_pooled_C_sd"]:.4f}; in-sample C {pl["in_sample_C_mean"]:.4f}+-{pl["in_sample_C_sd"]:.4f}')
for p in out['planted']:
    fam = 'rel'; tb = p['table'][fam]; nl = p['null'][fam]
    z = [(tb['mean'][i] - nl['mean'][i]) / np.hypot(tb['sd'][i], nl['sd'][i]) for i in range(len(tb['grid']))]
    L.append(f'planted {p["name"]} eig_rel {p["eig_rel"]:.2e} R {p["R_planted"]}: ' + ' '.join(f'{g:g}:{m:+.3f}({pr:.3f},z{zz:.1f})' for g, m, pr, zz in zip(tb['grid'], tb['mean'], p['predicted'][fam], z)))
if a.blocks:
    for k, v in out['blocks'].items(): L.append(f'block {k} (size {v["size"]}): ' + ' '.join(f'{r}: {v[r]["T"]:+.4f}+-{v[r]["sd"]:.4f} (null {v[r]["null"]:+.4f}+-{v[r]["null_sd"]:.4f})' for r in ('rel0.1', 'rel0.01', 'rel0.001', 'rel0.0001')))
open(f'{D}/result.txt', 'w').write('\n'.join(L) + '\n'); print('\n'.join(L))
