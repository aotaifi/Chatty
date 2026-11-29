#!/usr/bin/env python3
"""rows_tol.py RUN DAT : c6_tol follow-up (2),(3). For s in {0.003, 0.01}: top-20 rows by w_y*|c2_si - c2_0| with w_y, 1 + alpha (E_L(y) - E) under chi_0,
c2_0, c2_si; share of sum w (c2_si - c2_0)^2 carried by the top 20/200/2000 rows (ranked by w|dc|, and by w dc^2 for comparison).
For s in {0.003, 0.01, 0.03, 0.1}: corr_w(c2), corr_w(c1) after dropping the top 0.1% of rows by w|dc| (dc per column). Head built as standin_cols.py (chi_0 argv).
Writes RUN/rows.json only."""
import os, sys, json, time, hashlib
sys.dont_write_bytecode = True
import numpy as np
RUN, DATD = sys.argv[1:3]
WT = '/scratch/a/A.Otaifi/tmp/wt_ratnet/projects/j1j2/ansatz/code'; sys.path.insert(0, WT)
import bond_split as BS
RMAP = f'{WT}/round_map.py'; RMAP_SHA = '30edb2fcc1c1b29b3133ab0244cb48798e2dc52f99ca1639bca493ae8d649ef1'
SC = '/scratch/a/A.Otaifi/ansatz_runs/consol_6x6'; SR1 = f'{SC}/cycle5_r1/S_R1.npy'; CHI0 = f'{SC}/ref2hop/NNx/x1/x1fit/tables/t_R.npy'
POUT = f'{SC}/cycle6f_store/map0/p_out.npy'; C2_0 = f'{SC}/c6_c2/c2_0.npy'; C1_0 = f'{SC}/cycle6_store/map0/l_part.npy'
RJM = json.load(open(f'{SC}/cycle6_store/map0/round_map.json'))
T0 = time.time()
def log(m): print(f'[{time.time() - T0:7.0f}s] PROGRESS {m}', flush=True)
def md5(p): return hashlib.md5(open(p, 'rb').read()).hexdigest()
def corr_w(a, b, w):
    w = w / w.sum(); ma = (w * a).sum(); mb = (w * b).sum(); return float((w * (a - ma) * (b - mb)).sum() / np.sqrt((w * (a - ma) ** 2).sum() * (w * (b - mb) ** 2).sum()))
assert hashlib.sha256(open(RMAP, 'rb').read()).hexdigest() == RMAP_SHA and md5(CHI0) == '4db4075d9b02720ca464b4fc3628c15e' and md5(POUT) == 'be781e279ee733ee85171b1adb53e71d'
BS.S2 = SR1; sys.argv = [RMAP, CHI0, f'{DATD}/rm_rows']
src = open(RMAP).read(); head = src.split("ak, d, cache = search(lA0, 'start')")[0]; G = dict(__name__='rm_head', __file__=RMAP); exec(compile(head, RMAP, 'exec'), G)
lA0, Hmag = G['lA0'], G['Hmag']; E, _ = G['moments'](lA0); del _; al = round(float(RJM['alpha_start']), 6)
w = np.load(f'{BS.CSRD}/norb.npy').astype(np.float64); p = np.load(POUT).astype(np.float64); w = w * p * p; assert abs(w.sum() - 1) < 1e-9; del p
a = np.exp(lA0 - lA0.max()); EL = Hmag(a) / a; del a; fac = 1.0 + al * (EL - E); log(f'E {E!r} alpha {al}; E_L under chi_0 done; D {len(w)}')
c2_0 = np.load(C2_0).astype(np.float64); c1_0 = np.load(C1_0).astype(np.float64)
chk = float(np.abs(np.log(np.maximum(np.abs(fac), np.exp(-60.0))) - c1_0).max()); log(f'check log|1+alpha(E_L-E)| vs c1_0: max abs diff {chk:.3e}')
out = dict(E=E, alpha=al, check_c1_0_vs_log_fac=chk, rows={}, trim={}); tot_w = w.sum()
for sv in ['0.003', '0.01']:
    c2 = np.load(f'{DATD}/s{sv}/cols/c2_si.npy').astype(np.float64); dc = c2 - c2_0; sc = w * np.abs(dc); q = w * dc ** 2; Q = q.sum(); idx = np.argsort(-sc)[:2000]
    top = [dict(row=int(i), w=float(w[i]), fac=float(fac[i]), c2_0=float(c2_0[i]), c2_si=float(c2[i]), dc=float(dc[i]), w_abs_dc=float(sc[i])) for i in idx[:20]]
    qi = np.argsort(-q)[:2000]
    sh = {f'top{k}_by_w_abs_dc': float(q[idx[:k]].sum() / Q) for k in (20, 200, 2000)}; sh.update({f'top{k}_by_w_dc2': float(q[qi[:k]].sum() / Q) for k in (20, 200, 2000)})
    out['rows'][sv] = dict(sum_w_dc2=float(Q), shares=sh, top20=top, w_rank_stats=dict(w_max=float(w.max()), w_top20_sum=float(np.sort(w)[-20:].sum())),
                          n_fac_small=dict(abs_fac_lt_0p1=int((np.abs(fac) < 0.1).sum()))); log(f'rows s={sv} shares {sh}')
    del c2, dc, sc, q
nk = int(round(0.001 * len(w)))
for sv in ['0.003', '0.01', '0.03', '0.1']:
    r = {}
    for nm, f, ref in (('c2', 'c2_si', c2_0), ('c1', 'c1_si', c1_0)):
        x = np.load(f'{DATD}/s{sv}/cols/{f}.npy').astype(np.float64); sc = w * np.abs(x - ref); keep = np.ones(len(w), bool); keep[np.argpartition(-sc, nk)[:nk]] = False
        r[nm] = dict(corr_w_all=corr_w(x, ref, w), corr_w_trim=corr_w(x[keep], ref[keep], w[keep]), n_dropped=nk, w_dropped=float(tot_w - w[keep].sum()), corr_unweighted=float(np.corrcoef(x, ref)[0, 1]))
    out['trim'][sv] = r; log(f'trim s={sv} {r}')
json.dump(out, open(f'{RUN}/rows.json', 'w'), indent=1); log('VERDICT_C6TOL_TASK DONE rows')
