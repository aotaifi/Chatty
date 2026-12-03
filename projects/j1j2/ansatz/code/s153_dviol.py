#!/usr/bin/env python3
"""s153_dviol.py: D_kept[m] and D_viol[m] on the S153 tables (same phi, t, b, bond loop as signbound.py run; job 18332785 inputs).
t = T x chi_6, b = S_avg2 x chi_6 (same amplitude a_t), phi = FN ground state of t (efn_vec, alpha 0), gauge of t: Psi = sign(t) phi,
m_x = b_x/Psi_x = sS sT a_t/phi  (V1, literal) ; V2 = sign-only m = sS sT (b = sign * phi) ; V0 = amplitude-only m = a_t/phi (b = t, baseline).
D_kept = 0.5 sum_{kept in t} |H| phi_x phi_y (m_x-m_y)^2, D_viol = same on violating bonds; per site (/36), bond loop as signbound (m = 0.5 n_x per ordered pair).
Condition ratio on violating bonds: q = (a_y/a_x)/(phi_y/phi_x), histogram of log10 q (unweighted, n-weighted, w-weighted; also the subset kept in b).
usage: s153_dviol.py OUTDIR"""
import os, sys, json, time
sys.dont_write_bytecode = True
import numpy as np
CODE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, CODE)
import signbound as SB
T0 = time.time()
def log(m): print(f'[{time.time() - T0:7.0f}s] PROGRESS {m}', flush=True)
NB = 16000; LO = -8.0; DX = 0.001           # log10 q bins
GL = {}
def _w(i0): return GL['work'](i0)
def main(OUT):
    import multiprocessing as mp, bond_split as BS, delta0 as D0M
    os.makedirs(OUT, exist_ok=True)
    SD = '/scratch/a/A.Otaifi/ansatz_runs/consol_6x6'
    P = dict(T=f'{SD}/signdepth/T_s2_chi_6.npy', S=f'{SD}/cycle2_ssign/S_avg2.npy', chi=f'{SD}/ref2hop/NNx/x1/x1fit/tables/t_R.npy')
    assert SB.md5(P['S']).startswith('dbe7160e') and SB.md5(P['T']).startswith('c1187fc6') and SB.md5(P['chi']) == '4db4075d9b02720ca464b4fc3628c15e'
    n = np.load(f'{BS.CSRD}/norb.npy').astype(np.float64); D = len(n); assert n.sum() == 9075135300
    sT = np.load(P['T']).astype(np.float64); sS = np.load(P['S']).astype(np.float64); la = np.load(P['chi']).astype(np.float64)
    if os.path.exists(f'{OUT}/phi.npy'):      # phi cached from the first pass (same solve, F[t] 1.421040317e-06, res 6.8e-10)
        phi = np.load(f'{OUT}/phi.npy'); r = dict(dE_site=1.4210403174175212e-06, res=6.801840343094845e-10); log('phi loaded from phi.npy')
    else:
        K, Vm, D0 = BS.build(n, sT); r, v = D0M.efn_vec(K, Vm, D0, n, la, tol=1e-9, maxit=200); del K, Vm
        log(f'F[t] {r["dE_site"]:.9e} (recorded 1.421040320e-06) res {r["res"]:.1e}')
        phi = np.abs(v) / np.sqrt(n); phi /= np.sqrt((n * phi ** 2).sum()); del v
        np.save(f'{OUT}/phi.npy', phi)
    a_t = BS.guide(la, n); flip = (sS != sT)
    t1 = np.load(f'{BS.TAB}/nb_J1.npy', mmap_mode='r'); t2 = np.load(f'{BS.TAB}/nb_J2.npy', mmap_mode='r'); HW = BS.HW; R = 8192
    keys = ['V1_kept', 'V1_viol', 'V2_kept', 'V2_viol', 'V0_kept', 'V0_viol', 'case3_kept_t_viol_b', 'case4', 'W3', 'W4', 'W_viol', 'W_kept', 'n_viol_bonds', 'n_viol_b_kept']
    def work(i0):
        i1 = min(D, i0 + R); tt_ = np.concatenate([t1[i0:i1], t2[i0:i1]], 1); valid = tt_ >= 0; tt = np.where(valid, tt_, 0)
        rr, kk = np.nonzero(valid); x = rr + i0; y = tt[rr, kk]; H = HW[kk]; m = 0.5 * n[x]; px = phi[x]; py = phi[y]; w = H * px * py
        kt = sT[x] * sT[y] < 0; kb = sS[x] * sS[y] < 0; rt = a_t[y] / a_t[x]
        mx = sS[x] * sT[x] * a_t[x] / px; my = sS[y] * sT[y] * a_t[y] / py
        m1 = (mx - my) ** 2; m2 = (flip[x] != flip[y]) * 4.0; m0 = (a_t[x] / px - a_t[y] / py) ** 2
        o = {}
        for nm, mm in (('V1', m1), ('V2', m2), ('V0', m0)):
            o[nm + '_kept'] = float((m * w * mm * kt).sum())
            o[nm + '_viol'] = float((m * w * mm * ~kt).sum())
        # m = 0.5 n_x per ordered pair = the brief's (1/2) sum over ordered pairs; no further factor
        c2, c3, c4 = SB.terms(H, kt, kb, rt, rt, px, py)
        o['case3_kept_t_viol_b'] = float((m * c3).sum()); o['case4'] = float((m * c4).sum())
        o['W3'] = float((m * w * (kt & ~kb)).sum()); o['W4'] = float((m * w * (~kt & kb)).sum()); o['W_viol'] = float((m * w * ~kt).sum()); o['W_kept'] = float((m * w * kt).sum())
        vi = ~kt; q = np.log10(np.maximum(rt[vi], 1e-300) / np.maximum(py[vi] / px[vi], 1e-300)); idx = np.clip(((q - LO) / DX).astype(np.int64), 0, NB - 1)
        kbv = kb[vi]; nv = (n[x])[vi]; wv = (m * w)[vi]
        o['h_cnt'] = np.bincount(idx, minlength=NB).astype(np.float64); o['h_n'] = np.bincount(idx, weights=nv, minlength=NB); o['h_w'] = np.bincount(idx, weights=wv, minlength=NB)
        o['h4_cnt'] = np.bincount(idx[kbv], minlength=NB).astype(np.float64); o['h4_w'] = np.bincount(idx[kbv], weights=wv[kbv], minlength=NB)
        o['n_viol_bonds'] = float(vi.sum()); o['n_viol_b_kept'] = float(kbv.sum())
        return o
    GL['work'] = work
    tot = {}; ctx = mp.get_context('fork'); nproc = int(os.environ.get('NPROC', '4')); t = time.time()
    with ctx.Pool(nproc) as pool:
        for i, o in enumerate(pool.imap(_w, range(0, D, R), chunksize=4)):
            for k, v_ in o.items(): tot[k] = tot.get(k, 0) + v_
            if i % 200 == 0: log(f'chunk {i}/{(D + R - 1) // R}')
    f = 1.0 / SB.NS; res = dict(F_t=r['dE_site'], F_t_res=r['res'])
    # D = 0.5 sum_bonds(unordered) ... signbound convention: total = sum over ordered pairs of (0.5 n_x) * term = sum over unordered bonds of n * term.
    # D_kept = (1/2) sum_bonds |H| phi phi (dm)^2 with the 1/2 of the brief = sum over ORDERED pairs; so per-site D = f * sum_ordered(0.5 n_x * ...)... see REPORT.
    for nm in ('V1', 'V2', 'V0'):
        res[nm] = dict(D_kept=tot[nm + '_kept'] * f, D_viol=tot[nm + '_viol'] * f, diff=(tot[nm + '_kept'] - tot[nm + '_viol']) * f)
    for k in ('case3_kept_t_viol_b', 'case4', 'W3', 'W4', 'W_viol', 'W_kept', 'n_viol_bonds', 'n_viol_b_kept'): res[k] = tot[k] * (f if k.startswith(('case', 'W')) else 1)
    def q(h, p):
        c = np.cumsum(h); c /= c[-1]; i = np.searchsorted(c, p); return float(10 ** (LO + (i + 0.5) * DX))
    for nm in ('cnt', 'n', 'w'):
        res['ratio_all_viol_' + nm] = {s: q(tot['h_' + nm], p) for s, p in (('p01', .01), ('p25', .25), ('median', .5), ('p75', .75), ('p99', .99))}
    for nm in ('cnt', 'w'):
        res['ratio_viol_in_t_kept_in_b_' + nm] = {s: q(tot['h4_' + nm], p) for s, p in (('p01', .01), ('p25', .25), ('median', .5), ('p75', .75), ('p99', .99))}
    res['sec'] = time.time() - T0; json.dump(res, open(f'{OUT}/s153_dviol.json', 'w'), indent=1); log('DONE ' + json.dumps(res))
if __name__ == '__main__': main(sys.argv[1])
