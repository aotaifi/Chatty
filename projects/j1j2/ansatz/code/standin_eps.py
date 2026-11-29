#!/usr/bin/env python3
"""standin_eps.py SIGMA OUT.json [--corr A.npy B.npy ...] : STORAGE_PROBLEM.md 'LEARNED STAND-IN FOR THE WHOLE INNER SUM, 6x6, REGISTERED', step 0 / rho tool.
CPU, numpy, reads only existing tables. For a stand-in table sigma (ln|amplitude| per rep) against chi_0 (x1fit t_R), over all reps y and bond columns
k = 0..143 of y with nb table >= 0 (w = the rep of the flipped configuration), sign S_R1:
  r_k = exp(la0(w) - la0(y)), r~_k = exp(sig(w) - sig(y)), eps_k = ln r~_k - ln r_k, H_k = HW_k (J/2 per bond column, bond_split.HW).
  w_y = n p^2 (cycle6f_store/map0/p_out.npy, the C2 fit's row weight).
  eps_rms = sqrt( sum_y w_y sum_k (H_k r_k)^2 eps_k^2 / sum_y w_y sum_k (H_k r_k)^2 )       (the standin_fit loss with weights normalised to 1)
  d_k = sg_k H_k (r_k - r~_k), sg_k = +1 if s_y s_w > 0 else -1 (E_L[chi_0](y) - E_L[sigma](y) = sum_k d_k, as trunc_cols.py's term_k)
  rho (pooled, uncentred) = sum_y w_y [ (sum_k d_k)^2 - sum_k d_k^2 ] / sum_y w_y (n_y - 1) sum_k d_k^2,  n_y = valid bond columns of y;
    i.e. Var-ratio R = sum_y w_y (sum d)^2 / sum_y w_y sum d^2 = 1 + (n-1) rho in the registered model S2 n (1 + (n-1) rho).
  rho_rowmean = sum_y w_y rho_y / sum_y w_y with rho_y the same ratio per row (rows with sum d^2 = 0 dropped).
  sigma is shift-free: only differences enter.
--corr: for each further pair A B, the w_y-weighted Pearson correlation corr_w(A, B).  With SIGMA = '-' only the correlations are computed."""
import os, sys, json, time, hashlib
import numpy as np
sys.path.insert(0, '/scratch/a/A.Otaifi/tmp/wt_ratnet/projects/j1j2/ansatz/code')
import bond_split as BS
SC = '/scratch/a/A.Otaifi/ansatz_runs/consol_6x6'
SR1 = f'{SC}/cycle5_r1/S_R1.npy'; CHI0 = f'{SC}/ref2hop/NNx/x1/x1fit/tables/t_R.npy'; POUT = f'{SC}/cycle6f_store/map0/p_out.npy'
T0 = time.time()
def log(m): print(f'[{time.time() - T0:7.0f}s] PROGRESS {m}', flush=True)
def md5(p): return hashlib.md5(open(p, 'rb').read()).hexdigest()
def weights():
    n = np.load(f'{BS.CSRD}/norb.npy').astype(np.float64); p = np.load(POUT).astype(np.float64); assert md5(POUT) == 'be781e279ee733ee85171b1adb53e71d'
    w = n * p * p; assert abs(w.sum() - 1) < 1e-9; return w
def corr_w(a, b, w):
    w = w / w.sum(); ma = (w * a).sum(); mb = (w * b).sum(); return float((w * (a - ma) * (b - mb)).sum() / np.sqrt((w * (a - ma) ** 2).sum() * (w * (b - mb) ** 2).sum()))
def eps_rho(sig, la0, s, w, RS=32768):
    t1 = np.load(f'{BS.TAB}/nb_J1.npy', mmap_mode='r'); t2 = np.load(f'{BS.TAB}/nb_J2.npy', mmap_mode='r'); HW = BS.HW; D = len(la0)
    num = den = A_ = B_ = C_ = rs = ws = 0.0; npair = 0
    for i0 in range(0, D, RS):
        i1 = min(D, i0 + RS); t = np.concatenate([t1[i0:i1], t2[i0:i1]], 1); va = t >= 0; tt = np.where(va, t, 0); wy = w[i0:i1]
        lr = np.where(va, la0[tt] - la0[i0:i1, None], 0.0); lrs = np.where(va, sig[tt] - sig[i0:i1, None], 0.0)
        r = np.exp(lr); rt = np.exp(np.clip(lrs, -700, 700)); Hr2 = np.where(va, (HW[None, :] * r) ** 2, 0.0)
        num += float((wy * (Hr2 * (lrs - lr) ** 2).sum(1)).sum()); den += float((wy * Hr2.sum(1)).sum())
        sg = np.where(s[i0:i1, None] * s[tt] > 0, 1.0, -1.0); d = np.where(va, sg * HW[None, :] * (r - rt), 0.0)
        a = (d * d).sum(1); b = d.sum(1) ** 2; ny = va.sum(1)
        A_ += float((wy * a).sum()); B_ += float((wy * b).sum()); C_ += float((wy * (ny - 1) * a).sum())
        ok = (a > 0) & (ny > 1); rs += float((wy[ok] * (b[ok] - a[ok]) / ((ny[ok] - 1) * a[ok])).sum()); ws += float(wy[ok].sum()); npair += int(va.sum())
        if (i0 // RS) % 100 == 0: log(f'rows {i1}/{D}')
    q = lambda x, y: x / y if y > 0 else float('nan')     # sigma = chi_0 gives d = 0: rho undefined (nan), eps_rms 0
    return dict(eps_rms=float(np.sqrt(num / den)), rho_pooled=q(B_ - A_, C_), var_ratio_R=q(B_, A_), rho_rowmean=q(rs, ws), n_pairs=npair,
                weighted_mean_sum_d2=A_, weighted_mean_sumd_sq=B_)
if __name__ == '__main__':
    args = sys.argv[1:]; SIG, OUT = args[0], args[1]; pairs = []
    if '--corr' in args: c = args[args.index('--corr') + 1:]; assert len(c) % 2 == 0; pairs = list(zip(c[0::2], c[1::2]))
    w = weights(); res = dict(sigma=SIG, chi0=CHI0, chi0_md5=md5(CHI0), S_R1=SR1, weights=f'n * p_out^2 ({POUT})')
    if SIG != '-':
        la0 = np.load(CHI0).astype(np.float64); s = np.load(SR1).astype(np.float64); assert md5(SR1) == 'ecb4b8b5c2f6f08a56ac0c602685387a'
        sig = np.load(SIG).astype(np.float64); assert sig.shape == la0.shape and np.isfinite(sig).all(); res['sigma_md5'] = md5(SIG)
        res.update(eps_rho(sig, la0, s, w)); log(f'eps_rms {res["eps_rms"]:.6g} rho_pooled {res["rho_pooled"]:.6g} R {res["var_ratio_R"]:.6g} rho_rowmean {res["rho_rowmean"]:.6g}')
    res['corr_w'] = {}
    for a, b in pairs:
        A = np.load(a).astype(np.float64); B = np.load(b).astype(np.float64); res['corr_w'][f'{a} | {b}'] = dict(corr_w=corr_w(A, B, w), corr_unweighted=float(np.corrcoef(A, B)[0, 1]), md5_a=md5(a), md5_b=md5(b))
        log(f'corr_w {res["corr_w"][f"{a} | {b}"]["corr_w"]:.6f} (unweighted {res["corr_w"][f"{a} | {b}"]["corr_unweighted"]:.6f}) {a} vs {b}')
    res['sec'] = time.time() - T0; json.dump(res, open(OUT, 'w'), indent=1); log('VERDICT_SI_EPS DONE')
