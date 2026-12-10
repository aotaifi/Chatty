"""test8.py: correctness checks of ppsum8lib on K's Born rows (run before any fit).  usage: python test8.py OUTJSON [nrows]
(1) the 512 site permutations form a group; (2) identity-image value of the pure PP (bc_aa) = exp(lnB_PP) of eval_K.npz (sign and modulus);
(3) character of the pure PP under the 1024 images: psi(z_g)/psi(x) per g (is it constant over rows?); (4) pp_hpsi: psi equals pp_values and
every off-diagonal term equals direct values at the swapped configurations (3 terms, random symmetric f, all images) -> E_L rel error;
broken version: the ratio formula with the sign of the rank-2 ratio flipped must fail; (5) identity-image E_L of the pure PP = EL_PP of eval_K.npz."""
import os, sys, json, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import ppsum8lib as S

INP = '/project/theorie/a/A.Otaifi/runs/j1j2/pp8_pure/sign_r2/inputs'
out = sys.argv[1]; nr = int(sys.argv[2]) if len(sys.argv) > 2 else 8
res = {}; t0 = time.time()
e = np.load(f'{INP}/eval_K.npz'); pp = np.load(f'{INP}/pp_params_final.npz')
f = np.array(pp['f']); res['pp_f_sym'] = float(np.abs(f - f.T).max()); res['pp_f_diag'] = float(np.abs(np.diag(f)).max())
rows = np.random.default_rng(3).choice(len(e['words']), nr, replace=False)
codes = e['words'][rows].astype(np.uint64)
res['group_closed'] = S.group_closed()
# (2)
v1 = S.pp_values(f[None], codes, S.IMG[:1], S.FL[:1])[:, 0]
ref = np.exp(e['lnB_PP'][rows]).real
res['pp_identity_vs_lnB_PP_rel'] = float(np.max(np.abs(v1 - ref) / np.abs(ref)))
# (3) character
per = np.array([S.pp_values(f[None], codes, S.IMG[g:g + 1], S.FL[g:g + 1])[:, 0] for g in range(S.NG)])   # (G, nr)
ratio = per / per[:1]
chi = np.median(ratio, 1)
res['pp_char_spread'] = float(np.max(np.abs(ratio - chi[:, None])))
res['pp_char_values'] = {str(k): int(v) for k, v in zip(*np.unique(np.round(chi, 6), return_counts=True))}
res['pp_char_sum_over_1024'] = float(chi.sum())
# (4) hpsi vs direct, 3 random symmetric terms
rng = np.random.default_rng(5)
fs = []
for t in range(3):
    g = f + 0.3 * np.abs(f).max() * rng.standard_normal(f.shape); g = 0.5 * (g + g.T); np.fill_diagonal(g, 0); fs.append(g)
fs = np.array(fs); cs = np.array([1.0, -0.4, 0.25])
P, H, ns = S.pp_hpsi(fs, cs, codes, S.IMG, S.FL, S.INV, S.BI, S.BJ, S.JB)
Pv = S.values(fs, codes) @ cs
res['hpsi_psi_vs_values_rel'] = float(np.max(np.abs(P - Pv) / np.abs(Pv)))
Hb = []
for i, c in enumerate(codes[:4]):
    X = S.unpack(np.array([c]))[0]
    hd = 0.25 * np.sum(S.JB * X[S.BI] * X[S.BJ]) * Pv[i]
    sw = S.swapped_codes(c); cc = np.array([s[1] for s in sw], np.uint64)
    vs = S.values(fs, cc) @ cs
    Hb.append(hd + sum(0.5 * S.JB[b] * v for (b, _), v in zip(sw, vs)))
Hb = np.array(Hb)
res['hpsi_vs_direct_EL_abs'] = float(np.max(np.abs(H[:4] / P[:4] - Hb / Pv[:4])))
res['EL_direct_sample'] = (Hb / Pv[:4]).tolist()
# broken: identity image only, sign of the off-diagonal flipped -> E_L must differ
X = S.unpack(codes[:4]); hd = 0.25 * (S.JB[None] * X[:, S.BI] * X[:, S.BJ]).sum(1)
Pb, Hbr, _ = S.pp_hpsi(fs, cs, codes[:4], S.IMG, S.FL, S.INV, S.BI, S.BJ, S.JB)
broken_EL = 2 * hd - Hbr / Pb          # = hd - offdiag: what a sign-flipped rank-2 ratio gives
res['broken_sign_EL_abs'] = float(np.max(np.abs(broken_EL - Hb / Pv[:4])))
# (5) identity-image E_L of the pure PP vs EL_PP
P1, H1, _ = S.pp_hpsi(f[None], np.array([1.0]), codes, S.IMG[:1], S.FL[:1], S.INV[:1], S.BI, S.BJ, S.JB)
res['pp_identity_EL_vs_EL_PP_abs'] = float(np.max(np.abs(H1 / P1 - e['EL_PP'][rows].real)))
res['sec'] = time.time() - t0
ok = (res['group_closed'] and res['pp_identity_vs_lnB_PP_rel'] < 1e-8 and res['hpsi_psi_vs_values_rel'] < 1e-8
      and res['hpsi_vs_direct_EL_abs'] < 1e-7 and res['broken_sign_EL_abs'] > 1e-3 and res['pp_identity_EL_vs_EL_PP_abs'] < 1e-7)
res['PASS'] = bool(ok)
json.dump(res, open(out, 'w'), indent=1)
print(json.dumps(res, indent=1)); print('TEST8 ' + ('PASS' if ok else 'FAIL'))
