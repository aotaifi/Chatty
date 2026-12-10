"""anacheck.py OUTJSON: FN-lead check 2026-12-10 (amp lead's 2nd ask), from stored data only:
item 1  T = 3 held-out failure: weight shares of |psi_T/K|^2 (top 5/20/100 rows), the top 10 rows (|psi/K| in units of its rms, K's |amplitude| rank
        among held-out rows, c_t D_t per term vs their sum, same units), cancellation ratio kappa = sum_i w_i sum_t (c_t D_t)^2 / sum_i w_i psi_i^2
        (w = 1/K^2: K's Born-row averages) on train and held-out rows, T = 3 and T = 1 (T = 1 must be 1).
item 2  K's symmetric part PK on the kA1 rows (kPK.py: r = PK/K, E_loc^K): w = <r>, E_A = <r E_loc^K>/<r>, E_R = <(1-r) E_loc^K>/<1-r>, identity
        w E_A + (1-w) E_R = <E_loc^K>; E_A - <E_loc^K> paired on the rows (bootstrap over chains); sign disagreement K vs PK (K Born weight: rows
        with r < 0); fitted T = 1 vs PK: infidelity 1 - <r R>^2 / (<r> <R^2>) (and with <r^2> in place of <r>), sign disagreement, reweighted
        energy E_S = <R^2 E_L^S>/<R^2> paired against E_A on the same rows (hpsi_T1_kPKrows.npz).
Inputs: /scratch/a/A.Otaifi/ppsum_8x8_fitK_data/check/{termvals.npz, kPK_64k.npz, hpsi_T1_kPKrows.npz}."""
import os, sys, json
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from fit8 import Data, E_K, E_K_ERR
CK = '/scratch/a/A.Otaifi/ppsum_8x8_fitK_data/check'
D = Data(); tv = np.load(f'{CK}/termvals.npz'); out = {}
rng = np.random.default_rng(17)


def boot(idx, fn, nb=200):
    ch = D.chain[idx]; u = np.unique(ch); grp = [np.where(ch == q)[0] for q in u]
    return float(np.std([fn(np.concatenate([grp[i] for i in rng.integers(0, len(u), len(u))])) for _ in range(nb)]))


# ---------------- item 1
held = tv['held']
for T in (1, 3):
    c = tv[f'c_T{T}']
    for part, idx, Dv in (('train', tv[f'train_T{T}'], tv[f'Dtr_T{T}']), ('held', held, tv[f'Dho_T{T}'])):
        t, w = D.target(idx); terms = Dv * c[None]; psi = terms.sum(1)
        kap = float(np.sum(w[:, None] * terms ** 2) / np.sum(w * psi ** 2))
        out[f'kappa_T{T}_{part}'] = kap
        if part == 'held':
            q = w * psi ** 2; tot = q.sum(); o = np.argsort(-q)
            out[f'T{T}_held_share_top'] = {str(k): float(q[o[:k]].sum() / tot) for k in (5, 20, 100)}
            out[f'T{T}_held_ESS'] = float(tot ** 2 / np.sum(q ** 2))
            rms = np.sqrt(q.mean()); absK = np.exp(D.lam[idx] - D.m); rankK = np.argsort(np.argsort(absK)) + 1      # 1 = smallest |K|
            top = []
            for j in o[:10]:
                sK = D.sK[idx[j]]; sc = 1.0 / (absK[j] * rms)
                top.append(dict(row=int(idx[j]), chain=int(D.chain[idx[j]]), abs_psi_over_K_rms=float(abs(psi[j]) * sc), K_abs_rank=int(rankK[j]),
                                K_abs_rank_frac=float(rankK[j] / len(idx)), terms=[float(x * sc * sK) for x in terms[j]], sum=float(psi[j] * sc * sK),
                                lnK_minus_median=float(D.lam[idx[j]] - D.m)))
            out[f'T{T}_held_top10'] = top
# ---------------- item 2
k = np.load(f'{CK}/kPK_64k.npz'); rows = k['rows']; r = k['r']; EL = k['ELK'].real
loc = np.arange(len(rows))
wA = lambda s: r[s].mean()
EA = lambda s: np.sum(r[s] * EL[s]) / np.sum(r[s])
ER = lambda s: np.sum((1 - r[s]) * EL[s]) / np.sum(1 - r[s])
EKr = lambda s: EL[s].mean()
o2 = dict(n=int(len(rows)), w=float(wA(loc)), w_err=boot(rows, wA), E_A=float(EA(loc)), E_R=float(ER(loc)), E_K_rows=float(EKr(loc)), E_K_rows_err=boot(rows, EKr),
          identity_resid=float(wA(loc) * EA(loc) + (1 - wA(loc)) * ER(loc) - EKr(loc)),
          dEA_paired=float(EA(loc) - EKr(loc)), dEA_paired_err=boot(rows, lambda s: EA(s) - EKr(s)), E_R_err=boot(rows, ER),
          sign_dis_K_PK=float(np.mean(r < 0)), sign_dis_K_PK_err=boot(rows, lambda s: np.mean(r[s] < 0)))
o2['E_A_rel_to_EK'] = (o2['E_K_rows'] - E_K + o2['dEA_paired']) / abs(E_K)
o2['E_A_rel_paired_only'] = o2['dEA_paired'] / abs(E_K); o2['E_A_rel_paired_err'] = o2['dEA_paired_err'] / abs(E_K)
o2['E_K_rows_vs_EK_sigma'] = (o2['E_K_rows'] - E_K) / np.hypot(o2['E_K_rows_err'], E_K_ERR)
# fitted T = 1 vs PK on the same rows
hp = f'{CK}/hpsi_T1_kPKrows.npz'
if os.path.exists(hp):
    h = np.load(hp); assert (h['rows'] == rows).all()
    t, w = D.target(rows); R = h['P'] / t * 1.0; ELS = h['H'] / h['P']               # R = S/K (up to a constant)
    infA = lambda s: 1 - np.mean(r[s] * R[s]) ** 2 / (np.mean(r[s]) * np.mean(R[s] ** 2))
    infA2 = lambda s: 1 - np.mean(r[s] * R[s]) ** 2 / (np.mean(r[s] ** 2) * np.mean(R[s] ** 2))
    infK = lambda s: 1 - np.mean(R[s]) ** 2 / np.mean(R[s] ** 2)
    sg = np.sign(np.mean(r * R))
    disA = (np.sign(R) * sg != np.sign(r))
    ES = lambda s: np.sum(R[s] ** 2 * ELS[s]) / np.sum(R[s] ** 2)
    o2.update(T1_inf_vs_PK=float(infA(loc)), T1_inf_vs_PK_err=boot(rows, infA), T1_inf_vs_PK_r2norm=float(infA2(loc)),
              T1_inf_vs_K_same_rows=float(infK(loc)), T1_sign_dis_vs_PK=float(disA.mean()), T1_sign_dis_vs_PK_err=boot(rows, lambda s: disA[s].mean()),
              T1_sign_dis_vs_PK_PKweighted=float(np.sum(r ** 2 * disA) / np.sum(r ** 2)),
              T1_E_S_rows=float(ES(loc)), T1_E_S_minus_E_A=float(ES(loc) - EA(loc)), T1_E_S_minus_E_A_err=boot(rows, lambda s: ES(s) - EA(s)),
              T1_E_S_minus_E_K_rows=float(ES(loc) - EKr(loc)), T1_E_S_minus_E_K_rows_err=boot(rows, lambda s: ES(s) - EKr(s)), nsing=int(h['nsing']))
    o2['T1_E_S_minus_E_A_rel'] = o2['T1_E_S_minus_E_A'] / abs(E_K); o2['T1_E_S_minus_E_A_rel_err'] = o2['T1_E_S_minus_E_A_err'] / abs(E_K)
    o2['T1_E_S_minus_E_K_rows_rel'] = o2['T1_E_S_minus_E_K_rows'] / abs(E_K); o2['T1_E_S_minus_E_K_rows_rel_err'] = o2['T1_E_S_minus_E_K_rows_err'] / abs(E_K)
out['PK'] = o2
json.dump(out, open(sys.argv[1], 'w'), indent=1)
print(json.dumps(out, indent=1))
