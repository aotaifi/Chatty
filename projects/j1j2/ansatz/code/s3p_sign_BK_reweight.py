"""K-weighted sign disagreement on B_0's Born rows (8x8 bad start), FN-lead ask 12-08 (resting_energy.md item 14).
Reads runs/j1j2/r8x8_poor/sign_BK/lnB_BK.npz (lnB_B, lnB_K complex logs; words uint64) written by s3p_sign_BK.py (6b447c6).
D_K = sum_F (K/B)^2 / sum (K/B)^2 over B_0's Born rows; G = sum_F p^K (H_xx - E_K)/|E_K|; errors by bootstrap over the 640 pool chains
(chain = task*4 + row%4, as in s3p_sign_BK.py); ESS = (sum r)^2 / sum r^2."""
import numpy as np, json, sys
sys.path.insert(0, '.')
import pp2_lemma as PL
R = '/project/theorie/a/A.Otaifi/runs/j1j2/r8x8_poor'
z = np.load(f'{R}/sign_BK/lnB_BK.npz'); lb, lk, words = z['lnB_B'], z['lnB_K'], z['words']
res = json.load(open(f'{R}/sign_BK/sign_BK.json')); wB = complex(*res['wB']); wK = complex(*res['wK'])
sB = np.sign((wB * np.exp(1j * lb.imag)).real); sK = np.sign((wK * np.exp(1j * lk.imag)).real)
F = sB != sK
lr = 2 * (lk.real - lb.real); r = np.exp(lr - lr.max())
lat = PL.PP2.from_rbmpp_npz('/scratch/a/A.Otaifi/rbmpp8/rb8_prod/params_final.npz').lat
BI, BJ, JB = np.asarray(lat.BI), np.asarray(lat.BJ), np.asarray(lat.JB, float)
EK = json.load(open(f'{R}/consts/M1known/out/consts.json'))['E']
bits = ((words[:, None] >> np.arange(lat.N, dtype=np.uint64)[None, :]) & np.uint64(1)).astype(np.float64) * 2 - 1
Hxx = 0.25 * np.sum(JB[None, :] * bits[:, BI] * bits[:, BJ], 1)
pool = json.load(open(f'{R}/sign_BK/sign_BK.json'))
# chain ids: reuse the script's convention if stored, else row order blocks
rows = np.load(f'{R}/pool/rows.npz'); ix = np.nonzero(rows['beta'] == 1.0)[0]; ch = rows['chain'][ix]
assert np.array_equal(rows['words'][ix], words), 'row order mismatch'
ch = np.unique(ch, return_inverse=True)[1]
def stats(idx):
    rr = r[idx]; f = F[idx]; g = (Hxx[idx] - EK) / abs(EK)
    return (rr * f).sum() / rr.sum(), (rr * f * g).sum() / rr.sum(), (rr * g).sum() / rr.sum()
n = len(r); full = stats(np.arange(n))
nch = int(ch.max()) + 1; cid = ch
groups = [np.where(cid == c)[0] for c in range(nch)]; rng = np.random.default_rng(7); bs = []
for _ in range(200):
    pick = rng.integers(0, nch, nch); bs.append(stats(np.concatenate([groups[c] for c in pick])))
bs = np.array(bs); ess = r.sum() ** 2 / (r ** 2).sum()
out = dict(D_B=float(F.mean()), D_K=full[0], D_K_err=float(bs[:, 0].std()), G=full[1], G_err=float(bs[:, 1].std()),
           mean_Hxx_minus_EK_over_EK_Kweighted=full[2], ESS=float(ess), n=n, max_r_share=float(r.max() / r.sum()),
           EK=EK, chains='pool rows chain field')
print(json.dumps(out, indent=1)); json.dump(out, open(f'{R}/sign_BK/reweight_K.json', 'w'), indent=1)
