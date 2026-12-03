"""exp1_make_subsample.py OUT_DIR [--per_decade 1500 --seed 5 --born_only]: stratified subsample of the S1 pool rows (targets dir) for CPU/small-GPU checks: idx.npy (sorted row indices), pw.npy (prior weights N_d/n_d = inverse sampling probability per pool decade, so that sum pw f = the full-pool sum).
Default: Born rows only (src == 1 or chain == 0 = exact beta=1 draws of |B_0|^2); --all_rows: every row incl. the tempered tail rows (chains 1, 2)."""
import sys, os, numpy as np, argparse
T = os.environ.get('EXP1_POOL_TARGETS', '/project/theorie/a/A.Otaifi/runs/j1j2/r8x8_stage1/S1/targets'); MED = -67.03209121446969
ap = argparse.ArgumentParser(); ap.add_argument('out'); ap.add_argument('--per_decade', type=int, default=1500); ap.add_argument('--seed', type=int, default=5); ap.add_argument('--all_rows', action='store_true'); a = ap.parse_args()
lnB = np.load(f'{T}/lnB.npy'); chain = np.load(f'{T}/chain.npy'); src = np.load(f'{T}/src.npy'); dec = np.floor((2 * lnB - MED) / np.log(10.0)).astype(int)
ok = np.ones(len(lnB), bool) if a.all_rows else ((src == 1) | (chain == 0)); rng = np.random.default_rng(a.seed); I = []; P = []
for d in np.unique(dec):
    ids = np.nonzero((dec == d) & ok)[0]
    if not len(ids): continue
    k = min(a.per_decade, len(ids)); s = rng.choice(ids, k, replace=False); I.append(s); P.append(np.full(k, len(ids) / k))
I = np.concatenate(I); P = np.concatenate(P); o = np.argsort(I); os.makedirs(a.out, exist_ok=True); np.save(f'{a.out}/idx.npy', I[o]); np.save(f'{a.out}/pw.npy', P[o]); print(len(I), 'rows')
