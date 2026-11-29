"""make_x0_8.py: initial walkers for the 8x8 GFMC benchmark = independent beta = 1 draws of |B|^2 of the production guide (pool8 meas8 outputs,
PT-sampled, thinned past tau_int).  chain a = out_1..out_16, chain b = out_17..out_40 (disjoint draws); M configurations chosen at random without replacement.
usage: python make_x0_8.py OUTDIR"""
import sys, glob, json, hashlib, numpy as np
OUT = sys.argv[1]; D = '/scratch/a/A.Otaifi/ansatz_runs/pfaffian_8x8build/pool8/meas8'
fs = sorted(glob.glob(f'{D}/out_*.npz'), key=lambda f: int(f.rsplit('_', 1)[1][:-4])); assert len(fs) == 40
def draws(sub):
    c = []
    for f in sub:
        z = np.load(f); j = int(np.nonzero(np.isclose(z['betas'], 1.0))[0][0]); c.append(z['cfg'][:, j].reshape(-1, 64))   # beta = 1 rung of every chain
    X = np.concatenate(c).astype(np.int8); _, u = np.unique(X, axis=0, return_index=True); return X[np.sort(u)]       # unique configurations only
res = {}
for name, sub in (('a', fs[:16]), ('b', fs[16:])):
    X = draws(sub); assert np.all(X.sum(1) == 0); rng = np.random.default_rng(11 if name == 'a' else 12)
    for M in (1024, 256, 16, 4):
        idx = rng.choice(len(X), M, replace=False); np.save(f'{OUT}/X0_{name}_M{M}.npy', X[idx]); res[f'{name}_M{M}'] = dict(n_pool=int(len(X)), sha=hashlib.sha256(X[idx].tobytes()).hexdigest()[:16])
a = np.load(f'{OUT}/X0_a_M1024.npy'); b = np.load(f'{OUT}/X0_b_M1024.npy')
ka = {r.tobytes() for r in a}; kb = {r.tobytes() for r in b}; res['overlap_a_b'] = len(ka & kb); res['distinct_a'] = len(ka); res['distinct_b'] = len(kb)
json.dump(res, open(f'{OUT}/x0_info.json', 'w'), indent=1); print(res)
