"""make_x0_s1_arm.py: start walkers (M = 256) for the 4 S1 chains of 8x8 stage 1 (make_x0_s1.py rules; K/P0/E1/E1n already took 16 of the 18 free pool_x/prod files, so only out_39, out_40 are unused).
Chains 0,1: out_39, out_40 (fresh files).  Chains 2,3: out_30, out_31 (E1_0, E1_1's files) with every configuration already used as a start by ANY stage-1 chain (x0/X0_*.npy) removed from the candidates, so the start CONFIGURATIONS are disjoint
from all earlier starts, but chains 2,3 share a pool (one PT chain of |B_0|^2) with E1_0, E1_1.  Stationary weight of the S1 guide relative to the pool law |B_0|^2: exp(2 r(x)), r from S1Copy (guide values(), one lemma call per row);
self-normalised importance resampling, 256 draws without replacement (as E1 used |u|^2).  rng seeds 3100 + k.  usage: make_x0_s1_arm.py OUTDIR THETA   (OUTDIR = .../r8x8_stage1/x0 : adds X0_S1_k.npy, info_S1_k.json, x0_info_S1.json; touches nothing else)"""
import sys, os, json
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import grade_hl as GH, gfmc_b2 as G2, pp2_lemma as PL, gfmc_aug8 as G8
OUT, THETA = sys.argv[1], sys.argv[2]; M = 256
PX = '/scratch/a/A.Otaifi/ansatz_runs/pfaffian_8x8_r1/pool_x/prod'; FILES = [39, 40, 30, 31]
al, E, w = G8.m1_consts(); p0 = PL.PP2.from_rbmpp_npz(G8.PROD8)
g = G2.P1Guide(p0, al, E, w, chunk=int(os.environ.get('S1_WCHUNK', 128)), mode='S1', s1_theta=THETA, s1_consts=G8.M1CONSTS)
unpack = lambda x: (((np.asarray(x, np.uint64)[:, None] >> np.arange(64, dtype=np.uint64)[None, :]) & np.uint64(1)).astype(np.int8) * 2 - 1)
used = {}
for fn in sorted(os.listdir(OUT)):
    if fn.startswith('X0_') and fn.endswith('.npy') and not fn.startswith('X0_S1_'):
        for r in np.load(f'{OUT}/{fn}'): used[r.tobytes()] = fn
info = {}
for k, f in enumerate(FILES):
    z = np.load(f'{PX}/out_{f}.npz'); m = z['beta'] == 1.0; X = unpack(z['words'][m]); assert np.all(X.sum(1) == 0)
    keep = np.array([r.tobytes() not in used for r in X]); n_removed = int((~keep).sum()); X = X[keep]
    v = g.values(X.astype(np.float64)); dev = float(np.max(np.abs(v['lnB'].real - z['lnB'][m][keep])))
    lw = 2.0 * v['r']; wt = np.exp(lw - lw.max()); wt /= wt.sum(); ess = float(1 / np.sum(wt ** 2))
    rng = np.random.default_rng(3100 + k); idx = np.sort(rng.choice(len(X), M, replace=False, p=wt)); Xs = X[idx]
    assert not any(r.tobytes() in used for r in Xs)
    np.save(f'{OUT}/X0_S1_{k}.npy', Xs)
    info[f'S1_{k}'] = dict(arm='S1', pool_file=f'out_{f}.npz', rng_seed=3100 + k, n_draws=int(len(X)), n_removed_used_by_other_starts=n_removed, lnB0_vs_stored_maxdev=dev, ess_weights=ess, rms_r_pool=float(np.sqrt(np.mean(v['r'] ** 2))), max_abs_r_pool=float(np.abs(v['r']).max()),
                          sha=GH.sha(f'{OUT}/X0_S1_{k}.npy')[:16], distinct=int(len(np.unique(idx))))
    print(f'S1_{k}', info[f'S1_{k}'], flush=True)
keys = {nm: {r.tobytes() for r in np.load(f'{OUT}/X0_{nm}.npy')} for nm in info}; nm_ = list(info)
info['overlap_pairs_within_S1'] = int(sum(len(keys[a] & keys[b]) for i, a in enumerate(nm_) for b in nm_[:i])); info['overlap_with_other_stage1_starts'] = int(sum(len(v & set(used)) for v in keys.values()))
old = set(); H = '/scratch/a/A.Otaifi/ansatz_runs/pfaffian_8x8_r1'
for p in (f'{H}/r0_p1/inputs', f'{H}/grade_bare/inputs', f'{H}/headline_p1/inputs'):
    for fn in os.listdir(p):
        if fn.startswith('X0_') and fn.endswith('.npy'): old |= {r.tobytes() for r in np.load(f'{p}/{fn}')}
info['overlap_with_earlier_starts_headline'] = int(sum(len(v & old) for v in keys.values())); info['theta_sha256'] = GH.sha(THETA)
json.dump(info, open(f'{OUT}/x0_info_S1.json', 'w'), indent=1); print({k: v for k, v in info.items() if not isinstance(v, dict)})
