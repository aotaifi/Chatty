"""make_x0_s1.py: start walkers (M = 256) for the 8x8 stage-1 chains (K, P0, E1, E1n; 4 chains each), make_x0_hl.py rules: chain k draws from ONE file of pool_x/prod (independent PT chains of |B_0|^2, beta = 1),
every chain its own file, files NOT used by R0 / grade_bare / headline_p1 (free[16:32] of the headline list: 20,21,23-28,30-35,37,38 style; printed).  K, P0: 256 distinct uniform draws (|B_0|^2 = |g|^2).
E1, E1n: self-normalised importance resampling with weights |u|^2 = |f|^2 = |1 + alpha (E_L[g] - E)|^2 (E1n: its own noisy E_L), 256 draws without replacement (~|psi|^2), as arm A used |B_1/B_0|^2.
rng seeds 3000 + index.  usage: make_x0_s1.py OUTDIR [i,j,..|merge]"""
import sys, os, json
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import grade_hl as GH, gfmc_b2 as G2, pp2_lemma as PL, gfmc_aug8 as G8
OUT = sys.argv[1]; os.makedirs(OUT, exist_ok=True); M = 256
PX = '/scratch/a/A.Otaifi/ansatz_runs/pfaffian_8x8_r1/pool_x/prod'
USED = {1, 8, 15, 22, 29, 36}; free = [f for f in range(1, 41) if f not in USED][16:]       # first 16 free files went to headline_p1 (A_p*, B_p*, A_*, B_*)
names = [(m, f'{m}_{i}') for m in ('K', 'P0', 'E1', 'E1n') for i in range(4)]; assert len(names) <= len(free)
al, E, w = G8.m1_consts(); p0 = PL.PP2.from_rbmpp_npz(G8.PROD8)
GU = {'E1': G2.P1Guide(p0, al, E, w, chunk=int(os.environ.get('S1_WCHUNK', 128)), mode='E1'), 'E1n': G2.P1Guide(p0, al, E, w, chunk=int(os.environ.get('S1_WCHUNK', 128)), mode='E1n', noise=0.14)}
unpack = lambda x: (((np.asarray(x, np.uint64)[:, None] >> np.arange(64, dtype=np.uint64)[None, :]) & np.uint64(1)).astype(np.int8) * 2 - 1)
SEL = sys.argv[2] if len(sys.argv) > 2 else 'all'
BUILD = [] if SEL == 'merge' else (range(len(names)) if SEL == 'all' else [int(i) for i in SEL.split(',')])
for k, ((mode, nm), f) in enumerate(zip(names, free)):
    if k not in BUILD: continue
    z = np.load(f'{PX}/out_{f}.npz'); m = z['beta'] == 1.0; X = unpack(z['words'][m]); assert np.all(X.sum(1) == 0)
    rng = np.random.default_rng(3000 + k); ess = None; dev = None
    if mode in ('K', 'P0'): idx = np.sort(rng.choice(len(X), M, replace=False))
    else:
        v = GU[mode].values(X.astype(np.float64)); dev = float(np.max(np.abs(v['lnB'].real - z['lnB'][m])))
        lw = 2 * (v['logabs'] - v['lnB'].real); wt = np.exp(lw - lw.max()); wt /= wt.sum(); ess = float(1 / np.sum(wt ** 2))
        idx = np.sort(rng.choice(len(X), M, replace=False, p=wt))
    np.save(f'{OUT}/X0_{nm}.npy', X[idx])
    info = dict(arm=mode, pool_file=f'out_{f}.npz', rng_seed=3000 + k, n_draws=int(len(X)), lnB0_vs_stored_maxdev=dev, ess_weights=ess, sha=GH.sha(f'{OUT}/X0_{nm}.npy')[:16], distinct=int(len(np.unique(idx))))
    json.dump(info, open(f'{OUT}/info_{nm}.json', 'w')); print(nm, info, flush=True)
if SEL not in ('all', 'merge'): sys.exit(0)
info = {nm: json.load(open(f'{OUT}/info_{nm}.json')) for _, nm in names}
keys = {nm: {r.tobytes() for r in np.load(f'{OUT}/X0_{nm}.npy')} for _, nm in names}
nm_ = [n for _, n in names]; info['overlap_pairs'] = int(sum(len(keys[a] & keys[b]) for i, a in enumerate(nm_) for b in nm_[:i]))
info['pool_files_distinct'] = len({info[n]['pool_file'] for n in nm_}) == len(nm_)
old = set(); H = '/scratch/a/A.Otaifi/ansatz_runs/pfaffian_8x8_r1'
for p in (f'{H}/r0_p1/inputs', f'{H}/grade_bare/inputs', f'{H}/headline_p1/inputs'):
    for fn in os.listdir(p):
        if fn.startswith('X0_') and fn.endswith('.npy'): old |= {r.tobytes() for r in np.load(f'{p}/{fn}')}
info['overlap_with_earlier_starts'] = int(sum(len(v & old) for v in keys.values()))
json.dump(info, open(f'{OUT}/x0_info.json', 'w'), indent=1); print('overlap', info['overlap_pairs'], info['overlap_with_earlier_starts'], 'distinct files', info['pool_files_distinct'])
