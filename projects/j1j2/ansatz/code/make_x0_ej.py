"""make_x0_ej.py: start walkers (M = 256) for the 12 chains of the EJ round arms EJ4, EJ13, B1 (make_x0_s1_arm.py rules; every pool_x/prod file is already used by K/P0/E1/E1n/S1, so files are SHARED with earlier arms
but every start CONFIGURATION already used by ANY chain (x0/X0_*.npy, other than the new arms') is removed from the candidates first, as for S1 chains 2,3).  Files: EJ4 <- 20,21,23,24 (K's), EJ13 <- 34,35,37,38 (E1n's),
B1 <- 30,31,32,33 (E1's); none is a P0 file (25-28), the reference arm of the gap.  beta = 1 rows, NCAND random candidates per file (after removal), self-normalised importance resampling to 256 draws without replacement with the
stationary weight of the arm's guide relative to the pool law |B_0|^2:  EJ: exp(2 add) (guide values()), B1: exp(2 (Re lnB_1 - Re lnB_0)) (PL.logB of the theta_tail network).  rng seeds 3200 + k.
usage: make_x0_ej.py OUTDIR [NCAND]   (adds X0_{EJ4,EJ13,B1}_k.npy, info_*.json, x0_info_EJ.json; touches nothing else)"""
import sys, os, json
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import grade_hl as GH, gfmc_b2 as G2, pp2_lemma as PL, gfmc_aug8 as G8, grade_pp as GP, grade_bare as GB
OUT = sys.argv[1]; NC = int(sys.argv[2]) if len(sys.argv) > 2 else 3000; M = 256; WCH = int(os.environ.get('S1_WCHUNK', 128))
PX = '/scratch/a/A.Otaifi/ansatz_runs/pfaffian_8x8_r1/pool_x/prod'
ARMS = {'EJ4': [20, 21, 23, 24], 'EJ13': [34, 35, 37, 38], 'B1': [30, 31, 32, 33], 'Eb13': [39, 40, 30, 31], 'Eb4': [32, 33, 35, 37]}   # Eb arms added 2026-11-30 (lead), none a P0 file
ONLY = sys.argv[3].split(',') if len(sys.argv) > 3 else list(ARMS); MODE = lambda a: a.upper()
al, E, w = G8.m1_consts(); p0 = PL.PP2.from_rbmpp_npz(G8.PROD8); p1 = GP.theta_to_pp2(GB.THETA_TAIL)[0]
GU = {m: G2.P1Guide(p0, al, E, w, chunk=WCH, mode=MODE(m)) for m in ('EJ4', 'EJ13', 'Eb13', 'Eb4') if m in ONLY}
unpack = lambda x: (((np.asarray(x, np.uint64)[:, None] >> np.arange(64, dtype=np.uint64)[None, :]) & np.uint64(1)).astype(np.int8) * 2 - 1)
used = {}
for fn in sorted(os.listdir(OUT)):
    if fn.startswith('X0_') and fn.endswith('.npy') and not fn.startswith(tuple('X0_' + a + '_' for a in ONLY)):
        for r in np.load(f'{OUT}/{fn}'): used[r.tobytes()] = fn
print('configs used by earlier starts:', len(used), flush=True)
info = {}; k = 0
INFOF = f'{OUT}/x0_info_EJ.json' if ONLY == list(ARMS) else f'{OUT}/x0_info_{"_".join(ONLY)}.json'
for arm, files in ARMS.items():
    for i, f in enumerate(files):
        if arm not in ONLY: k += 1; continue
        z = np.load(f'{PX}/out_{f}.npz'); m = z['beta'] == 1.0; X = unpack(z['words'][m]); lB0 = z['lnB'][m]; assert np.all(X.sum(1) == 0)
        keep = np.array([r.tobytes() not in used for r in X]); n_removed = int((~keep).sum()); X = X[keep]; lB0 = lB0[keep]
        rng = np.random.default_rng(3200 + k); cand = np.sort(rng.choice(len(X), min(NC, len(X)), replace=False)); X = X[cand]; lB0 = lB0[cand]
        if arm == 'B1':
            l1 = np.concatenate([np.real(np.asarray(PL.logB(p1, X[j:j + WCH].astype(np.float64)))) for j in range(0, len(X), WCH)]); l0 = np.concatenate([np.real(np.asarray(PL.logB(p0, X[j:j + WCH].astype(np.float64)))) for j in range(0, len(X), WCH)])
            dev = float(np.max(np.abs(l0 - lB0))); lw = 2.0 * (l1 - l0)
        else:
            v = GU[arm].values(X.astype(np.float64)); dev = float(np.max(np.abs(v['lnB'].real - lB0))); lw = 2.0 * (v['logabs'] - v['lnB'].real)
        wt = np.exp(lw - lw.max()); wt /= wt.sum(); ess = float(1 / np.sum(wt ** 2))
        idx = np.sort(rng.choice(len(X), M, replace=False, p=wt)); Xs = X[idx]; assert not any(r.tobytes() in used for r in Xs)
        np.save(f'{OUT}/X0_{arm}_{i}.npy', Xs)
        info[f'{arm}_{i}'] = dict(arm=arm, pool_file=f'out_{f}.npz', rng_seed=3200 + k, n_cand=int(len(X)), n_removed_used_by_other_starts=n_removed, lnB0_vs_stored_maxdev=dev, ess_weights=ess, rms_lw=float(np.sqrt(np.mean(lw ** 2))),
                                  sha=GH.sha(f'{OUT}/X0_{arm}_{i}.npy')[:16], distinct=int(len({r.tobytes() for r in Xs})))
        json.dump(info[f'{arm}_{i}'], open(f'{OUT}/info_{arm}_{i}.json', 'w')); print(f'{arm}_{i}', info[f'{arm}_{i}'], flush=True); k += 1
keys = {nm: {r.tobytes() for r in np.load(f'{OUT}/X0_{nm}.npy')} for nm in info}; nm_ = list(info)
info['overlap_pairs_within_new'] = int(sum(len(keys[a] & keys[b]) for i, a in enumerate(nm_) for b in nm_[:i])); info['overlap_with_other_stage1_starts'] = int(sum(len(v & set(used)) for v in keys.values()))
old = set(); H = '/scratch/a/A.Otaifi/ansatz_runs/pfaffian_8x8_r1'
for p in (f'{H}/r0_p1/inputs', f'{H}/grade_bare/inputs', f'{H}/headline_p1/inputs'):
    for fn in os.listdir(p):
        if fn.startswith('X0_') and fn.endswith('.npy'): old |= {r.tobytes() for r in np.load(f'{p}/{fn}')}
info['overlap_with_earlier_starts_headline'] = int(sum(len(v & old) for v in keys.values()))
json.dump(info, open(INFOF, 'w'), indent=1); print({a: b for a, b in info.items() if not isinstance(b, dict)})
