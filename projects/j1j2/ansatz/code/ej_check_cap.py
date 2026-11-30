"""ej_check_cap.py: (b) on pool_s2b rows that exercise the CAP (|add| = c f0 = 4.88) and the NODE (add = -69), the branches the random rows of ej_check.py do not hit.  usage: ej_check_cap.py POOL NPER OUTJSON"""
import sys, os, json, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import gfmc_b2 as G2, gfmc_aug8 as G8, pp2_lemma as PL
pool, nper, outj = sys.argv[1], int(sys.argv[2]), sys.argv[3]
unpack = lambda w: (((np.asarray(w, np.uint64)[:, None] >> np.arange(64, dtype=np.uint64)[None, :]) & np.uint64(1)).astype(np.int8) * 2 - 1)
z = np.load(pool); add = z['lnT_x'] - z['lnB_x']; rng = np.random.default_rng(9)
cap = np.nonzero(np.abs(add + 0) > 4.88 - 1e-6)[0]; node = np.nonzero(add < -60)[0]; mid = np.nonzero((np.abs(add) > 3.0) & (np.abs(add) < 4.8))[0]
print('rows in pool: capped', len(cap), 'node', len(node), 'mid', len(mid), flush=True)
pick = lambda a: rng.choice(a, min(nper, len(a)), replace=False) if len(a) else np.zeros(0, int)
idx = np.concatenate([pick(cap[add[cap] > 0]), pick(cap[(add[cap] < 0) & (add[cap] > -60)]), pick(node), pick(mid)]); X = unpack(z['x'][idx]); Xf = X.astype(np.float64); lnT = z['lnT_x'][idx]
al, E, w = G8.m1_consts(); p0 = PL.PP2.from_rbmpp_npz(G8.PROD8); g4 = G2.P1Guide(p0, al, E, w, chunk=int(os.environ.get('S1_WCHUNK', 32)), mode='EJ4'); v = g4.values(Xf)
a = v['logabs'] - v['lnB'].real; d = np.abs(v['logabs'] - lnT)
res = dict(n=len(idx), n_cap_pos=int(np.sum(np.isclose(a, 4.88))), n_cap_neg=int(np.sum(np.isclose(a, -4.88))), n_node=int(np.sum(a < -60)), max_abs_diff=float(d.max()), max_abs_diff_nonnode=float(d[a > -60].max()), n_exact_node_match=int(np.sum((a < -60) & (lnT - z['lnB_x'][idx] < -60))))
print(res); json.dump(res, open(outj, 'w'), indent=1)
