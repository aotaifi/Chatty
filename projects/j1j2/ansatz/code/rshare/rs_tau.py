#!/usr/bin/env python3
"""rs_tau.py STATE OUT : pilot of the chain: timing of one sweep and the autocorrelation of E_L along each walker (spacing unit 1 sweep for p2, 4 sweeps for p1) -> OUT/tau_STATE.json.  tau_int = 1/2 + sum rho(k)."""
import sys, time, json, numpy as np
st, out = sys.argv[1:3]; t0 = time.time(); res = {}
if st == 'p2':
    sys.path.insert(0, '/project/theorie/a/A.Otaifi/Chatty/organize/projects/j1j2/ansatz/code/rshare'); from rs_p2 import P2Source
    src = P2Source(99, nchain=32, burn=60, space=1); res['burn_s'] = time.time() - t0; E = []; t = time.time(); Eh = []
    for s in range(150):
        src.advance(); El, _ = src.ev(src.p, src.S); E.append(np.asarray(El).real)
        if s in (0, 49, 99, 149): Eh.append(float(np.mean(E[-1])))
    res['sweep_plus_eloc_s_32chains'] = (time.time() - t) / 150; res['unit'] = '1 sweep (64 proposals)'
else:
    C = '/project/theorie/a/A.Otaifi/Chatty/organize/projects/j1j2/ansatz/code/'; sys.path.insert(0, C + 'rshare'); sys.path.insert(0, C + 'wsloop8'); sys.path.insert(0, C + 'ppsum8')
    import ws8lib as W, ppsum8lib as S; from rs_p1_sample import getf
    f = getf(st); rng = np.random.default_rng(5); nw = 32; cur = np.array([sum(1 << int(i) for i in rng.permutation(64)[:32]) for _ in range(nw)], dtype=np.uint64)
    sd = lambda: rng.integers(1, 2 ** 62, nw).astype(np.uint64); walk = lambda c, ns: S.walk(np.array([f]), np.array([1.0]), c, ns * 256, sd())[0]
    cur = walk(cur, 5); t = time.time(); cur = walk(cur, 300); res['burn300_s_32chains'] = time.time() - t; E = []; Eh = []; t = time.time()
    for s in range(150):
        cur = walk(cur, 4); P, H = W.hpsi_im([f], [1.0], cur, W.IMF); E.append(H / P)
        if s in (0, 49, 99, 149): Eh.append(float(np.mean(E[-1])))
    res['4sweeps_s_32chains'] = (time.time() - t) / 150; res['unit'] = '4 sweeps (256 picks each)'
E = np.array(E); res['E_mean_snapshots'] = Eh; res['E_mean'] = float(E.mean()); res['E_var'] = float(E.var()); X = E - E.mean(0, keepdims=True); v = (X * X).mean()
rho = [float((X[:len(X) - k] * X[k:]).mean() / v) for k in range(0, 40)]; res['rho'] = rho; res['tau_int_units'] = 0.5 + sum(rho[1:]); res['wall'] = time.time() - t0
json.dump(res, open(f'{out}/tau_{st}.json', 'w'), indent=1); print(json.dumps({k: v for k, v in res.items() if k != 'rho'}), np.round(rho[:12], 3))
