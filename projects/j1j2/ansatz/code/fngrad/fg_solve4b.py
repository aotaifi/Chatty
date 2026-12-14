"""fg_solve4b.py STATE OUT RUNDIR: parameter-space cosine (S^-1 metric) of the lazy-sweep gradient estimates G_m with the true g_theta, from acc (S, g_theta) and acc2 (O-moments of G_m);
writes the numbers into RUNDIR/lazy_STATE.json under 'param_space'.  ridge eps * mu_max, eps in 1e-4, 1e-5 (primary), 1e-6."""
import sys, json, numpy as np
STATE, OUT, RUNDIR = sys.argv[1:4]
sm = np.load(f'{OUT}/samples_{STATE}.npz'); names = [str(x) for x in sm['names']]; Fbar = sm['Fbar']; fm = np.load(f'{OUT}/fm_{STATE}.npz'); ms = [int(x) for x in fm['m']]; Fb2 = fm['Fbar']
acc = [np.load(f'{OUT}/acc_{STATE}_h{h}.npz') for h in (0, 1)]; acc2 = [np.load(f'{OUT}/acc2_{STATE}_h{h}.npz') for h in (0, 1)]
sr = sum(float(a['sr']) for a in acc); sO = sum(a['sO'] for a in acc); sOO = sum(a['sOO'] for a in acc); sOF = sum(a['sOF'] for a in acc); sOF2 = sum(a['sOF'] for a in acc2); sr2 = sum(float(a['sr']) for a in acc2)
assert abs(sr - sr2) < 1e-6 * sr
Ob = sO / sr; S = sOO / sr - np.outer(Ob, Ob); S = 0.5 * (S + S.T); B = sOF / sr - np.outer(Ob, Fbar); B2 = sOF2 / sr - np.outer(Ob, Fb2)
g = B[:, names.index('G')]; ev, V = np.linalg.eigh(S); ev = np.maximum(ev, 0); mu = ev[-1]
out = {}
for eps in (1e-4, 1e-5, 1e-6):
    Si = lambda v: V @ ((V.T @ v) / (ev + eps * mu)); sg = Si(g); Gam = g @ sg; row = {}
    for j, m in enumerate(ms):
        gm = B2[:, j]; sgm = Si(gm); row[str(m)] = dict(cos_S=float(gm @ sg / np.sqrt((gm @ sgm) * Gam)), norm_ratio_S=float(np.sqrt((gm @ sgm) / Gam)))
    out[f'{eps:g}'] = row
d = json.load(open(f'{RUNDIR}/lazy_{STATE}.json')); d['param_space'] = out; json.dump(d, open(f'{RUNDIR}/lazy_{STATE}.json', 'w'), indent=1); print(json.dumps(out)[:2500])
