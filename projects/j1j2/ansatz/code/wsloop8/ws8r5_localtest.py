"""ws8r5_localtest.py: small local smoke test of ws8r5 (LocalPool instead of the task pool; NW = 40 walkers x T = 10 rows taken from the psi_3 pool as stand-in rows; NSUB = 16).  Checks plumbing and the exact identities, not physics.
usage: python3 ws8r5_localtest.py WORKDIR"""
import os, sys, json
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import ws8r5 as R, ws8r5ops as O, ws8r5lib as L
W0 = sys.argv[1]; os.makedirs(W0, exist_ok=True)


class LocalPool:
    def map(self, op, items, tag=''):
        return [O.run_op2(op, m, a) for m, a in items]


R.NW = 40; R.NSUB = 16; T = 10
f, a, bonds, sd, fs, cs, f3 = R.load_states(); c0 = np.load(f'{R.PREV}/rnd_r4_c0.npz'); rows = c0['rows'][:T * 40].astype(np.uint64); rows3 = c0['rows'][1024 * 20:1024 * 20 + T * 40].astype(np.uint64)
pool = LocalPool(); R.phase_data(W0, W0, pool, f, a, bonds, sd, fs, cs, f3, rows, rows3)
res = R.phase_analysis(W0, W0, f, a, bonds, sd, fs, cs, f3, rows, rows3)
print(json.dumps({k: res[k] for k in ('known', 'step_checks', 'step', 'tangent', 'n_cand') if k in res}, indent=1, default=float)[:6000])
