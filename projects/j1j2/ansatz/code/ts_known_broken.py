"""broken bc_swap EJ4 two-swap with the guard OFF (audit 0) vs the one-swap guide: must differ (the guard would otherwise redo the wrong walkers).  usage: ts_known_broken.py POOL NCONF KNOWN_JSON (merged into it as d_broken_bc_swap_EJ4 plus d_guard_on_note)"""
import sys, os, json, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
sys.argv = [sys.argv[0], sys.argv[1], sys.argv[2], '/dev/null'] + sys.argv[3:]
src = open(os.path.join(HERE, 'ts_known_cases.py')).read().split("res = {}")[0]; exec(src)
kj = sys.argv[4]; res = json.load(open(kj))
g = G2.P1Guide(p0, al, E, w, chunk=WCH, mode='EJ4', ratios='twoswap', eval_path='dedup', tswc=TSWC, audit=0, broken='bc_swap')
res['d_broken_bc_swap_EJ4_guard_off'] = cmp(rows(g), rows(one('EJ4'))); res['d_broken_bc_swap_EJ4_guard_on'] = res.pop('d_broken_bc_swap_EJ4')
json.dump(res, open(kj, 'w'), indent=1, default=float); print(res['d_broken_bc_swap_EJ4_guard_off'])
