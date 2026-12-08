#!/usr/bin/env python3
"""leff_grade.py SIGN.npy OUTJSON SPEC [SPEC ...]   (j1j2 6x6, L_eff audit 2026-12-07, CPU)
The 6x6 stored-round grader, unmodified: round_map.py (sha 30edb2fc) is exec'd up to its first line search, under
bond_split.S2 = SIGN (as stage.py K2 does), which builds H_FN machinery and defines moments / lanc / efn.
For each SPEC = 'TAG|TABLE.npy|a1,a2,...' it evaluates N(alpha) = E_FN[(1 + alpha (E_L - E)) psi, SIGN]/site - E0/site
(round_map's efn) at the listed alphas: alpha = 0 is the plain FN energy E[psi], alpha = the chain's recorded line-search
alpha is K(psi). Writes OUTJSON (all solves, table md5s). No line search: alphas are the recorded ones (gate compares)."""
import os, sys, json, time, hashlib
sys.dont_write_bytecode = True
WT = '/scratch/a/A.Otaifi/tmp/wt_ratnet/projects/j1j2/ansatz/code'; sys.path.insert(0, WT)
import numpy as np
import bond_split as BS
RMAP = f'{WT}/round_map.py'
SHA = {RMAP: '30edb2fcc1c1b29b3133ab0244cb48798e2dc52f99ca1639bca493ae8d649ef1',
       f'{WT}/bond_split.py': '877a6ebf984ed7690127c58d87d8d6e099d92bc89ed0df71f5aad88b564e717d',
       f'{WT}/delta0.py': '2d5cbb0c9b3efe13fb4e5c01d8aca1bb192a3cd73407bf814fcf57cb259109a2'}
T0 = time.time()
def log(m): print(f'[{time.time() - T0:7.0f}s] PROGRESS leff {m}', flush=True)
def sha(p): return hashlib.sha256(open(p, 'rb').read()).hexdigest()
def md5(p): return hashlib.md5(open(p, 'rb').read()).hexdigest()
SIGN, OUTJ = sys.argv[1], sys.argv[2]; specs = [s.split('|') for s in sys.argv[3:]]
res = dict(sign=SIGN, sign_md5=md5(SIGN), host=os.uname().nodename, job=os.environ.get('SLURM_JOB_ID'), E0=BS.E0, NS=BS.NS,
           code_sha256={p: sha(p) for p in list(SHA) + [os.path.abspath(__file__)]}, tables={}, status='RUNNING')
def dump(): res['sec'] = time.time() - T0; json.dump(res, open(OUTJ + '.tmp', 'w'), indent=1, default=float); os.replace(OUTJ + '.tmp', OUTJ)
for p, h in SHA.items():
    if res['code_sha256'][p] != h: res['status'] = f'CODE CHANGED {p}'; dump(); log(f'FAILED code changed {p}'); sys.exit(4)
dump()
BS.S2 = SIGN
src = open(RMAP).read(); head = src.split("ak, d, cache = search(lA0, 'start')")[0]; assert head != src
G = dict(__name__='rm_head_leff', __file__=RMAP); argv = sys.argv
sys.argv = [RMAP, specs[0][1], os.path.splitext(OUTJ)[0] + '_rm']
try: exec(compile(head, RMAP, 'exec'), G)
finally: sys.argv = argv
assert np.array_equal(G['s'], np.load(SIGN).astype(np.float64)), 'round_map head did not run under SIGN'
log(f'built under sign {SIGN} md5 {res["sign_md5"]}')
for tag, path, al_s in specs:
    la = np.load(path).astype(np.float64); E, d = G['moments'](la); rec = dict(); N = {}
    for al in [round(float(a), 6) for a in al_s.split(',')]:
        r, _ = G['efn'](G['lanc'](la, d, al), f'{tag} alpha={al}', rec); N[str(al)] = r['dE_site']
        log(f'{tag} alpha {al}: N {r["dE_site"]:.10e} iters {r["iters"]} res {r["res"]:.1e}')
    res['tables'][tag] = dict(path=path, md5=md5(path), E_moments=E, N=N, solves=rec['solves']); dump()
res['status'] = 'DONE'; dump(); log('DONE')
